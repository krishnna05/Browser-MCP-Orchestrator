"""Playwright MCP discovery, runtime permissions and observation parsing."""

import asyncio
import json
import os
import re
from contextlib import asynccontextmanager, nullcontext
from dataclasses import dataclass
from pathlib import Path
from typing import Any, AsyncIterator
from urllib.parse import unquote, urlsplit

import jsonschema
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

from .config import ConfigurationError, WorkflowConfig, read_yaml
from .recovery import Failure, attempt
from .state import AgentState
from .telemetry import Telemetry, redact


LOCAL_MCP = "node_modules/@playwright/mcp/cli.js"


def browser_parameters() -> StdioServerParameters:
    try:
        config = read_yaml(Path("mcp_agent.config.yaml"))
        server = config["mcp"]["servers"]["playwright"]
        params = StdioServerParameters(command=server["command"], args=server["args"])
        if params.args[:1] == [LOCAL_MCP] and not Path(LOCAL_MCP).is_file():
            raise ConfigurationError("Install the pinned Playwright MCP with npm ci.")
        if any(arg.startswith("@playwright/mcp") for arg in params.args) and "--isolated" not in params.args:
            params.args.append("--isolated")
        return params
    except (KeyError, TypeError, ValueError):
        raise ConfigurationError("Check the Playwright MCP server configuration.") from None


def isolated_launch(params: StdioServerParameters) -> bool:
    """Only trust a known stdio launcher without profile or remote browser overrides."""
    args = list(params.args)
    launcher = Path(params.command).name.lower()
    if launcher in {"node", "node.exe"}:
        return args == [LOCAL_MCP, "--browser", "chromium", "--headless", "--sandbox", "--isolated"]
    if args and args[0] in ("-y", "--yes"):
        args.pop(0)
    if (launcher not in {"npx", "npx.cmd"} or not args
            or not re.fullmatch(r"@playwright/mcp(?:@(?:latest|[\d.]+))?", args.pop(0))):
        return False
    if "--browser" in args:
        index = args.index("--browser")
        if args[index + 1:index + 2] != ["chromium"]:
            return False
        del args[index:index + 2]
    return "--isolated" in args and set(args) <= {"--headless", "--no-sandbox", "--isolated"}


@dataclass(frozen=True)
class PlaywrightFactory:
    params: StdioServerParameters

    @property
    def isolated(self) -> bool:
        return isolated_launch(self.params)

    def __call__(self):
        return browser_session(self.params)


class BrowserPool:
    """Application-owned permits include startup, session close and transport teardown."""

    def __init__(self, capacity: int):
        self.slots = asyncio.BoundedSemaphore(capacity)
        self.clients: set[int] = set()
        self.single = asyncio.Lock()

    @asynccontextmanager
    async def session(self, factory, assigned: dict[int, Any] | None = None):
        guard = self.single if isinstance(factory, PlaywrightFactory) and not factory.isolated else nullcontext()
        async with guard, factory() as client:
            key = id(client)
            if key in self.clients or (assigned is not None and key in assigned):
                raise Failure("isolation", "Browser session was already assigned.")
            if assigned is not None:
                assigned[key] = client
            self.clients.add(key)
            try:
                yield client
            finally:
                self.clients.remove(key)


@asynccontextmanager
async def browser_session(params: StdioServerParameters | None = None) -> AsyncIterator[ClientSession]:
    """Open and close the transport and session in the same task."""
    params = params or browser_parameters()
    with open(os.devnull, "w") as errors:
        async with stdio_client(params, errlog=errors) as streams:
            async with ClientSession(*streams) as client:
                await client.initialize()
                yield client


_TARGET = re.compile(
    r"(?i)(?<![\w@/])(?:https?://)?(?:[a-z0-9-]+\.)+[a-z]{2,}"
    r"(?::\d+)?(?:[/?#][^\s\"<>]*)?"
)
_REVIEW = re.compile(
    r"(?i)\b(?:buy|purchase|checkout|pay|submit|delete|send|publish|unsubscribe|"
    r"place (?:an |the )?order|sign ?(?:up|in|out)|log ?(?:in|out)|transfer|upload|"
    r"post (?:a |the )?(?:comment|message|review)|register|subscribe|book|cancel|"
    r"confirm (?:an? |the )?(?:order|payment|reservation))\b"
)
_PERMISSIONS = {"navigator": "navigate", "extractor": "snapshot"}
_INTERACTIVE = {"click", "type", "presskey", "fillform", "selectoption", "drag", "fileupload"}


def requires_review(text: str) -> bool:
    return bool(_REVIEW.search(unquote(text).replace("_", " ")))


def target_urls(text: str) -> list[str]:
    urls = []
    for match in _TARGET.finditer(text):
        url = match.group().rstrip(".,;:!?)]}")
        urls.append(url if url.lower().startswith(("http://", "https://")) else f"https://{url}")
    return urls


def extract_target_url(text: str) -> str | None:
    return next(iter(target_urls(text)), None)


def valid_url(url: str) -> bool:
    try:
        parsed = urlsplit(url)
        return bool(parsed.scheme in {"http", "https"} and parsed.hostname and not parsed.username
                    and "@" not in parsed.netloc and "\\" not in url and not re.search(r"\s", url)
                    and parsed.port != 0)
    except ValueError:
        return False


def extract_url_from_text(text: str) -> str | None:
    match = re.search(r"(?im)^(?:- )?Page URL:[ \t]*(https?://\S+)", text.split("### Snapshot")[0])
    if match and valid_url(match[1]):
        return redact(match[1])[:2048]
    return None


def tool_action(name: str) -> str:
    normalized = re.sub(r"[-_.:]", "", name.lower())
    return normalized.removeprefix("playwright").removeprefix("browser")


async def discover_tools(client: Any) -> dict[str, list[dict]]:
    page = await client.list_tools()
    tools = list(page.tools)
    cursors: set[str] = set()
    while cursor := getattr(page, "nextCursor", None):
        if cursor in cursors or len(cursors) >= 32:
            raise Failure("discovery_error", "Tool discovery did not converge.")
        cursors.add(cursor)
        page = await client.list_tools(cursor=cursor)
        tools.extend(page.tools)
    return partition_mcp_tools(tools)


def partition_mcp_tools(all_tools: list[Any]) -> dict[str, list[dict]]:
    result: dict[str, list[dict]] = {role: [] for role in _PERMISSIONS}
    for tool in all_tools:
        for role, action in _PERMISSIONS.items():
            if tool_action(tool.name) == action and re.fullmatch(r"[\w-]{1,64}", tool.name):
                result[role].append({"type": "function", "function": {
                    "name": tool.name, "description": f"Browser {action}",
                    "parameters": getattr(tool, "inputSchema", None) or {"type": "object"},
                }})
    return result


def _external_ref(value: Any) -> bool:
    if isinstance(value, list):
        return any(map(_external_ref, value))
    if isinstance(value, dict):
        return any((key in {"$ref", "$dynamicRef", "$recursiveRef"} and not str(v).startswith("#"))
                   or _external_ref(v) for key, v in value.items())
    return False


def validate_tool(
    tools: dict[str, list[dict]], role: str, requested: str, args: dict, objective: str,
) -> str:
    action = tool_action(requested)
    if role == "navigator" and action in _INTERACTIVE:
        raise Failure("human_review", "Interactive browser actions require human review.")
    if role not in _PERMISSIONS or (action in _PERMISSIONS.values() and action != _PERMISSIONS[role]):
        raise Failure("unauthorized_tool", "Browser action is outside this role's permissions.")
    matches = [s["function"] for s in tools[role] if tool_action(s["function"]["name"]) == action]
    if len(matches) != 1 or action != _PERMISSIONS[role]:
        raise Failure("missing_tool", "Requested browser tool is unavailable or ambiguous.")
    name = matches[0]["name"]
    schema = matches[0]["parameters"]
    try:
        if _external_ref(schema):
            raise Failure("invalid_schema", "External schema references are unsupported.")
        jsonschema.validate(args, schema)
    except jsonschema.ValidationError:
        raise Failure("invalid_arguments", "Arguments violate the discovered tool schema.") from None
    except jsonschema.SchemaError:
        raise Failure("invalid_schema", "Invalid browser tool schema.") from None
    if role == "extractor":
        if args:
            raise Failure("invalid_arguments", "Only an unmodified snapshot is permitted.")
    else:
        url = args.get("url")
        if set(args) != {"url"} or not isinstance(url, str) or not valid_url(url):
            raise Failure("invalid_arguments", "Navigation requires one HTTP(S) URL.")
        if url not in target_urls(objective) or requires_review(url) or redact(url) != url:
            raise Failure("human_review", "This destination requires human review.")
    return name


@dataclass(frozen=True)
class Observation:
    method: str
    source_url: str
    text: str
    binary: bool
    has_snapshot: bool


async def execute_mcp_tool_safely(
    client: Any, tools: dict[str, list[dict]], role: str, requested: str, args: dict,
    state: AgentState, limits: WorkflowConfig, log: Telemetry,
) -> Observation:
    name = validate_tool(tools, role, requested, args, state["objective"])
    url = state["current_url"]
    signature = json.dumps([name, args, url], sort_keys=True)
    if signature in state["actions"]:
        raise Failure("repeated_action", "Repeated browser action without new evidence.")
    state["actions"] = [*state["actions"], signature]
    return await attempt(
        lambda: _observe(client, name, args, url),
        node=role, kind="tool", action=name, limits=limits, log=log, url=url,
    )


async def _observe(client: Any, name: str, args: dict, current_url: str | None) -> Observation:
    response = await client.call_tool(name, args)
    navigating = tool_action(name) == "navigate"
    parts = getattr(response, "content", None) or []
    text = "\n".join(p.text for p in parts if getattr(p, "text", "")).strip()
    if getattr(response, "isError", False) or text.startswith("### Error"):
        category = "navigation" if navigating else "mcp_error"
        transient = re.search(r"(?i)timed? ?out|temporarily unavailable|connection reset", text)
        raise Failure(category, "MCP reported a browser error.", recoverable=bool(transient))
    binary = any(getattr(p, "data", None) for p in parts)
    url = extract_url_from_text(text) or (None if navigating else current_url)
    if not url:
        raise Failure("missing_observation", "Browser did not confirm a page URL.", True)
    text = re.sub(r"(?im)^(?:- )?Page URL:.*$", "", text).strip()
    has_snapshot = "### Snapshot" in text
    if has_snapshot:
        text = text.partition("### Snapshot")[2].strip()
        # Large navigations can return only a link to a file plus console events.
        # Never open a returned path. Request browser_snapshot through the same session.
        text = re.split(r"(?m)^### (?:Events|Ran Playwright code|Page)\s*$", text, maxsplit=1)[0].strip()
        if text.startswith("```"):
            block = re.fullmatch(r"```(?:yaml|yml)?\s*\n(.*?)\n?```", text, re.S)
            text = block[1].strip() if block else ""
    if re.match(r"(?i)^(?:-\s*)?\[snapshot\]\(", text):
        text = ""
    has_snapshot = has_snapshot and bool(text)
    if re.fullmatch(r"(?i)\[(?:binary|image)[^\]]*\]", text):
        binary, text = True, ""
    if text == "### Page":
        text = ""
    if not navigating and not text and not binary:
        raise Failure("empty_extraction", "Snapshot contained no page content.", True)
    return Observation(name, url, redact(text), binary, has_snapshot)
