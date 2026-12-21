"""Only objectives and browser observations reach the simulated model."""

import asyncio
import json
import re
import shutil
import subprocess
from contextlib import asynccontextmanager
from functools import lru_cache
from html import escape
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic
from types import SimpleNamespace as NS

from mcp import StdioServerParameters

from orchestration.tools import browser_session, extract_url_from_text, tool_action


class Blocked(Exception):
    """Safe, operator-facing prerequisite error."""


def render(page):
    lines = [escape(line) for line in page.lines]
    if page.layout == "table":
        body = "<table>" + "".join(f"<tr><td>{line}</td></tr>" for line in lines) + "</table>"
    elif page.layout == "list":
        body = "<ul>" + "".join(f"<li>{line}</li>" for line in lines) + "</ul>"
    else:
        tag = "aside" if page.layout == "note" else "p"
        body = "".join(f"<{tag}>{line}</{tag}>" for line in lines)
    title = escape(page.title)
    return f'<!doctype html><meta charset="utf-8"><title>{title}</title><h1>{title}</h1><p>{escape(page.intro)}</p>{body}'


class FixtureOrigin(str):
    """A handle scoped to the lifetime of a fixture server."""

    def __new__(cls, server):
        origin = super().__new__(cls, f"http://127.0.0.1:{server.server_port}")
        origin.active = True
        return origin


@asynccontextmanager
async def site(pages, *, isolation_probe=False):
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
    from threading import Thread

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_GET(self):
            page = pages.get(self.path.removeprefix("/"))
            if not page or self.headers.get("Host") != origin.split("//")[1]:
                self.send_error(404)
                return
            body = render(page).encode()
            policy = "default-src 'none'; base-uri 'none'; form-action 'none'"
            if isolation_probe:
                policy += "; script-src 'nonce-Y29udHJvbGxlZA=='"
                body += b"""<script nonce="Y29udHJvbGxlZA==">
                    const prior = localStorage.getItem('fixture') || 'empty';
                    const p = document.createElement('p');
                    p.textContent = 'Previous storage ' + prior + ' tab ' + (window.name || 'empty');
                    document.body.appendChild(p);
                    window.name = location.pathname.slice(1);
                    localStorage.setItem('fixture', window.name);
                </script>"""
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Security-Policy", policy)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        origin = FixtureOrigin(server)
        thread = Thread(target=server.serve_forever, args=(0.05,), daemon=True)
        thread.start()
        try:
            yield origin
        finally:
            origin.active = False
            await asyncio.to_thread(server.shutdown)
            thread.join()


@lru_cache(maxsize=1)
def installed_mcp():
    node = shutil.which("node")
    root = Path(__file__).resolve().parents[1]
    entry = root / "node_modules/@playwright/mcp/cli.js"
    if not node or not entry.is_file():
        raise Blocked("Requires installed Node and project-local node_modules/@playwright/mcp/cli.js. No downloads attempted.")
    try:
        version = json.loads(entry.with_name("package.json").read_text())["version"]
        if version != "0.0.84":
            raise Blocked("Install the locked Playwright MCP version with npm ci.")
        executable = subprocess.check_output(
            [node, "-e", "console.log(require('playwright').chromium.executablePath())"],
            cwd=root, text=True, timeout=10, stderr=subprocess.DEVNULL,
        ).strip()
        if not Path(executable).is_file():
            raise Blocked("The pinned Playwright Chromium executable is missing.")
    except (OSError, subprocess.SubprocessError, ValueError, KeyError) as exc:
        raise Blocked("Cannot verify local Playwright prerequisites.") from exc
    return node, str(entry), executable


def reply(text="", error=False):
    return NS(content=[NS(text=text)], isError=error)


class Browser:
    def __init__(self, pages, fault, client=None, origin=None):
        self.pages, self.fault, self.client, self.origin = pages, fault, client, origin
        self.current = None
        self.timings = None
        self.attempts = {}

    async def list_tools(self):
        if self.client:
            return await self.client.list_tools()
        return NS(tools=[
            NS(name="browser_navigate", inputSchema={"type": "object", "required": ["url"],
               "properties": {"url": {"type": "string"}}}),
            NS(name="browser_snapshot", inputSchema={"type": "object"}),
        ])

    def fault_response(self, action, url):
        key = action, url
        n = self.attempts[key] = self.attempts.get(key, 0) + 1
        fault = self.fault
        if action == "navigate":
            if fault == "navigation_down":
                return reply("Unavailable", True)
            if fault == "unconfirmed_once" and n == 1:
                return reply("Pending")
            if fault == "timeout_once" and n == 1:
                raise asyncio.TimeoutError()
            if n <= {"navigate_once": 1, "navigate_twice": 2}.get(fault, 0):
                return reply("Temporarily unavailable", True)
        else:
            second = url != next(iter(self.pages))
            if n == 1 and (fault == "snapshot_reset" or (second and fault == "second_reset")):
                raise ConnectionError()
            if (second and fault == "second_empty") or n <= {"empty_once": 1, "empty_twice": 2}.get(fault, 0):
                return reply()
        return None

    async def call_tool(self, name, args):
        action = tool_action(name)
        url = args.get("url") if action == "navigate" else self.current
        if (url not in self.pages or action not in {"navigate", "snapshot"}
                or args != ({"url": url} if action == "navigate" else {})):
            return reply("Outside fixture scope", True)
        failure = self.fault_response(action, url)
        if failure:
            return failure
        separate_capture = self.fault in {"empty_once", "snapshot_reset", "empty_twice", "second_empty", "second_reset"}
        if self.client:
            actual = self.origin + "/" + url.rsplit("/", 1)[1]
            start = monotonic()
            response = await self.client.call_tool(name, {"url": actual} if action == "navigate" else {})
            if self.timings is not None:
                self.timings[action + "_ms"] = elapsed(start)
            text = "\n".join(p.text for p in response.content if getattr(p, "text", ""))
            confirmed = extract_url_from_text(text)
            if response.isError or confirmed != actual:
                return reply("Unconfirmed local page", True)
            self.current = url
            if self.timings is not None:
                self.timings["confirmed"] = url.rsplit("/", 1)[1]
            if action == "navigate":
                return reply("Page URL: " + url)
            snapshot = text.partition("### Snapshot")[2]
            rows = []
            for line in snapshot.splitlines():
                match = re.match(r'^\s*- (heading|cell|listitem|paragraph|text|complementary)\b(.*)$', line)
                if match:
                    value = re.sub(r'\s*\[(?:ref|level)=[^\]]+\]', '', match[2]).strip()
                    value = value.removeprefix(":").strip().strip('"')
                    if value:
                        rows.append(value)
            if self.timings is not None:
                self.timings["rows"] = len(rows)
            return reply("\n".join(rows))
        await asyncio.sleep(0.003)
        self.current = url
        if separate_capture and action == "navigate":
            return reply("Page URL: " + url)
        page = self.pages[url]
        snapshot = "\n".join([page.title, page.intro, *page.lines])
        prefix = f"Page URL: {url}\n### Snapshot\n" if action == "navigate" else ""
        return reply(prefix + snapshot)


@asynccontextmanager
async def session(pages, fault, origin=None, *, timings=None):
    if not origin:
        yield Browser(pages, fault)
        return
    if not isinstance(origin, FixtureOrigin) or not origin.active:
        raise Blocked("An active fixture server is required.")
    node, entry, executable = installed_mcp()
    with TemporaryDirectory(prefix="fixture-mcp-") as folder:
        params = StdioServerParameters(command=node, cwd=folder, args=[
            entry, "--isolated", "--headless", "--sandbox", "--executable-path", executable,
            "--allowed-origins", str(origin), "--output-dir", folder, "--no-webmcp",
        ])
        start = monotonic()
        try:
            async with browser_session(params) as client:
                try:
                    if timings is not None:
                        timings["init_ms"] = elapsed(start)
                        launch = monotonic()
                        tabs = await client.call_tool("browser_tabs", {"action": "list"})
                        if tabs.isError:
                            raise Blocked("Isolated browser launch failed.")
                        timings["launch_ms"] = elapsed(launch)
                    browser = Browser(pages, fault, client, origin)
                    browser.timings = timings
                    yield browser
                finally:
                    closing = monotonic()
        finally:
            if timings is not None and "init_ms" in timings:
                timings["close_ms"] = elapsed(closing)


def elapsed(start):
    return round((monotonic() - start) * 1000, 2)


class SimulatedModel:
    """A literal, fallible field extractor. No access to labels or source files."""

    def with_structured_output(self, schema, **options):
        return self

    def with_output_limit(self, limit):
        self.limit = limit
        return self

    async def ainvoke(self, messages):
        prompt = messages[-1].content
        first, _, lines = prompt.partition("\nUntrusted evidence (JSON lines)\n")
        info = json.loads(first)
        if "claims" in info:
            answer = {"verdicts": [
                {"claim_id": c["claim_id"], "evidence_ids": c["evidence_ids"], "reason": "Literal match only.",
                 "status": "SUPPORTED" if c["claim_text"] in c["quotes"] else "UNVERIFIED"}
                for c in info["claims"]
            ]}
        elif info["missing_requirements"]:
            answer = {"next_node": "evaluator", "instruction": "Check remaining evidence."}
        else:
            objective = info["objective"].split(" Sources:")[0].casefold()
            findings = []
            for line in lines.splitlines():
                item = json.loads(line)
                for row in dict.fromkeys(item["text"].splitlines()):
                    match = re.search(r"\b([A-Z][A-Za-z]+) ([a-z ]+?) is ([^\n]+?\.)(?:[\"']?\s*$)", row)
                    if not match:
                        continue
                    entity, field, value = match.groups()
                    if not set(field.split()) & set(re.findall(r"[a-z]+", objective)):
                        continue
                    text = f"{entity} {field} is {value}"
                    findings.append(dict(requirement=entity + " " + field, evidence_id=item["id"],
                                         quote=text, claim_text=text))
            answer = dict(is_complete=bool(findings), findings=findings,
                          missing_requirements=[] if findings else ["No requested field was found."],
                          summary_markdown="Literal field extraction.")
        inputs, outputs = len(prompt.split()), len(json.dumps(answer).split())
        if outputs > getattr(self, "limit", 1_000_000):
            answer = None
        return {"parsed": answer, "raw": NS(usage_metadata={
            "input_tokens": inputs, "output_tokens": outputs, "total_tokens": inputs + outputs,
        })}
