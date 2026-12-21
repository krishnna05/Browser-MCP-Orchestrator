"""Fetch one public HTTPS page, pinning DNS and limiting bandwidth before rendering."""
import asyncio
import ipaddress
import json
import socket
import tempfile
from contextlib import asynccontextmanager
from pathlib import Path
from types import SimpleNamespace
from urllib.parse import urlsplit

import httpx
from bs4 import BeautifulSoup
from mcp import StdioServerParameters

from orchestration import interview, support
from orchestration.recovery import Failure
from orchestration.tools import browser_session, browser_parameters, valid_url, _observe

_render = asyncio.Lock()
_sandbox_available = True
LIMIT = 2_000_000


def allowed(url):
    try:
        parsed = urlsplit(url)
        return (valid_url(url) and parsed.scheme == "https" and parsed.port in (443, None)
                and not parsed.fragment and not parsed.query and parsed.hostname.isascii()
                and "." in parsed.hostname and len(url) <= 1600)
    except (ValueError, AttributeError):
        return False


async def fetch(url):
    if not allowed(url):
        raise Failure("invalid_objective", "Only direct public HTTPS links are supported.")
    try:
        async with asyncio.timeout(17):
            host = urlsplit(url).hostname
            records = await asyncio.get_running_loop().getaddrinfo(host, 443, family=socket.AF_INET,
                                                                   type=socket.SOCK_STREAM)
            addresses = [ipaddress.ip_address(row[4][0]) for row in records]
            if not addresses or any(not ip.is_global or ip.is_multicast or ip.is_reserved for ip in addresses):
                raise ValueError
            target = httpx.URL(url).copy_with(host=str(addresses[0]))
            async with httpx.AsyncClient(trust_env=False, follow_redirects=False, timeout=14) as client:
                async with client.stream("GET", target, headers={
                    "Host": host, "Accept-Encoding": "identity", "User-Agent": "BrowserMCP/1.0",
                    "Accept": "text/html,application/xhtml+xml",
                }, extensions={"sni_hostname": host}) as response:
                    if (response.status_code != 200 or
                            response.headers.get("content-encoding", "identity") != "identity" or
                            response.headers.get("content-type", "").split(";")[0] not in
                            ("text/html", "application/xhtml+xml")):
                        raise ValueError
                    body = bytearray()
                    async for chunk in response.aiter_raw():
                        if len(body) + len(chunk) > LIMIT:
                            raise ValueError
                        body.extend(chunk)
                    return body.decode("utf8", errors="replace")
    except (httpx.HTTPError, OSError, ValueError, UnicodeError, TimeoutError):
        raise Failure("navigation", "Page unavailable. Use a direct public HTTPS page without redirects.") from None


def html_text(url, html):
    """Use actual page text and attributes when Chromium sandboxing is unavailable."""
    soup = BeautifulSoup(html, "html.parser")
    for el in soup.select("script,style,template,noscript,svg,[hidden]"):
        el.decompose()
    if url in interview.PAGES:
        lines = [f'- heading "{h.get_text(strip=True)}"' for h in soup.select("h1")]
        lines += [f'- generic "{tag.get("title")}"' for tag in soup.select('[title*="UTC/GMT"]')]
    elif url == support.CATALOG:
        heading = soup.find(string="Production Models")
        table = heading.find_next("table") if heading else None
        if not table:
            raise Failure("missing_evidence", "The production table was unavailable.")
        lines = ["Production Models"]
        for tr in table.select("tr"):
            lines.append(" | ".join(" ".join(c.stripped_strings).replace("\n", " ") for c in tr.select("th,td")))
    elif url in support.PAGES:
        label = soup.find(string="PRICING")
        code = soup.select_one("code")
        if not label or not code:
            raise Failure("missing_evidence", "Pricing section was unavailable.")
        lines = [code.get_text(strip=True), *label.parent.parent.stripped_strings]
    elif url.startswith("https://pypi.org/project/") and soup.h1 and soup.h1.find_next_sibling("p"):
        lines = [f'- heading "{soup.h1.get_text(strip=True)}" [level=1]',
                 "- paragraph: " + soup.h1.find_next_sibling("p").get_text(" ", strip=True),
                 *list(soup.stripped_strings)[:200]]
    else:
        lines = list((soup.body or soup).stripped_strings)
    header = "HTML capture"
    titles = soup.select("head > title")
    if url not in support.PAGES + interview.PAGES and len(titles) == 1 and titles[0].string:
        title = " ".join(titles[0].string.split())
        if 0 < len(title) <= 240:
            header += " | Document title: " + title
    return header + "\n" + "\n".join(lines)


async def render(url, html):
    global _sandbox_available
    # Groq verification needs exact table cells. Keep user-specified sites out
    # of the browser sandbox and never execute their scripts or load subresources.
    if url not in interview.PAGES:
        return await asyncio.to_thread(html_text, url, html)
    # Parallel downloads, one sandboxed Chromium process at a time on 512 MB instances.
    async with _render:
        if _sandbox_available:
            try:
                with tempfile.TemporaryDirectory() as d:
                    doc = Path(d) / "page.json"
                    doc.write_text(json.dumps(dict(url=url, html=html)), encoding="utf8")
                    base = browser_parameters()
                    # MCP's chromium channel expects the full browser by default.
                    shell = next(Path("/opt/browsers").glob("chromium_headless_shell-*/**/chrome-headless-shell"), None)
                    executable = ["--executable-path", str(shell)] if shell else []
                    params = StdioServerParameters(command=base.command, env={"PUBLIC_DOCUMENT": str(doc)},
                        args=[*base.args, *executable, "--block-service-workers", "--init-page", str(Path("capture.ts").resolve())])
                    async with asyncio.timeout(16), browser_session(params) as mcp:
                        await mcp.list_tools()
                        page = await _observe(mcp, "browser_navigate", {"url": url}, "")
                        if page.source_url != url:
                            raise ValueError
                        snap = await _observe(mcp, "browser_snapshot", {}, url)
                        if (snap.source_url == url and len(snap.text) < 50000 and
                                'is currently ' in snap.text and 'UTC/GMT' in snap.text):
                            return snap.text
            except Exception as exc:
                # Containers may disallow Chromium's sandbox. Never turn it off.
                _sandbox_available = False
                print(f"Sandboxed capture unavailable ({type(exc).__name__}). Using HTML capture.", flush=True)
    return await asyncio.to_thread(html_text, url, html)


class Reader:
    async def list_tools(self):
        return SimpleNamespace(tools=[
            SimpleNamespace(name="browser_navigate", inputSchema={
                "type": "object", "properties": {"url": {"type": "string"}}, "required": ["url"]}),
            SimpleNamespace(name="browser_snapshot", inputSchema={"type": "object", "properties": {}}),
        ])

    async def call_tool(self, name, args):
        if name == "browser_navigate":
            self.url = args["url"]
            self.html = await fetch(self.url)
            text = "- Page URL: " + self.url
        else:
            data = await render(self.url, self.html)
            text = "### Snapshot\n" + data
        return SimpleNamespace(isError=False, content=[SimpleNamespace(text=text)])


@asynccontextmanager
async def public_browser():
    yield Reader()
