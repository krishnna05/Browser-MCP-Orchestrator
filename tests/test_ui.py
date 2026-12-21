import subprocess
from pathlib import Path

import pytest


@pytest.mark.anyio
async def test_static_assets_and_local_interface(client):
    index = await client.get("/")
    assert index.status_code == 200 and "Browser-MCP" in index.text
    assert "Orchestrator" in index.text
    assert 'href="/docs"' not in index.text and "API docs" not in index.text
    assert "default-src 'self'" in index.text and "https://cdn" not in index.text
    for path in ("/static/app.js", "/static/styles.css"):
        asset = await client.get(path)
        assert path in index.text and asset.status_code == 200
    assert (await client.get("/favicon.ico")).status_code == 204
    assert (await client.get("/static/main.py")).status_code == 404


def test_browser_client_with_simulated_fetch_and_dom():
    script = Path(__file__).with_name("interface.cjs")
    subprocess.run(["node", str(script)], check=True, timeout=15)
