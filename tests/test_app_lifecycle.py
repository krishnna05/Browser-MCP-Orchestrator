import asyncio
import json
import subprocess
import sys
from contextlib import asynccontextmanager

import pytest
from conftest import Browser, Model, api_client, evaluation, reply

from api.schemas import Settings

pytestmark = pytest.mark.anyio
RUN = "/api/v1/runs"


def test_entrypoint_imports_without_streamlit():
    subprocess.run(
        [sys.executable, "-c",
         "import sys; sys.modules['streamlit'] = None; from main import app; assert app.version == '0.2.0'"],
        check=True, timeout=60,
    )


async def test_isolated_overlapping_requests(app_factory):
    models, browsers, closed = [], [], []
    both_started = asyncio.Event()

    def make_model():
        model = Model()
        models.append(model)

        def answer(data):
            info = json.loads(data.split("\n")[0])
            return evaluation(summary_markdown=info["objective"])(data)
        model.answers = [answer]
        return model

    @asynccontextmanager
    async def session():
        browser = Browser()
        browsers.append(browser)

        async def navigate():
            if len(browsers) == 2:
                both_started.set()
            await both_started.wait()
            return reply("Page URL: " + browser.calls[0][1]["url"])

        async def extract():
            return reply("Read " + browser.calls[0][1]["url"])

        browser.responses = [navigate, extract]
        try:
            yield browser
        finally:
            closed.append(browser)

    app = app_factory(client_factory=session, model_factory=make_model)
    async with app.router.lifespan_context(app), api_client(app) as client:
        responses = await asyncio.wait_for(asyncio.gather(*(
            client.post(RUN, json={"objective": f"Read https://{site}.org"}) for site in ("first", "second")
        )), 5)
        assert not app.state.runtime.active
    first, second = [r.json() for r in responses]
    assert first["execution_id"] != second["execution_id"]
    assert first["evidence"][0]["evidence_id"] != second["evidence"][0]["evidence_id"]
    for site, other, result in (("first", "second", first), ("second", "first", second)):
        assert result["workflow_status"] == "SUCCESS" and site in result["final_report"]
        assert result["evidence"][0]["source_url"] == f"https://{site}.org"
        assert f"{other}.org" not in json.dumps(result)
        assert {e["execution_id"] for e in result["execution_steps"]} == {result["execution_id"]}
    assert len(set(models)) == len(set(browsers)) == 2
    assert set(closed) == set(browsers)
    assert all(len(model.prompts) == 1 for model in models)


async def test_shutdown_cancels_and_awaits_active_jobs(app_factory, browser):
    entered = asyncio.Event()
    closed = asyncio.Event()

    @asynccontextmanager
    async def session():
        try:
            entered.set()
            await asyncio.Event().wait()
            yield browser
        finally:
            await asyncio.sleep(0)
            closed.set()

    app = app_factory(client_factory=session, settings=Settings(max_concurrent_runs=1))
    async with api_client(app) as client:
        async with app.router.lifespan_context(app):
            request = asyncio.create_task(client.post(RUN, json={"objective": "Read example.org"}))
            await asyncio.wait_for(entered.wait(), 2)
            assert len(app.state.runtime.active) == 1
        assert closed.is_set() and request.cancelled() and not app.state.runtime.active
        assert (await client.get("/ready")).status_code == 503
    assert app_factory().state.runtime is not app.state.runtime
