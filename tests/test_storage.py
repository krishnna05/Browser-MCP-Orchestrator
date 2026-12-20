import asyncio
import json
import sqlite3
from contextlib import closing
from datetime import datetime, timedelta, timezone

import pytest
from conftest import Browser, Model, evaluation
from test_cost_budget import TOKENS, prices
from test_inference import raw
from test_semantic import OBJECTIVE

from orchestration.graph import run_orchestrator_execution
from orchestration.state import WorkflowStatus, create_initial_state, utc_now
from orchestration.telemetry import Telemetry
from storage.repository import Repository

pytestmark = pytest.mark.anyio


def result(index, *, started=None, duration=10, status="SUCCESS"):
    state = create_initial_state("Private objective")
    state.update(workflow_status=WorkflowStatus(status), termination_reason="Private reason",
                 started_at=started or utc_now())
    item = Telemetry(f"{index:032x}", lambda _: None).finish(state)
    item.duration_ms = duration
    return item


async def save(store, item, category=None):
    await store.start(item.execution_id, item.started_at, item.execution_mode)
    await store.finish(item, category)


@pytest.fixture
async def store(tmp_path):
    repo = Repository(tmp_path / "nested" / "local.db")
    await repo.open()
    try:
        yield repo
    finally:
        repo.db.close()


async def test_schema_and_orphan_recovery_only_after_owner_shutdown(store):
    key = "1" * 32
    await store.start(key, utc_now(), "auto")
    await store.open()
    assert (await store.detail(key))["lifecycle"] == "STARTED"
    with pytest.raises(OSError):
        await Repository(store.db.path).open()
    assert (await store.detail(key))["lifecycle"] == "STARTED"
    with closing(sqlite3.connect(store.db.path)) as db:
        assert db.execute("PRAGMA journal_mode").fetchone()[0] == "wal"
        assert db.execute("PRAGMA user_version").fetchone()[0] == 1
    store.db.close()
    await store.open()
    orphan = await store.detail(key)
    assert orphan["lifecycle"] == "INTERRUPTED" and orphan["workflow_status"] is None
    with pytest.raises(ValueError):
        await store.finish(result(int(key, 16)))


async def test_refuse_foreign_file(tmp_path):
    path = tmp_path / "other.db"
    with closing(sqlite3.connect(path)) as db:
        db.execute("CREATE TABLE other (value TEXT)")
        db.execute("INSERT INTO other VALUES('preserve')")
        db.commit()
    before = path.read_bytes()
    with pytest.raises(sqlite3.DatabaseError):
        await Repository(path).open()
    assert path.read_bytes() == before


async def test_transaction_rollback_and_bounded_lock(store):
    item = result(1)
    await store.start(item.execution_id, item.started_at, item.execution_mode)
    with pytest.raises(ValueError):
        await store.finish(item.model_copy(update={"model_call_count": 1}))
    assert (await store.detail(item.execution_id))["lifecycle"] == "STARTED"
    with closing(sqlite3.connect(store.db.path)) as db:
        db.execute("BEGIN IMMEDIATE")
        with pytest.raises(sqlite3.OperationalError):
            await asyncio.wait_for(store.finish(item), 3)
        assert (await store.detail(item.execution_id))["lifecycle"] == "STARTED"
    await store.finish(item)
    assert (await store.detail(item.execution_id))["lifecycle"] == "FINISHED"


async def test_concurrent_reads_writes_retention_and_ties(store):
    stamp = utc_now()
    store.limit = 4
    items = [result(i, started=stamp) for i in range(10)]
    await asyncio.gather(*(save(store, item) for item in items),
                         *(store.history({}, 1, 4) for _ in items))
    first = await store.history({}, 1, 2)
    second = await store.history({}, 2, 2)
    assert first["total"] == 4
    assert [i["execution_id"] for i in first["items"] + second["items"]] == [
        item.execution_id for item in items[:5:-1]]
    store.limit = 20
    now = datetime.now(timezone.utc)
    recent = result(11, started=(now - timedelta(days=29)).isoformat())
    expired = result(12, started=(now - timedelta(days=31)).isoformat())
    await store.start(expired.execution_id, expired.started_at, "auto")
    await save(store, recent)
    assert await store.delete(expired.execution_id) == "active"
    await store.finish(expired)
    assert not await store.detail(expired.execution_id)
    assert await store.detail(recent.execution_id)


async def test_metadata_duplicate_checkpoint_and_historical_pricing(store):
    model = Model()
    model.answers = [raw(evaluation(), **TOKENS)]
    item = await run_orchestrator_execution(OBJECTIVE, mcp_agent=Browser(), model=model, prices=prices())
    key, call = item.execution_id, item.invocations[0]
    await store.start(key, item.started_at, item.execution_mode)
    await asyncio.gather(store.checkpoint(call), store.checkpoint(call))
    assert (await store.detail(key))["lifecycle"] == "RUNNING"
    await store.finish(item)
    await store.finish(item)
    await store.checkpoint(call)
    store.db.close()
    await store.open()
    await run_orchestrator_execution(OBJECTIVE, mcp_agent=Browser(), model=Model(),
                                     recorder=store, prices=prices(pricing_version="new"))
    detail = await store.detail(key)
    usage = await store.detail(key, True)
    assert len(usage["invocations"]) == 1
    assert usage["invocations"][0]["pricing_snapshot"]["pricing_version"] == "demo-1"
    assert detail["cost_summary"]["estimated_cost_usd"] == "0.014"
    assert not detail["report_available"] and detail["preview"] is None
    with closing(sqlite3.connect(store.db.path)) as db:
        dump = "\n".join(db.iterdump())
    for private in ["Blue tea", "example.org", "Untrusted evidence", "summary_markdown", "execution_steps"]:
        assert private not in dump
    assert await store.delete(key) == "deleted"
    assert (await store.analytics("overview", {}))["invocation_count"] == 1


async def test_full_content_redaction_and_mode_change(store):
    store.full = True
    item = result(2)
    item.objective = "Read https://user:password@site.org/page?private=yes"
    item.final_report = "Report\nCookie: private_cookie\nAuthorization: Bearer private_key\n" + item.objective
    await save(store, item)
    data = await store.detail(item.execution_id)
    assert data["report_available"] and "https://site.org/page" in data["report"]
    assert "private" not in json.dumps(data) and "password" not in json.dumps(data)
    store.full = False
    hidden = await store.detail(item.execution_id)
    assert hidden["preview"] is None and hidden["report"] is None and not hidden["report_available"]


async def test_cancelled_and_incomplete_analytics(store):
    await save(store, result(1, status="FAILED"), "cancelled")
    await store.start("b" * 32, utc_now(), "auto")
    store.db.close()
    await store.open()
    await store.start("a" * 32, utc_now(), "auto")
    for index, status in enumerate(WorkflowStatus, 2):
        await save(store, result(index, duration=index * 10, status=status))
    data = await store.analytics("overview", {})
    assert data["total_executions"] == 8 and data["completion_rate"] == 1 / 8
    assert data["active_executions"] == data["cancelled_executions"] == data["interrupted_executions"] == 1
    assert data["failed_executions"] == data["human_review_executions"] == data["budget_exceeded_executions"] == 1
    assert data["median_duration_ms"] == data["average_duration_ms"] == 35
    assert data["p95_duration_ms"] == 60 and data["duration_samples"] == 6
    assert data["unknown_cost_executions"] == 2 and data["known_cost_samples"] == 6
    assert data["total_tokens"] is None


async def test_disconnect_as_final_commit_completes(store, monkeypatch):
    committed = asyncio.Event()
    original = store.finish
    store.full = True

    async def delayed(item, category):
        await original(item, category)
        committed.set()
        await asyncio.Event().wait()

    monkeypatch.setattr(store, "finish", delayed)
    task = asyncio.create_task(run_orchestrator_execution(OBJECTIVE, mcp_agent=Browser(), model=Model(), recorder=store))
    await asyncio.wait_for(committed.wait(), 3)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    record, = (await store.history({}, 1, 10))["items"]
    assert record["lifecycle"] == "CANCELLED" and record["workflow_status"] is None
    assert record["termination_reason"] == "cancelled" and not record["report_available"]
    assert record["model_call_count"] == 1


async def test_offloaded_database_work_drained_before_cancel_returns(store):
    from threading import Event

    started, release, done = Event(), Event(), Event()

    def blocked(db):
        started.set()
        release.wait(3)
        done.set()

    job = asyncio.create_task(store.db.run(blocked))
    assert await asyncio.to_thread(started.wait, 2)
    job.cancel()
    await asyncio.sleep(0)
    assert not job.done()
    release.set()
    with pytest.raises(asyncio.CancelledError):
        await job
    assert done.is_set()



async def test_conflicting_snapshots_do_not_overwrite_cost(store):
    model = Model()
    model.answers = [raw(evaluation(), **TOKENS)]
    item = await run_orchestrator_execution(OBJECTIVE, mcp_agent=Browser(), model=model, prices=prices())
    key, call = item.execution_id, item.invocations[0]
    await store.start(key, item.started_at, item.execution_mode)
    await store.checkpoint(call)
    with pytest.raises(ValueError):
        await store.checkpoint(call.model_copy(update={"input_tokens": 99}))
    await store.finish(item)
    assert (await store.detail(key, True))["invocations"][0]["input_tokens"] == 10000


async def test_review_gated_requests_are_metadata_only_in_full_mode(store):
    store.full = True
    item = await run_orchestrator_execution("Submit a form", model=Model(), mcp_agent=Browser(), recorder=store)
    detail = await store.detail(item.execution_id)
    assert detail["workflow_status"] == "HUMAN_REVIEW_REQUIRED"
    assert not detail["report_available"] and "Submit a form" not in str(detail)
    analytics = await store.analytics("overview", {})
    assert analytics["known_cost_subtotal_usd"] == "0" and analytics["total_tokens"] is None

