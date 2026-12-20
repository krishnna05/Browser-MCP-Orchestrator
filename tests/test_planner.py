import pytest
from mcp import StdioServerParameters
from test_routing import profile, registry

from orchestration.config import WorkflowConfig
from orchestration.planner import plan_execution
from orchestration.router import Router
from orchestration.tools import isolated_launch

TWO = "Compare the features described at https://fastapi.tiangolo.com and https://flask.palletsprojects.com"
THREE = "Compare and verify https://a.org https://b.org https://c.org"


def plan(text, preference="auto", mode="auto", isolated=True, **settings):
    router = Router(registry(profile("one")), text, mode)
    return plan_execution(text, router, WorkflowConfig(**settings), preference, isolated=isolated)


@pytest.mark.parametrize("text", [
    "Extract the title from https://example.com", "Compare two independent sources and summarize differences.",
    "Read https://one.org then use the result at https://two.org",
    "Read https://a.org and follow a link to https://b.org",
    "Check https://a.org before opening https://b.org",
    "Verify https://a.org and b.org", "Try https://a.org and https://b.org",
    "Compare three sources https://a.org and https://b.org",
    "Compare https://a.org and https://b.org:99999",
    "Compare https://A.org and https://a.org:443/",
    "Extract https://one.org and submit to https://two.org",
])
def test_conservative_even_when_forced(text):
    result = plan(text, "parallel")
    assert result.execution_type == "SEQUENTIAL" and result.task_count == 1
    assert result.warnings and result.ordered_tasks[0].assigned_objective == text
    assert not result.ordered_tasks[0].eligibility_for_parallel_execution


def test_order_normalization_and_distinct_paths_and_parameters():
    text = "Extract titles at https://ONE.org https://one.org/ https://one.org/B https://one.org/b?q=1 https://one.org/b?q=2"
    result = plan(text, "parallel")
    assert result == plan(text, "parallel")
    assert [task.original_index for task in result.ordered_tasks] == [0, 2, 3, 4]
    assert [task.target_url for task in result.ordered_tasks] == [
        "https://ONE.org", "https://one.org/B", "https://one.org/b?q=1", "https://one.org/b?q=2",
    ]
    assert result.original_objective == text and result.warnings
    assert all(t.required_information == ["title"] for t in result.ordered_tasks)


@pytest.mark.parametrize("text,options,width", [
    (TWO, {}, 2), (THREE, {}, 3), (THREE, {"mode": "balanced"}, 2),
    (THREE, {"mode": "economy", "preference": "parallel"}, 1),
    (THREE, {"mode": "economy", "economy_parallel": True}, 3),
    (THREE, {"preference": "sequential"}, 1), (THREE, {"parallel_enabled": False}, 1),
    (THREE, {"isolated": False}, 1), (THREE, {"deadline": 0.4}, 1),
    (THREE, {"max_workers_per_run": 1}, 1), (THREE, {"max_global_browser_sessions": 2}, 2),
    (THREE, {"max_tasks_per_run": 2}, 2),
    ("Extract https://a.org/a https://a.org/b", {}, 1),
])
def test_policy_limits(text, options, width):
    result = plan(text, **options)
    assert result.planned_concurrency == width
    assert result.execution_type == ("SEQUENTIAL" if width == 1 else "PARALLEL")
    assert result.estimated_model_call_demand == 1
    assert result.task_count == len(result.ordered_tasks) >= width
    if "max_tasks_per_run" in options:
        assert result.task_count == 3 and "skipped" in result.warnings[0]


@pytest.mark.parametrize("extra", [[], ["--user-data-dir", "shared"], ["--cdp-endpoint", "shared"],
                                   ["--config", "other"], ["--browser", "firefox"]])
def test_isolation_requires_recognized_launch_without_shared_state(extra):
    args = ["-y", "@playwright/mcp@latest", "--isolated", *extra]
    assert isolated_launch(StdioServerParameters(command="npx", args=args)) == (not extra)
    assert not isolated_launch(StdioServerParameters(command="wrapper", args=args))
