from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from orchestration import config, graph


@pytest.mark.parametrize("status,banner", [
    ("SUCCESS", "success"),
    ("PARTIAL", "warning"),
    ("BUDGET_EXCEEDED", "warning"),
    ("FAILED", "error"),
    ("HUMAN_REVIEW_REQUIRED", "warning"),
])
def test_terminal_status_visible_and_retained(monkeypatch, status, banner):
    async def stream(**kwargs):
        yield {"event_type": "start", "node_name": "system", "message": "Starting"}
        yield {
            "event_type": "terminal", "status": status, "message": "Reason",
            "result": {"workflow_status": status, "final_report": "Findings", "execution_steps": []},
        }

    settings = config.ProviderConfig(provider="groq", model="test")
    monkeypatch.setattr(config, "load_llm_config", lambda **kwargs: settings)
    monkeypatch.setattr(graph, "stream_orchestrator_execution", stream)
    app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "main.py"), default_timeout=10).run()
    app.text_area[0].set_value("Read example.org").run()
    app.button[0].click().run()
    assert not app.exception
    assert app.status[0].state == ("complete" if status == "SUCCESS" else "error")
    assert app.status[0].label.startswith(status)
    app.run()
    assert getattr(app, banner)[0].value == status
    assert app.text[0].value == "Findings"
