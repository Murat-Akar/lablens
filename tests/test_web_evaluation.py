
from unittest.mock import Mock

from streamlit.testing.v1 import AppTest

from lablens.config import PROJECT_ROOT


def test_evaluation_dashboard(monkeypatch):

    ask = Mock(
        side_effect=AssertionError(
            "Evaluation must not execute RAG requests."
        )
    )

    monkeypatch.setattr(
        "lablens.web_service.LabLensService.ask",
        ask,
    )

    app = AppTest.from_file(
        PROJECT_ROOT / "app.py",
        default_timeout=15,
    )

    app.run()

    assert not app.exception

    app.sidebar.radio[0].set_value("Evaluation").run()

    assert not app.exception

    metrics = {
        metric.label: metric.value
        for metric in app.metric
    }

    assert metrics["Development Recall@5"] == "95.60%"
    assert metrics["Holdout Recall@5"] == "86.36%"
    assert metrics["Full end-to-end success"] == "72.00%"

    ask.assert_not_called()


def test_evaluation_missing_snapshot(monkeypatch, tmp_path):

    monkeypatch.setattr(
        "lablens.web_evaluation.PORTFOLIO_METRICS_PATH",
        tmp_path / "missing.json",
    )

    app = AppTest.from_file(
        PROJECT_ROOT / "app.py",
        default_timeout=15,
    )

    app.run()

    app.sidebar.radio[0].set_value("Evaluation").run()

    assert not app.exception

    assert any(
        warning.value == "Evaluation summary unavailable."
        for warning in app.warning
    )
