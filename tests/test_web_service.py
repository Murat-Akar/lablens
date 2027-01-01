
from contextlib import contextmanager
from datetime import date
from unittest.mock import Mock, sentinel

import pytest

from lablens.schemas import AskRequest
from lablens.web_service import LabLensService


def test_service_initialization_is_lazy(monkeypatch):
    opener = Mock()
    generator = Mock()

    monkeypatch.setattr(
        "lablens.web_service.open_retriever",
        opener,
    )

    monkeypatch.setattr(
        "lablens.web_service.generate_answer",
        generator,
    )

    LabLensService()

    opener.assert_not_called()
    generator.assert_not_called()


def test_service_reuses_engine_and_closes_retriever(monkeypatch):
    engines = []
    events = []

    request = AskRequest(
        question="How often must documents be reviewed?",
        workspace="novacell",
        as_of=date(2026, 11, 28),
    )

    retriever = Mock()
    retriever.engine = sentinel.engine
    retriever.search.return_value = sentinel.result

    @contextmanager
    def fake_open_retriever(*, strategy, engine):
        assert strategy == "fixed_v1"

        engines.append(engine)
        events.append("open")

        try:
            yield retriever

        finally:
            events.append("close")

    def fake_generate(result, *, allow_external):
        assert result is sentinel.result
        assert allow_external is False
        assert events[-1] == "close"

        events.append("generate")

        return sentinel.answer

    monkeypatch.setattr(
        "lablens.web_service.open_retriever",
        fake_open_retriever,
    )

    monkeypatch.setattr(
        "lablens.web_service.generate_answer",
        fake_generate,
    )

    service = LabLensService()

    assert service.ask(request) is sentinel.answer
    assert service.ask(request) is sentinel.answer

    assert engines == [None, sentinel.engine]

    assert events == [
        "open", "close", "generate",
        "open", "close", "generate",
    ]

    assert retriever.search.call_count == 2

    retriever.search.assert_called_with(
        request,
        top_k=5,
    )


def test_service_rejects_external_scope(monkeypatch):
    opener = Mock()

    monkeypatch.setattr(
        "lablens.web_service.open_retriever",
        opener,
    )

    request = AskRequest(
        question="What is the document policy?",
        scope="external",
        as_of=date(2026, 11, 28),
    )

    service = LabLensService()

    with pytest.raises(
        ValueError,
        match="internal synthetic documents only",
    ):
        service.ask(request)

    opener.assert_not_called()
