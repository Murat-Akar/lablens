
"""Thin integration layer for the LabLens web interface."""

from threading import Lock

from lablens.generation import TOP_K, AnswerResult, generate_answer
from lablens.retrieval import open_retriever
from lablens.schemas import AskRequest


FINAL_STRATEGY = "fixed_v1"


class LabLensService:
    """Coordinate retrieval and generation without changing the backend."""

    def __init__(self) -> None:
        self._retrieval_lock = Lock()
        self._engine = None

    def ask(self, request: AskRequest) -> AnswerResult:
        """Answer an internal synthetic-document question."""

        if request.scope != "internal":
            raise ValueError(
                "The web interface supports internal synthetic documents only."
            )

        with self._retrieval_lock:
            with open_retriever(
                strategy=FINAL_STRATEGY,
                engine=self._engine,
            ) as retriever:

                result = retriever.search(
                    request,
                    top_k=TOP_K,
                )

                self._engine = retriever.engine

        # Local database resources are closed before hosted generation.
        return generate_answer(
            result,
            allow_external=False,
        )
