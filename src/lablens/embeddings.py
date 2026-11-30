
"""Local embedding inference for LabLens."""

import hashlib
from pathlib import Path
from time import perf_counter

import numpy as np

from lablens.chunking import (
    TOKENIZER_REPO,
    TOKENIZER_REVISION,
    MODEL_LIMIT,
    load_tokenizer,
)
from lablens.config import PROJECT_ROOT


MODEL_NAME = "BAAI/bge-small-en-v1.5"
EMBEDDING_DIM = 384
BATCH_SIZE = 8
CPU_THREADS = 2

QUERY_PREFIX = (
    "Represent this sentence for searching relevant passages: "
)

MODEL_CACHE = PROJECT_ROOT / ".cache" / "fastembed"


def validate_vector(vector) -> np.ndarray:
    """Validate and normalize an embedding."""

    vector = np.asarray(vector, dtype=np.float32)

    if vector.shape != (EMBEDDING_DIM,):
        raise ValueError(
            f"Unexpected embedding shape: {vector.shape}"
        )

    if not np.isfinite(vector).all():
        raise ValueError(
            "Embedding contains non-finite values."
        )

    norm = float(np.linalg.norm(vector))

    if norm == 0:
        raise ValueError("Embedding has zero magnitude.")

    return vector / norm


def cosine_similarity(a, b) -> float:
    """Calculate cosine similarity between two embeddings."""

    a = validate_vector(a)
    b = validate_vector(b)

    return float(
        np.clip(np.dot(a, b), -1.0, 1.0)
    )


class EmbeddingEngine:
    def __init__(self):
        from fastembed import TextEmbedding
        from huggingface_hub import snapshot_download

        self.tokenizer, self.tokenizer_sha256 = (
            load_tokenizer()
        )

        MODEL_CACHE.mkdir(
            parents=True, exist_ok=True
        )

        # Download the same model revision used for chunking.
        model_dir = Path(
            snapshot_download(
                repo_id=TOKENIZER_REPO,
                revision=TOKENIZER_REVISION,
                allow_patterns=[
                    "*.json",
                    "*.onnx",
                    "vocab.txt",
                ],
            )
        )

        model_tokenizer_hash = hashlib.sha256(
            (model_dir / "tokenizer.json").read_bytes()
        ).hexdigest()

        if model_tokenizer_hash != self.tokenizer_sha256:
            raise ValueError(
                "Embedding tokenizer does not match "
                "the chunking tokenizer."
            )

        self.model_sha256 = hashlib.sha256(
            (model_dir / "model_optimized.onnx").read_bytes()
        ).hexdigest()

        self.model = TextEmbedding(
            model_name=MODEL_NAME,
            cache_dir=str(MODEL_CACHE),
            specific_model_path=str(model_dir),
            providers=["CPUExecutionProvider"],
            threads=CPU_THREADS,
        )

    def check_input(self, text: str) -> None:
        if not text.strip():
            raise ValueError("Embedding input is empty.")

        count = len(
            self.tokenizer.encode(
                text,
                add_special_tokens=True,
            ).ids
        )

        if count > MODEL_LIMIT:
            raise ValueError(
                f"Input contains {count} tokens. "
                f"Model limit is {MODEL_LIMIT}."
            )

    def embed_passages(
        self, passages: list[str]
    ) -> list[np.ndarray]:

        if not passages:
            return []

        for passage in passages:
            self.check_input(passage)

        vectors = [
            validate_vector(vector)
            for vector in self.model.embed(
                passages,
                batch_size=BATCH_SIZE,
            )
        ]

        if len(vectors) != len(passages):
            raise RuntimeError(
                "Embedding count does not match input count."
            )

        return vectors

    def embed_query(self, question: str) -> np.ndarray:
        if not question.strip():
            raise ValueError("Question is empty.")

        # Apply the BGE retrieval instruction exactly once.
        text = QUERY_PREFIX + question.strip()

        return self.embed_passages([text])[0]


def main():
    print("=" * 60)
    print("LabLens - Local Embedding Inference")
    print("=" * 60)

    start = perf_counter()
    engine = EmbeddingEngine()

    print("Model:", MODEL_NAME)
    print("Revision:", TOKENIZER_REVISION)
    print("Tokenizer SHA-256:", engine.tokenizer_sha256)
    print("Model SHA-256:", engine.model_sha256)
    print("Tokenizer compatibility: verified")
    print("Execution provider: CPU")
    print(
        f"Model initialization: "
        f"{perf_counter() - start:.2f} seconds"
    )

    question = (
        "How often should controlled documents "
        "be reviewed?"
    )

    passages = [
        (
            "A",
            "Controlled documents must be reviewed "
            "every six months.",
        ),
        (
            "B",
            "Controlled documents must be reviewed "
            "every twelve months.",
        ),
        (
            "C",
            "Laboratory procedures require a "
            "semiannual review.",
        ),
        (
            "D",
            "Equipment maintenance records must "
            "be retained for five years.",
        ),
        (
            "E",
            "The football team won its final match.",
        ),
    ]

    start = perf_counter()

    query_vector = engine.embed_query(question)

    passage_vectors = engine.embed_passages(
        [text for _, text in passages]
    )

    elapsed = perf_counter() - start

    print("\nQuery:", question)
    print("Vector shape:", query_vector.shape)
    print("Vector dtype:", query_vector.dtype)
    print(
        "First 10 dimensions:",
        np.round(query_vector[:10], 6),
    )
    print(
        "Vector magnitude:",
        round(float(np.linalg.norm(query_vector)), 6),
    )

    results = []

    for (label, text), vector in zip(
        passages, passage_vectors
    ):
        score = cosine_similarity(
            query_vector, vector
        )
        results.append((score, label, text))

    results.sort(
        key=lambda item: item[0],
        reverse=True,
    )

    print("\nSimilarity ranking:")

    for rank, (score, label, text) in enumerate(
        results, start=1
    ):
        print(f"{rank}. [{label}] Score: {score:.6f}")
        print(f"   {text}")

    print(
        f"\nInference time: {elapsed:.3f} seconds"
    )

    print("Embedding inference complete.")
    print("Paid API calls: 0")


if __name__ == "__main__":
    main()
