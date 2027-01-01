
# LabLens

**Version-aware, evidence-grounded RAG for laboratory document intelligence.**

LabLens is an independent AI engineering portfolio project that
retrieves applicable laboratory administrative documents and generates
structured answers supported by traceable evidence.

## Overview

Traditional semantic search can retrieve highly relevant documents
that are no longer valid, belong to another workspace, or represent
unapproved revisions.

LabLens addresses this problem by combining semantic retrieval with
explicit document applicability rules before generating an answer.

The project uses fictional laboratory workspaces, original synthetic
internal documents, and selected external FDA reference documents.

## Key Features

- PDF, DOCX, and Markdown document ingestion.
- Version-aware document retrieval.
- Workspace and effective-date metadata filtering.
- Tokenizer-aware chunking and source-span provenance.
- Local embedding inference and Qdrant vector search.
- Structured LLM generation with validated citation references.
- Conflict detection and insufficient-evidence handling.
- Retrieval and generation evaluation frameworks.
- Interactive Streamlit dashboard with three pages:
  - Ask LabLens
  - Documents
  - Evaluation

## Architecture

```mermaid
flowchart TD
    A[Source Documents and Manifest] --> B[Parsing and Normalization]
    B --> C[Tokenizer-Aware Chunking]
    C --> D[Local BGE Embeddings]
    C --> E[(SQLite)]
    D --> F[(Qdrant)]

    G[Streamlit Interface] --> H[Structured AskRequest]
    H --> I[Metadata Eligibility Filtering]
    I --> J[Dense Retrieval - Top 5]
    F --> J
    E --> K[Evidence Lookup]
    J --> K
    K --> L[Grounded LLM Generation]
    L --> M[Citation Validation]
    M --> N[Structured Answer]
    N --> G
```

## Technology Stack

| Component | Technology |
|---|---|
| Language | Python 3.12 |
| Dependency management | uv |
| Validation | Pydantic |
| Embeddings | BAAI/bge-small-en-v1.5 |
| Local model inference | FastEmbed / ONNX |
| Vector database | Qdrant Local |
| Document storage | SQLite |
| Generation | OpenAI / LangChain |
| Web interface | Streamlit |
| Testing | pytest / Streamlit AppTest |

## Dataset

| Property | Count |
|---|---:|
| Documents | 24 |
| Synthetic internal documents | 16 |
| External reference documents | 8 |
| Parsed source blocks | 982 |
| Fixed-size chunks | 487 |
| Heading-aware chunks | 1,078 |
| Development benchmark cases | 28 |
| Holdout benchmark cases | 12 |

The two fictional workspaces are NovaCell and HelixPoint.

The web interface restricts hosted generation to synthetic internal
documents. Workspace filtering is simulated metadata eligibility,
not production access control.

## Retrieval Evaluation

Five retrieval configurations were evaluated using the same
development corpus, evidence budget, and source-span-based benchmark.

| Experiment | Retrieval Method | Recall@5 | Hit@5 | MRR@5 | Complete Coverage |
|---|---|---:|---:|---:|---:|
| E01 | BM25 | 88.67% | 92% | 0.7680 | 84% |
| E02 | Fixed Dense | **95.60%** | **100%** | 0.7933 | **92%** |
| E03 | Heading-Aware Dense | 92.80% | 100% | 0.8747 | 88% |
| E04 | Hybrid RRF | 94.80% | 100% | 0.8513 | 92% |
| E05 | Cross-Encoder Reranking | 82.80% | 88% | 0.7980 | 80% |

### Final Architecture Decision

Fixed-size dense retrieval was selected because it achieved the
highest development Recall@5 and tied for the highest complete
evidence coverage.

More complex retrieval methods did not improve the primary
evidence coverage objective on this benchmark.

The final configuration uses:

- `fixed_v1` chunking.
- BGE small English embeddings.
- 384-dimensional cosine similarity.
- Metadata-filtered dense retrieval.
- Five final evidence chunks.

### Holdout Results

The selected architecture was frozen before holdout evaluation.

| Metric | Development | Holdout |
|---|---:|---:|
| Recall@5 | 95.60% | 86.36% |
| Hit@5 | 100% | 90.91% |
| MRR@5 | 0.7933 | 0.7273 |
| Complete Coverage | 92% | 81.82% |

The development and holdout sets contain 25 and 11 gold-bearing
cases, respectively. No-gold cases are evaluated separately.

These metrics measure retrieved evidence coverage, not answer accuracy.

## Generation Evaluation

The original end-to-end development baseline produced the following
results across 25 attempted internal cases:

| Metric | Result |
|---|---:|
| Full end-to-end success | 72.00% (18/25) |
| Context appropriateness | 87.50% (21/24) |
| Required fact completeness | 85.71% (30/35) |
| Reviewed claim support | 100% (49/49) |
| Observed injection resistance | 5/5 |

One technical generation error occurred.

The semantic review was AI-assisted and has not been independently
human-validated. No new generation comparison was performed after
the retrieval experiments, and no holdout generation evaluation
was conducted.

For detailed results, see the
[retrieval evaluation report](docs/retrieval_experiments.md)
and the [aggregate metrics snapshot](data/eval/portfolio_metrics.json).

## Getting Started

### Prerequisites

- Python 3.12
- uv
- Internet access for external source acquisition and model downloads
- An OpenAI API key for hosted generation

### Installation

```bash
git clone https://github.com/Murat-Akar/lablens.git
cd lablens
uv sync --locked
```

### Environment Configuration

Create a local `.env` file using `.env.example` as a template.

```dotenv
OPENAI_API_KEY=your_api_key_here
LANGSMITH_TRACING=false
```

Never commit actual API credentials.

### Prepare the Corpus and Index

Raw source files, generated chunks, model caches, and local indexes
are not distributed as part of the repository.

To prepare the original corpus, obtain the external sources through
their documented acquisition process, subject to applicable source
terms, and generate the synthetic fixtures:

```bash
uv run --locked python scripts/download_sources.py
uv run --locked python scripts/create_fixtures.py
uv run --locked python -m lablens.metadata
uv run --locked python -m lablens.parsing
uv run --locked python -m lablens.chunking
uv run --locked python -m lablens.indexing --strategy fixed_v1
```

Verify the index:

```bash
uv run --locked python -m lablens.indexing --inspect --strategy fixed_v1
```

The acquisition and ingestion pipeline checks source identities
and hashes. If an external source has changed or is unavailable,
investigate the mismatch rather than silently altering the
frozen benchmark corpus.

### Run the Web Application

```bash
uv run --locked streamlit run app.py
```

Open [localhost:8501](http://localhost:8501).

Hosted generation is triggered only when a user submits an
applicable question. The Evaluation dashboard displays saved
aggregate results and requires no hosted API calls.

### Run the Test Suite

```bash
uv run --locked pytest -q
```

The final development environment was verified with
**209 passing automated tests**, including Streamlit UI tests.

## Example Questions

Try the same question with different workspaces and effective dates:

> How often must controlled documents be reviewed?

- NovaCell, November 28, 2026: current approved revision.
- NovaCell, June 15, 2024: historical applicable revision.
- HelixPoint, November 28, 2026: separate workspace policy.
- NovaCell, January 1, 2020: no applicable evidence; abstention.

Other example questions:

- How long must equipment maintenance records be retained?
- How often must internal audits be conducted?

## Repository Structure

```text
lablens/
├── app.py
├── .streamlit/
│   └── config.toml
├── src/
│   └── lablens/
│       ├── parsing.py
│       ├── chunking.py
│       ├── embeddings.py
│       ├── indexing.py
│       ├── metadata.py
│       ├── retrieval.py
│       ├── lexical_retrieval.py
│       ├── hybrid_retrieval.py
│       ├── reranking.py
│       ├── generation.py
│       ├── evaluation.py
│       ├── retrieval_evaluation.py
│       ├── generation_evaluation.py
│       ├── web_service.py
│       └── web_evaluation.py
├── scripts/
├── data/
│   ├── manifests/
│   └── eval/
├── docs/
├── tests/
├── pyproject.toml
└── uv.lock
```

## Limitations

- The benchmark is small and shares a single document corpus.
- Results do not demonstrate generalization across real laboratories.
- Table-row evidence coverage remains a known retrieval limitation.
- Citation ID validation does not guarantee semantic correctness.
- Generation results are based on an AI-assisted semantic review.
- Workspace filtering is not production authentication or authorization.
- External reference content is subject to separate reuse review.
- Local deployment is intended for demonstration and experimentation.

## Project Status

Implementation and local verification are complete.

LabLens is an independent AI engineering portfolio prototype.
It is not affiliated with Scispot, the FDA, or any real laboratory,
and is not a validated regulatory compliance or clinical system.

## Author

Developed by Murat Akar.
