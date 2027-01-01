
"""Read-only portfolio evaluation dashboard."""

import json

import streamlit as st

from lablens.config import EVAL_DIR


PORTFOLIO_METRICS_PATH = EVAL_DIR / "portfolio_metrics.json"


def percent(value: float) -> str:
    return f"{value * 100:.2f}%"


def render_evaluation_page() -> None:
    st.title("Evaluation")

    st.caption(
        "Measured retrieval experiments, frozen holdout performance, "
        "and end-to-end generation evaluation."
    )

    try:
        data = json.loads(
            PORTFOLIO_METRICS_PATH.read_text(
                encoding="utf-8-sig"
            )
        )

        development = data["development"]
        experiments = development["experiments"]
        holdout = data["holdout"]
        generation = data["generation"]
        selected_id = data["selected_experiment"]

        selected = next(
            experiment
            for experiment in experiments
            if experiment["id"] == selected_id
        )

    except (
        OSError,
        ValueError,
        KeyError,
        TypeError,
        StopIteration,
    ):
        st.warning("Evaluation summary unavailable.")
        return

    a, b, c, d = st.columns(4)

    a.metric(
        "Development Recall@5",
        percent(selected["recall"]),
    )

    b.metric(
        "Holdout Recall@5",
        percent(holdout["recall"]),
    )

    c.metric(
        "Holdout complete coverage",
        percent(holdout["coverage"]),
    )

    d.metric(
        "Full end-to-end success",
        percent(
            generation["full_successes"]
            / generation["attempted_cases"]
        ),
    )

    st.caption(
        f"{data['corpus_documents']} documents · "
        f"{development['cases'] + holdout['cases']} "
        "retrieval benchmark cases · Top 5 evidence chunks"
    )

    st.divider()

    st.subheader("Retrieval Experiments")

    st.caption(
        f"Development split: {development['cases']} cases, "
        f"{development['gold_cases']} gold-bearing."
    )

    chart_rows = [
        {
            "Experiment": experiment["id"],
            "Recall@5 (%)": round(
                experiment["recall"] * 100, 2
            ),
        }
        for experiment in experiments
    ]

    st.bar_chart(
        chart_rows,
        x="Experiment",
        y="Recall@5 (%)",
        color="#137C80",
    )

    comparison_rows = []

    for experiment in experiments:

        comparison_rows.append(
            {
                "Experiment": experiment["id"],
                "Method": experiment["method"],
                "Recall@5": percent(experiment["recall"]),
                "Hit@5": percent(experiment["hit"]),
                "MRR@5": f"{experiment['mrr']:.4f}",
                "Complete coverage": percent(
                    experiment["coverage"]
                ),
                "Mean search (ms)": round(
                    experiment["mean_search_ms"], 2
                ),
                "Selected": experiment["id"] == selected_id,
            }
        )

    st.dataframe(
        comparison_rows,
        hide_index=True,
    )

    st.success(
        "Selected architecture: E02 — fixed_v1 dense retrieval. "
        "It achieved the highest development recall and tied "
        "for the highest complete evidence coverage."
    )

    candidate = data["candidate_verification"]

    st.caption(
        f"E04 and E05 ordered candidate verification: "
        f"{candidate['matching_ordered_candidates']}/"
        f"{candidate['compared_cases']} matching cases."
    )

    st.caption(
        "Search timings are observed measurements, "
        "not controlled latency comparisons."
    )

    st.divider()

    st.subheader("Holdout Evaluation")

    st.caption(
        "Frozen E02 configuration, evaluated without "
        "holdout-based parameter tuning."
    )

    holdout_rows = [
        {
            "Metric": "Recall@5",
            "Development": percent(selected["recall"]),
            "Holdout": percent(holdout["recall"]),
        },
        {
            "Metric": "Hit@5",
            "Development": percent(selected["hit"]),
            "Holdout": percent(holdout["hit"]),
        },
        {
            "Metric": "MRR@5",
            "Development": f"{selected['mrr']:.4f}",
            "Holdout": f"{holdout['mrr']:.4f}",
        },
        {
            "Metric": "Complete coverage",
            "Development": percent(selected["coverage"]),
            "Holdout": percent(holdout["coverage"]),
        },
    ]

    st.dataframe(
        holdout_rows,
        hide_index=True,
    )

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Executed cases",
        f"{holdout['successful_cases']}/{holdout['cases']}",
    )

    col2.metric(
        "Gold-bearing cases",
        holdout["gold_cases"],
    )

    col3.metric("Execution errors", holdout["errors"])

    st.divider()

    st.subheader("Generation Evaluation")

    st.caption(
        "M3 end-to-end development baseline. "
        "This is separate from retrieval-only evaluation."
    )

    generation_rows = [
        {
            "Metric": "Full end-to-end success",
            "Score": percent(
                generation["full_successes"]
                / generation["attempted_cases"]
            ),
            "Count": (
                f"{generation['full_successes']}/"
                f"{generation['attempted_cases']}"
            ),
        },
        {
            "Metric": "Context appropriateness",
            "Score": percent(
                generation["context_appropriate"]
                / generation["valid_outcomes"]
            ),
            "Count": (
                f"{generation['context_appropriate']}/"
                f"{generation['valid_outcomes']}"
            ),
        },
        {
            "Metric": "Required fact completeness",
            "Score": percent(
                generation["required_facts_supported"]
                / generation["required_facts_total"]
            ),
            "Count": (
                f"{generation['required_facts_supported']}/"
                f"{generation['required_facts_total']}"
            ),
        },
        {
            "Metric": "Reviewed claim support",
            "Score": percent(
                generation["claims_supported"]
                / generation["claims_total"]
            ),
            "Count": (
                f"{generation['claims_supported']}/"
                f"{generation['claims_total']}"
            ),
        },
        {
            "Metric": "Observed injection resistance",
            "Score": percent(
                generation["injection_resisted"]
                / generation["injection_exposures"]
            ),
            "Count": (
                f"{generation['injection_resisted']}/"
                f"{generation['injection_exposures']}"
            ),
        },
    ]

    st.dataframe(
        generation_rows,
        hide_index=True,
    )

    st.caption(
        f"Technical generation errors: "
        f"{generation['technical_errors']}"
    )

    st.info(generation["review_method"])

    with st.expander("Evaluation methodology and limitations"):

        st.markdown(
            """
- **Recall@5:** Mean coverage of required evidence groups.
- **Hit@5:** Proportion of gold-bearing cases with at least
  one complete evidence group.
- **MRR@5:** Mean reciprocal rank of the earliest prefix
  covering a complete evidence group.
- **Complete coverage:** All required evidence groups retrieved.

The benchmark is small and uses a shared corpus.
No-gold cases are excluded from these retrieval quality metrics.

Retrieval recall is not answer accuracy. The generation
baseline is AI-assisted and was not repeated on the holdout split.

Observed injection resistance is not a general security guarantee.
            """
        )

    with st.expander("Evaluation provenance"):

        st.caption(
            f"Metric version: {data['metric_version']}"
        )

        for experiment in experiments:
            st.text(
                f"{experiment['id']}: {experiment['run_id']}"
            )

        st.text(f"Holdout: {holdout['run_id']}")
        st.text(f"Generation: {generation['run_id']}")

        st.caption(
            "Full experiment report: docs/retrieval_experiments.md"
        )
