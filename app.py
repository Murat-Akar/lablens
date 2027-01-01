
"""LabLens Streamlit application."""

from datetime import date

import streamlit as st

from lablens.schemas import AskRequest
from lablens.web_service import LabLensService


st.set_page_config(
    page_title="LabLens",
    page_icon="🔬",
    layout="wide",
)


@st.cache_resource
def get_service() -> LabLensService:
    return LabLensService()


st.title("LabLens")

st.caption(
    "Version-aware, evidence-grounded laboratory document retrieval."
)

with st.form("ask_lablens"):
    left, right = st.columns(2)

    with left:
        workspace = st.selectbox(
            "Workspace",
            options=["novacell", "helixpoint"],
        )

    with right:
        as_of = st.date_input(
            "Effective date",
            value=date.today(),
        )

    question = st.text_area(
        "Question",
        placeholder="How often must controlled documents be reviewed?",
        max_chars=1500,
    )

    submitted = st.form_submit_button(
        "Ask LabLens",
        type="primary",
    )


if submitted:
    st.session_state.pop("answer", None)

    if not question.strip():
        st.warning("Please enter a question.")

    else:
        try:
            request = AskRequest(
                question=question,
                workspace=workspace,
                scope="internal",
                as_of=as_of,
            )

            with st.spinner("Retrieving evidence and generating answer..."):
                answer = get_service().ask(request)

            st.session_state["answer"] = answer

        except Exception as exc:
            st.error(
                f"Request failed ({type(exc).__name__}). "
                "Check local index files and API configuration."
            )


if "answer" in st.session_state:
    answer = st.session_state["answer"]

    st.divider()
    st.subheader("Answer")

    st.caption(
        f"Workspace: {answer.request.workspace} | "
        f"Effective date: {answer.request.as_of}"
    )

    st.text(answer.request.question)

    st.write(f"Status: **{answer.status}**")

    cited_ids = set()

    for claim in answer.claims:
        citations = " ".join(
            f"[{eid}]" for eid in claim.evidence_ids
        )

        st.text(f"{claim.text} {citations}")
        cited_ids.update(claim.evidence_ids)

    for limitation in answer.limitations:
        st.info(limitation)

    st.subheader("Cited Evidence")

    if not cited_ids:
        st.caption("No cited evidence.")

    for evidence in answer.evidence:
        if evidence.evidence_id not in cited_ids:
            continue

        with st.expander(
            f"[{evidence.evidence_id}] "
            f"{evidence.doc_id} — {evidence.title}"
        ):
            st.write(f"Revision: {evidence.revision}")
            st.write(f"Status: {evidence.status}")

            st.text(evidence.excerpt)

            anchors = list(
                dict.fromkeys(
                    span.source_anchor
                    for span in evidence.source_spans
                )
            )

            st.caption("Source: " + "; ".join(anchors))

    with st.expander("Usage and Performance"):
        st.write(f"API calls: {answer.api_calls}")
        st.write(f"Model: {answer.model or 'None'}")

        st.json(answer.usage.model_dump(mode="json"))

        st.write(f"Embedding: {answer.query_embedding_ms:.2f} ms")
        st.write(f"Search: {answer.search_ms:.2f} ms")
        st.write(f"Lookup: {answer.lookup_ms:.2f} ms")
        st.write(f"Generation: {answer.generation_ms:.2f} ms")
