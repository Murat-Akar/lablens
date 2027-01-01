
"""LabLens — version-aware laboratory document intelligence."""

from datetime import date

import streamlit as st

from lablens.generation import AnswerResult
from lablens.metadata import is_eligible, load_manifest
from lablens.schemas import AskRequest
from lablens.web_service import LabLensService
from lablens.web_evaluation import render_evaluation_page


st.set_page_config(
    page_title="LabLens",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="expanded",
)


WORKSPACES = {
    "novacell": "NovaCell",
    "helixpoint": "HelixPoint",
}


@st.cache_resource
def get_service() -> LabLensService:
    return LabLensService()


def format_workspace(value: str) -> str:
    return WORKSPACES[value]


def render_sidebar() -> str:
    with st.sidebar:
        st.title("🔬 LabLens")
        st.caption("Laboratory document intelligence")

        st.divider()

        page = st.radio(
            "Navigation",
            ["Ask LabLens", "Documents", "Evaluation"],
            label_visibility="collapsed",
        )

        st.divider()

        st.markdown("**Retrieval configuration**")
        st.caption("Dense vector search · fixed_v1")
        st.caption("Metadata-filtered · Top 5 evidence chunks")

        st.divider()

        st.caption(
            "Independent portfolio prototype using fictional "
            "laboratory workspaces and synthetic internal documents."
        )

    return page


def render_answer(answer: AnswerResult) -> None:
    st.subheader("Answer")

    st.caption(
        f"{format_workspace(answer.request.workspace)} · "
        f"As of {answer.request.as_of}"
    )

    st.text(answer.request.question)

    cited_ids = {
        evidence_id
        for claim in answer.claims
        for evidence_id in claim.evidence_ids
    }

    with st.container(border=True):

        if answer.status == "answered":
            st.success("Answered")

        elif answer.status == "conflict":
            st.warning("Conflicting applicable evidence")

        elif answer.status == "partial":
            st.warning("Partial answer")

        elif answer.status == "clarification_required":
            st.info("Clarification required")

        else:
            st.info("Insufficient evidence")

        for claim in answer.claims:
            citations = " ".join(
                f"[{eid}]" for eid in claim.evidence_ids
            )
            st.text(f"{claim.text} {citations}")

        for limitation in answer.limitations:
            st.caption(f"Limitation: {limitation}")

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Eligible documents",
        len(answer.eligible_doc_ids),
    )

    col2.metric(
        "Retrieved chunks",
        len(answer.evidence),
    )

    col3.metric(
        "Cited passages",
        len(cited_ids),
    )

    st.divider()

    st.subheader("Cited Evidence")

    if not cited_ids:
        st.caption("No evidence was cited.")

    for evidence in answer.evidence:

        if evidence.evidence_id not in cited_ids:
            continue

        label = (
            f"[{evidence.evidence_id}] "
            f"{evidence.doc_id} — {evidence.title}"
        )

        with st.expander(label, expanded=True):

            c1, c2, c3 = st.columns(3)

            c1.markdown(f"**Revision:** {evidence.revision}")
            c2.markdown(f"**Status:** {evidence.status}")
            c3.markdown(f"**Rank:** {evidence.rank}")

            st.caption(
                f"Effective from: {evidence.effective_from or 'N/A'} · "
                f"Effective until (exclusive): "
                f"{evidence.effective_to or 'Open-ended'}"
            )

            st.text(evidence.excerpt)

            anchors = list(
                dict.fromkeys(
                    span.source_anchor
                    for span in evidence.source_spans
                )
            )

            st.caption("Source location: " + "; ".join(anchors))
            st.caption(f"Chunk ID: {evidence.chunk_id}")

    with st.expander("Usage & Performance"):

        usage = answer.usage

        cost_label = (
            f"${usage.estimated_cost_usd:.6f}"
            if usage.estimated_cost_usd is not None
            else "Unavailable"
        )

        a, b, c = st.columns(3)

        a.metric("API calls", answer.api_calls)

        b.metric(
            "Total tokens",
            usage.total_tokens
            if usage.total_tokens is not None
            else "N/A",
        )

        c.metric("Estimated cost (USD)", cost_label)

        st.caption(f"Model: {answer.model or 'No hosted model used'}")

        latency = {
            "Embedding": answer.query_embedding_ms,
            "Vector search": answer.search_ms,
            "Evidence lookup": answer.lookup_ms,
            "Generation": answer.generation_ms,
        }

        st.dataframe(
            [
                {
                    "Stage": stage,
                    "Time (ms)": round(value, 2),
                }
                for stage, value in latency.items()
            ],
            hide_index=True,
        )

        st.caption(f"Trace ID: {answer.trace_id}")
        st.caption(f"Index build: {answer.build_id}")


def render_ask_page() -> None:
    st.title("Ask LabLens")

    st.caption(
        "Find applicable laboratory policies and receive "
        "answers grounded in cited document evidence."
    )

    with st.form("ask_form"):

        left, right = st.columns(2)

        with left:
            workspace = st.selectbox(
                "Workspace",
                options=list(WORKSPACES),
                format_func=format_workspace,
            )

        with right:
            as_of = st.date_input(
                "Effective date",
                value=date.today(),
            )

        question = st.text_area(
            "Question",
            placeholder=(
                "How often must controlled documents be reviewed?"
            ),
            max_chars=1500,
            height=100,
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

                with st.spinner(
                    "Retrieving applicable evidence and generating answer..."
                ):
                    answer = get_service().ask(request)

                st.session_state["answer"] = answer

            except Exception as exc:
                st.error(
                    f"Request failed ({type(exc).__name__}). "
                    "Check local index files and API configuration."
                )

    if "answer" in st.session_state:
        render_answer(st.session_state["answer"])

    else:
        with st.expander("Example questions"):

            st.markdown(
                "- How often must controlled documents be reviewed?\n"
                "- How long must equipment maintenance records be retained?\n"
                "- How often must internal audits be conducted?"
            )


def render_documents_page() -> None:
    st.title("Documents")

    st.caption(
        "Explore document revisions, lifecycle states, "
        "and applicability to a selected workspace and date."
    )

    try:
        documents = load_manifest()

    except Exception as exc:
        st.error(
            f"Unable to load the document manifest "
            f"({type(exc).__name__})."
        )
        return

    left, right = st.columns(2)

    with left:
        workspace = st.selectbox(
            "Workspace",
            options=list(WORKSPACES),
            format_func=format_workspace,
            key="documents_workspace",
        )

    with right:
        as_of = st.date_input(
            "Effective date",
            value=date.today(),
            key="documents_date",
        )

    request = AskRequest(
        question="Document applicability inspection",
        workspace=workspace,
        scope="internal",
        as_of=as_of,
    )

    scoped_documents = [
        document
        for document in documents
        if document.source_type == "internal"
        and document.synthetic
        and document.tenant_id == workspace
    ]

    eligible_documents = [
        document
        for document in scoped_documents
        if is_eligible(document, request)
    ]

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "Workspace documents",
        len(scoped_documents),
    )

    c2.metric(
        "Applicable on selected date",
        len(eligible_documents),
    )

    c3.metric(
        "Not applicable",
        len(scoped_documents) - len(eligible_documents),
    )

    eligible_only = st.checkbox(
        "Show applicable documents only",
        value=False,
    )

    visible_documents = (
        eligible_documents
        if eligible_only
        else scoped_documents
    )

    visible_documents = sorted(
        visible_documents,
        key=lambda document: document.doc_id,
    )

    rows = []

    for document in visible_documents:

        applicable = is_eligible(document, request)

        rows.append(
            {
                "Document ID": document.doc_id,
                "Title": document.title,
                "Family": document.family_id,
                "Revision": document.revision,
                "Status": document.status,
                "Effective from": document.effective_from,
                "Effective until (exclusive)": document.effective_to,
                "Applicable": applicable,
            }
        )

    if rows:

        st.dataframe(
            rows,
            hide_index=True,
        )

    else:
        st.info(
            "No documents match the selected filters."
        )

    st.caption(
        "Applicability uses the same metadata eligibility "
        "rules as the retrieval backend."
    )

    st.caption(
        "Workspace selection is simulated filtering, "
        "not production access control."
    )


def main() -> None:

    page = render_sidebar()

    if page == "Ask LabLens":
        render_ask_page()

    elif page == "Documents":
        render_documents_page()

    elif page == "Evaluation":
        render_evaluation_page()


if __name__ == "__main__":
    main()
