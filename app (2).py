"""ScholarLens AI — Local document question answering and research assistant.

Run with:
    python -m streamlit run app.py
"""

from __future__ import annotations

import html
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

import pandas as pd
import streamlit as st

from engine import (
    Passage,
    SearchResult,
    build_index,
    compute_corpus_stats,
    extract_answer,
    extract_top_keywords,
    format_history_markdown,
    format_quiz_markdown,
    format_summary_markdown,
    generate_quiz,
    generate_summary,
    grade_quiz_answer,
    highlight_text,
    load_demo_passages,
    read_document_bytes,
    search_passages,
)
from styles import CUSTOM_CSS

DEMO_CSV = Path(__file__).parent / "data" / "sample_documents.csv"
EXAMPLE_QUESTIONS = [
    "What is retrieval-based question answering?",
    "How do computers understand human language?",
    "Do scanned PDFs need OCR?",
    "What about privacy and fairness in AI?",
]

st.set_page_config(
    page_title="ScholarLens AI",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded",
)
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Helpers & State Management
# ---------------------------------------------------------------------------

def _init_state() -> None:
    if "passages" not in st.session_state:
        demo = load_demo_passages(DEMO_CSV)
        st.session_state.passages = demo
        st.session_state.doc_pages = _infer_page_counts(demo)
        st.session_state.corpus_version = 1
    st.session_state.setdefault("history", [])
    st.session_state.setdefault("last_result", None)
    st.session_state.setdefault("query_input", "")
    st.session_state.setdefault("pending_query", None)
    st.session_state.setdefault("pending_reopen", None)
    st.session_state.setdefault("top_k", 4)
    st.session_state.setdefault("quiz_feedback", None)
    st.session_state.setdefault("quiz_version", 0)
    st.session_state.setdefault("quiz_seed", None)
    st.session_state.setdefault("upload_notes", [])
    st.session_state.setdefault("selected_scope", "All loaded documents")


def _infer_page_counts(passages: List[Passage]) -> Dict[str, int]:
    pages_by_doc: Dict[str, set] = defaultdict(set)
    for p in passages:
        pages_by_doc[p.source].add(p.page)
    return {doc: len(pgs) for doc, pgs in pages_by_doc.items()}


def _reset_derived_outputs() -> None:
    """Clear stale summaries, quizzes, and search history when corpus changes."""
    st.session_state.history = []
    st.session_state.last_result = None
    st.session_state.pop("summary_points", None)
    st.session_state.pop("quiz_items", None)
    st.session_state.quiz_feedback = None
    st.session_state.quiz_version += 1
    st.session_state.corpus_version += 1
    st.session_state.selected_scope = "All loaded documents"


def _remove_document(doc_name: str) -> None:
    """Remove a single document from the active corpus cleanly."""
    st.session_state.passages = [p for p in st.session_state.passages if p.source != doc_name]
    st.session_state.doc_pages.pop(doc_name, None)
    _reset_derived_outputs()


def _badge_class(confidence: str) -> str:
    if confidence == "Strong match":
        return "sl-badge sl-badge-strong"
    if confidence == "Good match":
        return "sl-badge sl-badge-good"
    return "sl-badge sl-badge-partial"


@st.cache_resource(show_spinner=False)
def _cached_index(corpus_signature: Tuple[Tuple[str, int, str], ...]):
    """Cache the TF-IDF index so repeated queries run instantaneously."""
    rebuilt = [
        Passage(source=src, page=pg, text=txt, chunk_id=i)
        for i, (src, pg, txt) in enumerate(corpus_signature, start=1)
    ]
    return build_index(rebuilt)


def _run_question(question: str, active_passages: List[Passage], top_k: int) -> None:
    cleaned = question.strip()
    if not cleaned:
        st.warning("Enter a question before searching.")
        return
    if not active_passages:
        st.warning("No documents are loaded. Upload a file or load the demo knowledge base.")
        return

    signature = tuple((p.source, p.page, p.text) for p in active_passages)
    index = _cached_index(signature)
    matches = search_passages(cleaned, index, top_k=top_k)

    if not matches:
        st.session_state.last_result = {
            "query": cleaned,
            "answer": "",
            "citations": [],
            "matches": [],
        }
        return

    answer_text, citations = extract_answer(cleaned, matches, max_sentences=2)
    record = {
        "query": cleaned,
        "answer": answer_text,
        "citations": citations,
        "matches": matches,
    }
    st.session_state.last_result = record
    # Keep the most recent unique questions at the front of history.
    st.session_state.history = [
        item for item in st.session_state.history if item["query"].lower() != cleaned.lower()
    ]
    st.session_state.history.insert(0, record)
    st.session_state.history = st.session_state.history[:10]


def _render_answer_card(record: dict) -> None:
    matches: List[SearchResult] = record["matches"]
    top = matches[0]
    all_terms = sorted({t for m in matches[:2] for t in m.matched_terms})

    safe_answer_html = highlight_text(record["answer"], all_terms)
    badge_cls = _badge_class(top.confidence)
    score_pct = int(round(min(top.score / 0.45, 1.0) * 100))

    citation_chips = "".join(
        f'<span class="sl-chip">📄 {html.escape(src)} · p.{pg}</span>'
        for src, pg in record["citations"]
    )
    if not citation_chips:
        citation_chips = (
            f'<span class="sl-chip">📄 {html.escape(top.passage.source)} · p.{top.passage.page}</span>'
        )

    st.markdown(
        f"""
        <div class="sl-answer-card">
            <div class="sl-answer-header">
                <span class="sl-answer-label">Extracted Answer</span>
                <span class="{badge_cls}">{html.escape(top.confidence)} · {top.score:.3f}</span>
            </div>
            <p class="sl-answer-text">{safe_answer_html}</p>
            <div class="sl-answer-footer">
                {citation_chips}
                <span class="sl-chip">🎯 Relative relevance: {score_pct}%</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.caption(
        "This answer is extracted directly from your loaded documents (no hallucinated text). "
        "Highlighted words indicate matched concepts. Verify details in the evidence cards below."
    )


def _render_evidence_list(matches: List[SearchResult], show_breakdown: bool) -> None:
    st.markdown("#### Supporting evidence")
    for idx, res in enumerate(matches, start=1):
        bar_width = max(6, int(round(min(res.score / 0.45, 1.0) * 100)))
        header = (
            f"Source {idx}: {res.passage.source} · Page {res.passage.page} · "
            f"{res.confidence} ({res.score:.3f})"
        )
        with st.expander(header, expanded=(idx == 1)):
            breakdown_html = ""
            if show_breakdown:
                breakdown_html = (
                    f"<span>Word TF-IDF: <b>{res.word_score:.3f}</b></span>"
                    f"<span>Char n-gram: <b>{res.char_score:.3f}</b></span>"
                )
            st.markdown(
                f"""
                <div class="sl-score-row">
                    <span>Relevance</span>
                    <div class="sl-bar-track">
                        <div class="sl-bar-fill" style="width:{bar_width}%;"></div>
                    </div>
                    <span><b>{res.score:.3f}</b></span>
                    {breakdown_html}
                </div>
                <p class="sl-passage-text">{highlight_text(res.passage.text, res.matched_terms)}</p>
                """,
                unsafe_allow_html=True,
            )


def _render_topic_chips(keywords: List[Tuple[str, float]]) -> None:
    if not keywords:
        return
    chips_html = "".join(
        f'<span class="sl-topic-chip">#{html.escape(term)}</span>'
        for term, _ in keywords
    )
    st.markdown(f'<div class="sl-topics-wrap">{chips_html}</div>', unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# App Initialization & Sidebar
# ---------------------------------------------------------------------------

_init_state()

with st.sidebar:
    st.markdown("## 📚 ScholarLens AI")
    st.caption("Evidence-grounded research assistant")
    st.divider()

    st.markdown("##### Add your documents")
    uploaded_files = st.file_uploader(
        "Upload PDF, TXT, or Markdown files",
        type=["pdf", "txt", "md"],
        accept_multiple_files=True,
        help="Upload selectable-text PDFs, .txt, or .md files. Scanned image PDFs require OCR first.",
    )
    upload_mode = st.radio(
        "When processing uploads",
        options=["Replace current documents", "Add to existing documents"],
        index=0,
    )

    if st.button("Process uploaded files", type="primary", width="stretch"):
        if not uploaded_files:
            st.warning("Choose at least one PDF, TXT, or MD file first.")
        else:
            new_passages: List[Passage] = []
            new_pages: Dict[str, int] = {}
            notes: List[Tuple[str, str]] = []

            with st.spinner("Extracting text and building search index..."):
                for uploaded in uploaded_files:
                    try:
                        extracted, total_pages, empty_pages = read_document_bytes(
                            uploaded.getvalue(), uploaded.name
                        )
                        if not extracted:
                            notes.append(
                                (
                                    "warning",
                                    f"**{uploaded.name}**: No readable text found across {total_pages} page(s)/section(s). "
                                    "Scanned PDFs require OCR before indexing.",
                                )
                            )
                            continue
                        new_passages.extend(extracted)
                        new_pages[uploaded.name] = total_pages
                        if empty_pages:
                            preview = ", ".join(str(n) for n in empty_pages[:6])
                            notes.append(
                                (
                                    "warning",
                                    f"**{uploaded.name}**: Indexed {len(extracted)} passages "
                                    f"(skipped {len(empty_pages)} empty/image page(s): {preview}).",
                                )
                            )
                        else:
                            notes.append(
                                (
                                    "success",
                                    f"**{uploaded.name}**: Indexed {len(extracted)} passages from {total_pages} page(s).",
                                )
                            )
                    except Exception as exc:
                        notes.append(("error", f"**{uploaded.name}**: {exc}"))

            st.session_state.upload_notes = notes
            if new_passages:
                if upload_mode == "Add to existing documents":
                    replaced_names = set(new_pages.keys())
                    kept = [p for p in st.session_state.passages if p.source not in replaced_names]
                    st.session_state.passages = kept + new_passages
                    merged_pages = dict(st.session_state.doc_pages)
                    merged_pages.update(new_pages)
                    st.session_state.doc_pages = merged_pages
                else:
                    st.session_state.passages = new_passages
                    st.session_state.doc_pages = new_pages
                _reset_derived_outputs()
                st.rerun()

    for level, message in st.session_state.upload_notes:
        if level == "success":
            st.success(message)
        elif level == "warning":
            st.warning(message)
        else:
            st.error(message)

    if st.button("Load demo knowledge base", width="stretch"):
        demo = load_demo_passages(DEMO_CSV)
        st.session_state.passages = demo
        st.session_state.doc_pages = _infer_page_counts(demo)
        st.session_state.upload_notes = []
        _reset_derived_outputs()
        st.rerun()

    st.divider()
    st.markdown("##### Loaded documents")
    counts_by_doc: Dict[str, int] = defaultdict(int)
    for p in st.session_state.passages:
        counts_by_doc[p.source] += 1

    if counts_by_doc:
        for doc_name in sorted(counts_by_doc):
            pg_count = st.session_state.doc_pages.get(doc_name, 0)
            psg_count = counts_by_doc[doc_name]
            d_col, rm_col = st.columns([4.4, 1])
            d_col.markdown(
                f"""
                <div class="sl-doc-item">
                    <div class="sl-doc-name">📄 {html.escape(doc_name)}</div>
                    <div class="sl-doc-meta">{pg_count} page(s) · {psg_count} passage(s)</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            if rm_col.button("✕", key=f"rm_{doc_name}", help=f"Remove {doc_name}"):
                _remove_document(doc_name)
                st.rerun()
    else:
        st.caption("No documents currently loaded.")

    st.divider()
    st.caption(
        "🔒 **Private & local:** Processing runs entirely on your computer using "
        "hybrid TF-IDF search—no API keys or cloud uploads."
    )


# ---------------------------------------------------------------------------
# Hero Header, Metrics & Pipeline Guide
# ---------------------------------------------------------------------------

all_passages: List[Passage] = st.session_state.passages
all_docs = sorted({p.source for p in all_passages})
total_pages_indexed = sum(st.session_state.doc_pages.get(d, 0) for d in all_docs)

st.markdown(
    """
    <div class="sl-hero">
        <div class="sl-eyebrow">⚡ Local NLP · Hybrid TF-IDF Retrieval · No API Key</div>
        <h1>ScholarLens AI</h1>
        <p>Ask questions across your PDFs, TXT, or Markdown notes, inspect exact page-level
        evidence, generate traceable summaries, and quiz yourself—completely offline.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

m1, m2, m3, m4 = st.columns(4)
m1.metric("Documents loaded", len(all_docs))
m2.metric("Pages indexed", total_pages_indexed)
m3.metric("Searchable passages", len(all_passages))
m4.metric("Retrieval engine", "Hybrid TF-IDF")

with st.expander("ℹ️ How ScholarLens AI works (click to understand)", expanded=False):
    st.markdown(
        """
        <div class="sl-steps-grid">
            <div class="sl-step-card">
                <div class="sl-step-num">1</div>
                <div class="sl-step-title">Clean & Chunk</div>
                <div class="sl-step-desc">Document text is cleaned (fixing line-break hyphens, ligatures,
                and Markdown syntax) and split into overlapping, sentence-aware passages with page numbers.</div>
            </div>
            <div class="sl-step-card">
                <div class="sl-step-num">2</div>
                <div class="sl-step-title">Hybrid TF-IDF Search</div>
                <div class="sl-step-desc">Questions are matched using <b>72% word TF-IDF</b> (precision
                & key phrases) + <b>28% character n-grams</b> (word forms & minor typos) plus common acronyms.</div>
            </div>
            <div class="sl-step-card">
                <div class="sl-step-num">3</div>
                <div class="sl-step-title">Verify the Evidence</div>
                <div class="sl-step-desc">Instead of inventing text, answers are extracted directly
                from the highest-scoring sentences so you can verify every claim against its source page.</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.caption(
        "Tip: Relevance scores are cosine similarity signals (typically 0.15–0.45 for short passages), "
        "not percentage probabilities. **Strong match** ≥ 0.30 · **Good match** ≥ 0.18 · **Partial match** < 0.18."
    )

# Optional document scope filter when multiple documents are loaded.
active_passages = all_passages
scope_label = "All loaded documents"
if len(all_docs) > 1:
    scope_options = ["All loaded documents"] + all_docs
    if st.session_state.selected_scope not in scope_options:
        st.session_state.selected_scope = "All loaded documents"
    scope_label = st.selectbox(
        "Active scope",
        options=scope_options,
        key="selected_scope",
        help="Focus search, summaries, quizzes, and library view on a single document or all of them.",
    )
    if scope_label != "All loaded documents":
        active_passages = [p for p in all_passages if p.source == scope_label]
elif len(all_docs) == 1:
    scope_label = all_docs[0]

# Handle queued actions cleanly before rendering form widgets.
if st.session_state.pending_reopen is not None:
    reopened = st.session_state.pending_reopen
    st.session_state.pending_reopen = None
    st.session_state.query_input = reopened["query"]
    st.session_state.last_result = reopened
elif st.session_state.pending_query:
    queued = st.session_state.pending_query
    st.session_state.pending_query = None
    st.session_state.query_input = queued
    _run_question(queued, active_passages, top_k=st.session_state.top_k)


# ---------------------------------------------------------------------------
# Main Feature Tabs
# ---------------------------------------------------------------------------

tab_ask, tab_summary, tab_quiz, tab_library = st.tabs(
    ["💬 Ask your documents", "📝 Smart summary", "🧠 Quiz generator", "📂 Document library"]
)

# ---------- TAB 1: Ask your documents ----------
with tab_ask:
    st.subheader("Ask a question")
    st.caption("Ask in plain English—or use acronyms like AI, ML, NLP, OCR, QA, LLM, and RAG.")

    with st.form("ask_form", clear_on_submit=False):
        c_query, c_k = st.columns([4, 1])
        with c_query:
            query_text = st.text_input(
                "Your question",
                key="query_input",
                placeholder="e.g. What is retrieval-based question answering?",
                label_visibility="collapsed",
            )
        with c_k:
            top_k = st.selectbox(
                "Evidence count",
                options=[3, 4, 5, 6],
                key="top_k",
                label_visibility="collapsed",
                help="Maximum number of supporting source passages to display.",
            )
        c_btn, c_chk = st.columns([1.2, 3.8])
        with c_btn:
            submitted = st.form_submit_button("Find answer", type="primary", width="stretch")
        with c_chk:
            show_breakdown = st.checkbox(
                "Show score breakdown (word vs. character similarity)",
                value=False,
            )

    if submitted:
        _run_question(query_text, active_passages, top_k=top_k)

    # Quick-try examples (helpful for first-time users exploring the demo corpus).
    if all_docs == ["AI Foundations Demo"]:
        st.caption("Try an example question:")
        row1 = st.columns(2)
        row2 = st.columns(2)
        for col, sample_q in zip(row1 + row2, EXAMPLE_QUESTIONS):
            if col.button(sample_q, key=f"ex_{sample_q}", width="stretch"):
                st.session_state.pending_query = sample_q
                st.rerun()

    st.markdown("")
    result = st.session_state.last_result
    if not active_passages:
        st.info("No documents loaded yet. Upload a PDF, TXT, or Markdown file in the sidebar—or click **Load demo knowledge base**.")
    elif result is None:
        st.info(
            "Type a question above (or click an example) to retrieve an evidence-backed answer "
            "from your documents."
        )
    elif not result["matches"]:
        st.warning(
            f"No strong match found for **“{result['query']}”**. "
            "Try rephrasing with key topic words from the document, checking the **Document library** tab, "
            "or uploading a file covering this topic."
        )
    else:
        _render_answer_card(result)
        _render_evidence_list(result["matches"], show_breakdown=show_breakdown)

    if st.session_state.history:
        with st.expander(f"🕘 Recent questions ({len(st.session_state.history)})", expanded=False):
            ha_col, hb_col = st.columns([1.5, 1])
            with ha_col:
                st.download_button(
                    "Export Q&A history (.md)",
                    data=format_history_markdown(st.session_state.history).encode("utf-8"),
                    file_name="scholarlens_qa_history.md",
                    mime="text/markdown",
                    width="stretch",
                )
            with hb_col:
                if st.button("Clear history", width="stretch"):
                    st.session_state.history = []
                    st.session_state.last_result = None
                    st.rerun()

            for idx, item in enumerate(st.session_state.history):
                top_score = item["matches"][0].score
                h_col1, h_col2 = st.columns([4, 1])
                h_col1.markdown(
                    f"**{item['query']}**  \n`{top_score:.3f}` · {item['matches'][0].confidence}"
                )
                if h_col2.button("Reopen", key=f"hist_{idx}", width="stretch"):
                    st.session_state.pending_reopen = item
                    st.rerun()


# ---------- TAB 2: Smart summary ----------
with tab_summary:
    st.subheader("Document summary")
    st.caption(
        "Extracts key concepts and the most central, non-redundant sentences "
        "using TF-IDF centroid similarity—every point links back to its source page."
    )

    if active_passages:
        top_topics = extract_top_keywords(active_passages, top_n=10)
        if top_topics:
            st.caption("Key concepts detected:")
            _render_topic_chips(top_topics)

    s_col1, s_col2 = st.columns([3, 1.2])
    with s_col1:
        summary_len = st.slider("Number of key points", min_value=3, max_value=10, value=5)
    with s_col2:
        st.markdown("")
        if st.button("Generate summary", type="primary", width="stretch"):
            st.session_state.summary_points = generate_summary(active_passages, max_sentences=summary_len)

    points = st.session_state.get("summary_points")
    if not active_passages:
        st.info("Upload a document in the sidebar or load the demo knowledge base to summarize.")
    elif points is None:
        st.info("Click **Generate summary** to extract key takeaways from the active scope.")
    elif not points:
        st.warning("Not enough readable sentences found. Scanned PDFs require OCR before summarizing.")
    else:
        for i, sp in enumerate(points, start=1):
            st.markdown(
                f"""
                <div class="sl-summary-item">
                    <div class="sl-summary-index">{i}</div>
                    <div class="sl-summary-body">
                        {html.escape(sp.text)}
                        <div class="sl-summary-meta">
                            📄 {html.escape(sp.source)} · Page {sp.page} · Relative centrality {sp.importance:.2f}
                        </div>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        st.download_button(
            "Download summary (.md)",
            data=format_summary_markdown(points, scope_label=scope_label).encode("utf-8"),
            file_name="scholarlens_summary.md",
            mime="text/markdown",
        )


# ---------- TAB 3: Quiz generator ----------
with tab_quiz:
    st.subheader("Test your understanding")
    st.caption(
        "Practice with Fill-in-the-blank or Multiple Choice questions built from "
        "distinctive domain terms in your documents."
    )

    q_col1, q_col2, q_col3, q_col4 = st.columns([1.8, 1.7, 1.1, 1.4])
    with q_col1:
        num_q = st.slider("Questions", min_value=3, max_value=10, value=5)
    with q_col2:
        quiz_mode = st.radio(
            "Quiz mode",
            options=["Fill in the blank", "Multiple choice"],
            horizontal=True,
        )
    with q_col3:
        st.markdown("")
        show_hints = st.checkbox("Letter hints", value=True, disabled=(quiz_mode == "Multiple choice"))
    with q_col4:
        st.markdown("")
        if st.button("Generate quiz", type="primary", width="stretch"):
            st.session_state.quiz_version += 1
            seed = st.session_state.quiz_version * 37
            st.session_state.quiz_seed = seed
            st.session_state.quiz_items = generate_quiz(
                active_passages,
                num_questions=num_q,
                seed=seed if st.session_state.quiz_version > 1 else None,
            )
            st.session_state.quiz_feedback = None

    quiz_items = st.session_state.get("quiz_items")
    if not active_passages:
        st.info("Upload a document in the sidebar or load the demo knowledge base to generate a quiz.")
    elif quiz_items is None:
        st.info("Click **Generate quiz** to create practice questions from your active documents.")
    elif not quiz_items:
        st.warning("Not enough suitable sentences to build a quiz from the selected document(s).")
    else:
        st.download_button(
            "Download quiz & answer key (.md)",
            data=format_quiz_markdown(
                quiz_items, include_options=(quiz_mode == "Multiple choice")
            ).encode("utf-8"),
            file_name="scholarlens_quiz.md",
            mime="text/markdown",
        )

        with st.form(f"quiz_form_{st.session_state.quiz_version}"):
            user_answers: List[str] = []
            for idx, item in enumerate(quiz_items, start=1):
                st.markdown(f"**Q{idx}.** {item.question}")
                meta = f"Source: {item.source} · p.{item.page}"
                if quiz_mode == "Fill in the blank" and show_hints:
                    meta += f" · Hint: {item.hint}"
                st.caption(meta)

                if quiz_mode == "Multiple choice" and item.options:
                    choice = st.radio(
                        f"Choice for Q{idx}",
                        options=list(item.options),
                        index=None,
                        key=f"quiz_mcq_{st.session_state.quiz_version}_{idx}",
                        horizontal=True,
                        label_visibility="collapsed",
                    )
                    user_answers.append(choice or "")
                else:
                    user_answers.append(
                        st.text_input(
                            f"Answer for Q{idx}",
                            key=f"quiz_ans_{st.session_state.quiz_version}_{idx}",
                            placeholder="Type the missing word...",
                            label_visibility="collapsed",
                        )
                    )
            check_clicked = st.form_submit_button("Check answers", type="primary")

        if check_clicked:
            st.session_state.quiz_feedback = [
                (grade_quiz_answer(ans, item.answer), ans.strip(), item)
                for ans, item in zip(user_answers, quiz_items)
            ]

        feedback = st.session_state.quiz_feedback
        if feedback:
            correct_count = sum(1 for ok, _, _ in feedback if ok)
            ratio = correct_count / len(feedback)
            st.progress(ratio)
            if correct_count == len(feedback):
                st.success(f"Perfect score: {correct_count}/{len(feedback)} 🎉")
            elif ratio >= 0.6:
                st.info(f"Good job: {correct_count}/{len(feedback)} correct.")
            else:
                st.warning(
                    f"Score: {correct_count}/{len(feedback)} — review the source context below and click **Generate quiz** for a fresh set."
                )

            for idx, (ok, given, item) in enumerate(feedback, start=1):
                cls = "sl-quiz-card sl-quiz-ok" if ok else "sl-quiz-card sl-quiz-miss"
                icon = "✅" if ok else "❌"
                given_text = html.escape(given) if given else "<em>(blank)</em>"
                context_html = (
                    f'<div class="sl-quiz-context">💡 {highlight_text(item.original_sentence, [item.answer])}</div>'
                    if not ok
                    else ""
                )
                st.markdown(
                    f"""
                    <div class="{cls}">
                        <b>{icon} Q{idx}:</b> Expected <b>{html.escape(item.answer)}</b>
                        · Your answer: {given_text}
                        {context_html}
                        <div class="sl-summary-meta">📄 {html.escape(item.source)} · Page {item.page}</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )


# ---------- TAB 4: Document library ----------
with tab_library:
    st.subheader("Document library")
    st.caption("Explore corpus statistics, top concepts, and every indexed passage before searching or exporting.")

    if not active_passages:
        st.info("No passages loaded. Upload a PDF, TXT, or Markdown file in the sidebar or load the demo knowledge base.")
    else:
        stats = compute_corpus_stats(active_passages)
        sc1, sc2, sc3, sc4 = st.columns(4)
        sc1.metric("Documents", stats["documents"])
        sc2.metric("Total words", f"{stats['words']:,}")
        sc3.metric("Passages", stats["passages"])
        sc4.metric("Avg words/passage", stats["avg_words"])

        top_kw = extract_top_keywords(active_passages, top_n=10)
        if top_kw:
            with st.expander("📊 Top concepts across loaded documents (TF-IDF weight)", expanded=True):
                kw_df = pd.DataFrame(top_kw, columns=["Term", "TF-IDF weight"]).set_index("Term")
                st.bar_chart(kw_df, color="#5b6ef5")

        filter_term = st.text_input(
            "Filter passages",
            placeholder="Filter by keyword, topic, or filename...",
        ).strip().lower()

        rows = [
            {
                "Document": p.source,
                "Page": p.page,
                "Words": len(p.text.split()),
                "Passage": p.text,
            }
            for p in active_passages
            if not filter_term
            or filter_term in p.text.lower()
            or filter_term in p.source.lower()
        ]

        df = pd.DataFrame(rows)
        st.caption(f"Showing **{len(df)}** of **{len(active_passages)}** indexed passage(s).")
        st.dataframe(df, width="stretch", hide_index=True)

        st.download_button(
            "Download indexed passages (.csv)",
            data=df.to_csv(index=False).encode("utf-8"),
            file_name="scholarlens_index.csv",
            mime="text/csv",
        )

st.markdown(
    '<div class="sl-footer">ScholarLens AI · Reproducible local NLP prototype '
    '(Hybrid TF-IDF + cosine similarity). Always verify critical information against original documents.</div>',
    unsafe_allow_html=True,
)
