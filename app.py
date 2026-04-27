import os
import io
import streamlit as st
import pdfplumber
import numpy as np
from dotenv import load_dotenv
from google import genai
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from langchain_text_splitters import RecursiveCharacterTextSplitter

load_dotenv()

# ── Constants ────────────────────────────────────────────────────────────────
GEMINI_MODEL        = "gemini-2.0-flash"
RELEVANCE_THRESHOLD = 0.10          # TF-IDF cosine scores are lower than neural embeddings
MAX_ATTEMPTS        = 3

VAGUE_PHRASES = [
    "i don't know", "i'm not sure", "cannot determine", "no information",
    "not enough information", "i cannot", "not mentioned", "not provided",
    "not available", "insufficient", "no context", "unable to",
    "cannot answer", "don't have enough", "no relevant",
]

QUERY_REFINEMENTS = [
    lambda q: f"What does the document say about: {q}",
    lambda q: f"Provide a detailed explanation from the document about: {q}",
]

# ── Cached singleton ─────────────────────────────────────────────────────────
@st.cache_resource
def get_gemini_client() -> genai.Client:
    api_key = os.getenv("GEMINI_API_KEY", "")
    if not api_key:
        st.error("⚠️  GEMINI_API_KEY not found. Add it to your .env file and restart.")
        st.stop()
    return genai.Client(api_key=api_key)


# ── PDF helpers ──────────────────────────────────────────────────────────────
def extract_text(pdf_bytes: bytes) -> str:
    text = ""
    with pdfplumber.open(io.BytesIO(pdf_bytes)) as pdf:
        for page in pdf.pages:
            t = page.extract_text()
            if t:
                text += t + "\n"
    return text.strip()


def chunk_text(text: str) -> list[str]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=50,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    return splitter.split_text(text)


# ── TF-IDF retrieval store ───────────────────────────────────────────────────
def build_vector_store(chunks: list[str]) -> dict:
    vectorizer = TfidfVectorizer(stop_words="english")
    matrix = vectorizer.fit_transform(chunks)
    return {"vectorizer": vectorizer, "matrix": matrix, "chunks": chunks}


def retrieve(store: dict, query: str, n: int) -> tuple[list[str], list[float]]:
    chunks = store["chunks"]
    n = min(n, len(chunks))
    if n == 0:
        return [], []

    q_vec = store["vectorizer"].transform([query])
    sims = cosine_similarity(q_vec, store["matrix"])[0]

    top_indices = np.argsort(sims)[::-1][:n]
    docs = [chunks[i] for i in top_indices]
    scores = [float(sims[i]) for i in top_indices]
    return docs, scores


# ── Quality checks ───────────────────────────────────────────────────────────
def relevance_ok(sims: list[float]) -> tuple[bool, float]:
    avg = float(np.mean(sims)) if sims else 0.0
    return avg >= RELEVANCE_THRESHOLD, avg


def confidence_ok(answer: str) -> bool:
    lower = answer.lower()
    return not any(p in lower for p in VAGUE_PHRASES)


# ── LLM ──────────────────────────────────────────────────────────────────────
def ask_gemini(client: genai.Client, question: str, chunks: list[str]) -> str:
    context = "\n\n---\n\n".join(chunks)
    prompt = (
        "You are a precise document Q&A assistant.\n"
        "Answer the question using ONLY the context provided below.\n"
        "If the context does not contain the answer, say clearly: "
        "\"I don't have enough information in the document to answer this.\"\n\n"
        f"Context:\n{context}\n\n"
        f"Question: {question}\n\nAnswer:"
    )
    return client.models.generate_content(
        model=GEMINI_MODEL, contents=prompt
    ).text.strip()


# ── Self-healing pipeline ────────────────────────────────────────────────────
def run_pipeline(
    store: dict,
    gem: genai.Client,
    question: str,
    log: callable,
) -> tuple[str, list[str]]:
    answer, sources = "", []

    for attempt in range(MAX_ATTEMPTS):
        n       = attempt + 1
        is_last = attempt == MAX_ATTEMPTS - 1

        # ── Choose query strategy ────────────────────────────────────────────
        if attempt == 0:
            query, n_results = question, 5
            log("info", f"Attempt {n} — Searching with original query  (top {n_results} chunks)")
        else:
            idx      = min(attempt - 1, len(QUERY_REFINEMENTS) - 1)
            query    = QUERY_REFINEMENTS[idx](question)
            n_results = 5 + attempt * 2          # 7, 9 for attempts 2 and 3
            short    = query[:72] + "…" if len(query) > 72 else query
            log("retry", f"Attempt {n} — Refined query: \"{short}\"  (top {n_results} chunks)")

        # ── Retrieve ─────────────────────────────────────────────────────────
        chunks, sims = retrieve(store, query, n_results)

        if not chunks:
            log("error", f"Attempt {n} — No chunks retrieved from index")
            if is_last:
                break
            continue

        # ── Relevance check ──────────────────────────────────────────────────
        ok_rel, avg_sim = relevance_ok(sims)
        log(
            "success" if ok_rel else "warning",
            f"Attempt {n} — Relevance score: {avg_sim:.3f}  "
            + ("✓ above threshold" if ok_rel else f"✗ below threshold ({RELEVANCE_THRESHOLD})"),
        )

        if not ok_rel and not is_last:
            log("warning", f"Attempt {n} — Context relevance too low — applying healing…")
            continue

        # ── Generate answer ──────────────────────────────────────────────────
        log("info", f"Attempt {n} — Generating answer with Gemini ({GEMINI_MODEL})…")
        answer  = ask_gemini(gem, question, chunks)
        sources = chunks

        # ── Confidence check ─────────────────────────────────────────────────
        ok_conf = confidence_ok(answer)
        log(
            "success" if ok_conf else "warning",
            f"Attempt {n} — Confidence check: {'✓ Passed' if ok_conf else '✗ Answer seems uncertain'}",
        )

        if ok_conf or is_last:
            label = "all checks passed" if ok_conf else "max attempts reached"
            log("success", f"Pipeline complete — {label}  ({n} attempt(s))")
            return answer, sources

        log("warning", f"Attempt {n} — Vague answer detected — applying healing…")

    return answer or "Unable to generate a satisfactory answer.", sources


# ── Log rendering ────────────────────────────────────────────────────────────
_LOG_STYLE: dict[str, tuple[str, str, str]] = {
    "info":    ("#0d3b66", "#d6eaf8", "🔍"),
    "warning": ("#7a4f00", "#fef9e7", "⚠️"),
    "success": ("#155724", "#d4edda", "✅"),
    "error":   ("#721c24", "#f8d7da", "❌"),
    "retry":   ("#4a235a", "#f4ecf7", "🔄"),
}


def render_log(entries: list[tuple[str, str]]) -> str:
    rows = []
    for level, msg in entries:
        tc, bg, icon = _LOG_STYLE.get(level, ("#333", "#f0f0f0", "•"))
        rows.append(
            f'<div style="background:{bg};color:{tc};padding:6px 11px;border-radius:5px;'
            f'margin:3px 0;font-size:12.5px;font-family:monospace;line-height:1.45">'
            f"{icon} {msg}</div>"
        )
    return "\n".join(rows)


# ── Streamlit app ─────────────────────────────────────────────────────────────
def main():
    st.set_page_config(
        page_title="Self-Healing RAG",
        page_icon="🧠",
        layout="wide",
    )
    st.markdown(
        "<style>div.block-container{padding-top:1.5rem}</style>",
        unsafe_allow_html=True,
    )
    st.title("🧠 Self-Healing RAG")
    st.caption("Upload a PDF · Ask questions · The system auto-heals when answers are poor")

    for k, v in dict(collection=None, pdf_name=None, messages=[], last_log=[]).items():
        st.session_state.setdefault(k, v)

    gem = get_gemini_client()

    left, right = st.columns([2, 3], gap="large")

    # ── LEFT: upload + healing log ────────────────────────────────────────────
    with left:
        st.subheader("📄 Upload Document")
        uploaded = st.file_uploader("PDF", type="pdf", label_visibility="collapsed")

        if uploaded is not None:
            if uploaded.name != st.session_state.pdf_name:
                with st.spinner("Parsing PDF…"):
                    raw = extract_text(uploaded.getvalue())
                if not raw:
                    st.error("Could not extract text from this PDF (may be a scanned image).")
                else:
                    with st.spinner("Indexing chunks…"):
                        chunks = chunk_text(raw)
                        st.session_state.collection = build_vector_store(chunks)
                    st.session_state.pdf_name = uploaded.name
                    st.session_state.messages = []
                    st.session_state.last_log = []
                    st.success(f"✅ **{uploaded.name}** — {len(chunks)} chunks indexed")
            else:
                st.info(f"📖 Active: **{st.session_state.pdf_name}**")

        st.divider()
        st.subheader("🔬 Healing Log")

        log_placeholder = st.empty()

        if st.session_state.last_log:
            log_placeholder.markdown(
                render_log(st.session_state.last_log), unsafe_allow_html=True
            )
        else:
            log_placeholder.markdown(
                '<p style="color:#999;font-size:13px;font-family:monospace">'
                "The healing log will appear here after you ask a question.</p>",
                unsafe_allow_html=True,
            )

    # ── RIGHT: chat ───────────────────────────────────────────────────────────
    with right:
        st.subheader("💬 Ask About the Document")

        for msg in st.session_state.messages:
            with st.chat_message(msg["role"]):
                st.markdown(msg["content"])
                if msg["role"] == "assistant" and msg.get("sources"):
                    with st.expander("📚 Source chunks used"):
                        for i, chunk in enumerate(msg["sources"], 1):
                            preview = chunk[:400] + ("…" if len(chunk) > 400 else "")
                            st.markdown(f"**Chunk {i}:** {preview}")

        disabled = st.session_state.collection is None

        with st.form("question_form", clear_on_submit=True):
            question_input = st.text_input(
                "Your question",
                placeholder="Ask a question about the document…" if not disabled else "Upload a PDF first…",
                disabled=disabled,
                label_visibility="collapsed",
            )
            submitted = st.form_submit_button(
                "Send", disabled=disabled, use_container_width=True
            )

        if submitted and question_input.strip():
            question = question_input.strip()

            with st.chat_message("user"):
                st.markdown(question)

            log_entries: list[tuple[str, str]] = []

            with st.chat_message("assistant"):
                with st.spinner("Running self-healing pipeline…"):
                    try:
                        answer, sources = run_pipeline(
                            st.session_state.collection,
                            gem,
                            question,
                            lambda lv, msg: log_entries.append((lv, msg)),
                        )
                    except Exception as exc:
                        answer  = f"⚠️ An error occurred: {exc}"
                        sources = []
                        log_entries.append(("error", f"Exception: {exc}"))

                st.markdown(answer)
                if sources:
                    with st.expander("📚 Source chunks used"):
                        for i, chunk in enumerate(sources, 1):
                            preview = chunk[:400] + ("…" if len(chunk) > 400 else "")
                            st.markdown(f"**Chunk {i}:** {preview}")

            log_placeholder.markdown(render_log(log_entries), unsafe_allow_html=True)

            st.session_state.messages.extend([
                {"role": "user",      "content": question},
                {"role": "assistant", "content": answer, "sources": sources},
            ])
            st.session_state.last_log = log_entries


if __name__ == "__main__":
    main()
