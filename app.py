import os
import io
import time
import streamlit as st
import pdfplumber
import numpy as np
from dotenv import load_dotenv
from google import genai
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from langchain_text_splitters import RecursiveCharacterTextSplitter

load_dotenv()

GEMINI_MODEL        = "gemini-2.5-flash"
RELEVANCE_THRESHOLD = 0.10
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

SUGGESTED_QUESTIONS = [
    "What is this document about?",
    "Summarize the key points",
    "What are the main conclusions?",
]

# ── CSS ───────────────────────────────────────────────────────────────────────
DARK_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

html, body, [data-testid="stAppViewContainer"], [data-testid="stApp"] {
    background-color: #0A0A0F !important;
    color: #E8E8F0 !important;
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif !important;
}

[data-testid="stHeader"] {
    background-color: #0A0A0F !important;
    border-bottom: 1px solid #1E1E2E !important;
}

[data-testid="stMain"] > div,
[data-testid="stMain"] {
    background-color: #0A0A0F !important;
}

.main .block-container {
    padding: 0 2rem 2rem 2rem !important;
    max-width: 100% !important;
    background-color: #0A0A0F !important;
}

[data-testid="column"] {
    background-color: #111118 !important;
    border: 1px solid #1E1E2E !important;
    border-radius: 14px !important;
    padding: 1.4rem 1.2rem !important;
}

h1, h2, h3, h4, h5, h6 { color: #E8E8F0 !important; }
p, span, label, div     { color: #E8E8F0; }

[data-testid="stFileUploader"] > div {
    background: #0D0D15 !important;
    border: 2px dashed #2A2A3E !important;
    border-radius: 10px !important;
    transition: border-color 0.2s !important;
}

[data-testid="stFileUploader"] > div:hover {
    border-color: #6C63FF !important;
}

[data-testid="stFileUploaderDropzoneInstructions"] span,
[data-testid="stFileUploaderDropzoneInstructions"] small {
    color: #6B6B8A !important;
}

[data-testid="baseButton-primary"] {
    background: linear-gradient(135deg, #6C63FF, #5A52E0) !important;
    color: #fff !important;
    border: none !important;
    border-radius: 8px !important;
    font-weight: 600 !important;
    font-size: 0.88rem !important;
    transition: all 0.2s !important;
}

[data-testid="baseButton-primary"]:hover {
    background: linear-gradient(135deg, #7B74FF, #6C63FF) !important;
    box-shadow: 0 4px 18px rgba(108, 99, 255, 0.45) !important;
    transform: translateY(-1px) !important;
}

[data-testid="baseButton-secondary"] {
    background: transparent !important;
    border: 1px solid #1E1E2E !important;
    color: #6B6B8A !important;
    border-radius: 20px !important;
    font-size: 0.8rem !important;
    font-weight: 400 !important;
    transition: all 0.15s !important;
}

[data-testid="baseButton-secondary"]:hover {
    border-color: #6C63FF !important;
    color: #6C63FF !important;
    background: rgba(108, 99, 255, 0.08) !important;
    transform: none !important;
    box-shadow: none !important;
}

[data-testid="stFormSubmitButton"] > button {
    background: linear-gradient(135deg, #6C63FF, #5A52E0) !important;
    color: #fff !important;
    border: none !important;
    border-radius: 8px !important;
    font-weight: 600 !important;
    font-size: 0.9rem !important;
}

[data-testid="stFormSubmitButton"] > button:hover {
    box-shadow: 0 4px 18px rgba(108, 99, 255, 0.45) !important;
}

.stTextInput > div > div > input {
    background: #0D0D15 !important;
    border: 1px solid #1E1E2E !important;
    border-radius: 8px !important;
    color: #E8E8F0 !important;
    padding: 0.55rem 1rem !important;
    font-size: 0.9rem !important;
}

.stTextInput > div > div > input:focus {
    border-color: #6C63FF !important;
    box-shadow: 0 0 0 2px rgba(108, 99, 255, 0.18) !important;
}

.stTextInput > div > div > input::placeholder { color: #4A4A62 !important; }

[data-testid="stAlert"] {
    background: #111118 !important;
    border: 1px solid #1E1E2E !important;
    border-radius: 8px !important;
    color: #E8E8F0 !important;
}

hr { border-color: #1E1E2E !important; }

.stSpinner > div > div { border-top-color: #6C63FF !important; }

::-webkit-scrollbar { width: 5px; height: 5px; }
::-webkit-scrollbar-track { background: #0A0A0F; }
::-webkit-scrollbar-thumb { background: #2A2A3E; border-radius: 3px; }
::-webkit-scrollbar-thumb:hover { background: #6C63FF; }

@keyframes fadeSlideIn {
    from { opacity: 0; transform: translateX(-12px); }
    to   { opacity: 1; transform: translateX(0); }
}

.tl-step {
    animation: fadeSlideIn 0.28s ease forwards;
    opacity: 0;
}

@keyframes msgIn {
    from { opacity: 0; transform: translateY(8px); }
    to   { opacity: 1; transform: translateY(0); }
}

.msg-bubble { animation: msgIn 0.2s ease forwards; }
</style>
"""


# ── Backend ───────────────────────────────────────────────────────────────────

@st.cache_resource
def get_gemini_client() -> genai.Client:
    api_key = os.getenv("GEMINI_API_KEY", "")
    if not api_key:
        st.error("GEMINI_API_KEY not found. Add it to your .env file and restart.")
        st.stop()
    return genai.Client(api_key=api_key)


def extract_text_and_pages(pdf_bytes: bytes) -> tuple[str, int]:
    text, pages = "", 0
    with pdfplumber.open(io.BytesIO(pdf_bytes)) as pdf:
        pages = len(pdf.pages)
        for page in pdf.pages:
            t = page.extract_text()
            if t:
                text += t + "\n"
    return text.strip(), pages


def chunk_text(text: str) -> list[str]:
    return RecursiveCharacterTextSplitter(
        chunk_size=500, chunk_overlap=50,
        separators=["\n\n", "\n", ". ", " ", ""],
    ).split_text(text)


def build_vector_store(chunks: list[str]) -> dict:
    vec = TfidfVectorizer(stop_words="english")
    mat = vec.fit_transform(chunks)
    return {"vectorizer": vec, "matrix": mat, "chunks": chunks}


def retrieve(store: dict, query: str, n: int) -> tuple[list[str], list[float]]:
    chunks = store["chunks"]
    n = min(n, len(chunks))
    if n == 0:
        return [], []
    q_vec = store["vectorizer"].transform([query])
    sims  = cosine_similarity(q_vec, store["matrix"])[0]
    idx   = np.argsort(sims)[::-1][:n]
    return [chunks[i] for i in idx], [float(sims[i]) for i in idx]


def relevance_ok(sims: list[float]) -> tuple[bool, float]:
    avg = float(np.mean(sims)) if sims else 0.0
    return avg >= RELEVANCE_THRESHOLD, avg


def confidence_ok(answer: str) -> bool:
    lower = answer.lower()
    return not any(p in lower for p in VAGUE_PHRASES)


def ask_gemini(client: genai.Client, question: str, chunks: list[str]) -> str:
    context = "\n\n---\n\n".join(chunks)
    prompt = (
        "You are a precise document Q&A assistant.\n"
        "Answer the question using ONLY the context provided below.\n"
        "If the context does not contain the answer, say clearly: "
        "\"I don't have enough information in the document to answer this.\"\n\n"
        f"Context:\n{context}\n\nQuestion: {question}\n\nAnswer:"
    )
    return client.models.generate_content(model=GEMINI_MODEL, contents=prompt).text.strip()


def run_pipeline(
    store: dict,
    gem: genai.Client,
    question: str,
    log,
) -> tuple[str, list[str], float, int]:
    answer, sources, final_score, final_attempt = "", [], 0.0, 1

    for attempt in range(MAX_ATTEMPTS):
        n, is_last = attempt + 1, attempt == MAX_ATTEMPTS - 1

        if attempt == 0:
            query, n_results = question, 5
            log("info", f"Attempt {n} — searching with original query (top {n_results} chunks)", n_results, None)
        else:
            idx       = min(attempt - 1, len(QUERY_REFINEMENTS) - 1)
            query     = QUERY_REFINEMENTS[idx](question)
            n_results = 5 + attempt * 2
            short     = query[:65] + "…" if len(query) > 65 else query
            log("retry", f"Attempt {n} — healing: refined query → \"{short}\"", n_results, None)

        chunks, sims = retrieve(store, query, n_results)

        if not chunks:
            log("error", f"Attempt {n} — no chunks retrieved", 0, 0.0)
            if is_last:
                break
            continue

        ok_rel, avg_sim = relevance_ok(sims)
        final_score = avg_sim

        if ok_rel:
            log("success", f"Attempt {n} — relevance check passed ✓", n_results, avg_sim)
        else:
            log("warning", f"Attempt {n} — low confidence detected (score below threshold)", n_results, avg_sim)

        if not ok_rel and not is_last:
            log("retry", f"Attempt {n} — applying healing, refining query…", n_results, avg_sim)
            continue

        log("info", f"Attempt {n} — generating answer with Gemini {GEMINI_MODEL}…", n_results, avg_sim)
        answer  = ask_gemini(gem, question, chunks)
        sources = chunks
        final_attempt = n

        ok_conf = confidence_ok(answer)

        if ok_conf:
            log("success", f"Attempt {n} — answer generated, confidence check passed ✓", n_results, avg_sim)
        else:
            log("warning", f"Attempt {n} — answer seems uncertain or vague", n_results, avg_sim)

        if ok_conf or is_last:
            if is_last and not ok_conf:
                log("error", "Max attempts reached — returning best available answer", n_results, avg_sim)
            return answer, sources, final_score, final_attempt

        log("retry", f"Attempt {n} — vague answer detected, applying healing…", n_results, avg_sim)

    return answer or "Unable to generate a satisfactory answer.", sources, final_score, final_attempt


def make_log(entries: list) -> callable:
    def _log(level: str, message: str, n_results: int = 0, score=None):
        entries.append((level, message, n_results, score))
    return _log


# ── HTML renderers ────────────────────────────────────────────────────────────

def _esc(s: str) -> str:
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def render_header() -> str:
    return """
<div style="text-align:center;padding:0 0 1.4rem 0;
            border-bottom:1px solid #1E1E2E;margin-bottom:1.5rem;">
  <p style="color:#6B6B8A;margin:0 0 0.9rem 0;font-size:0.97rem;">
    Intelligent Document Q&amp;A with Auto-Correction
  </p>
  <span style="display:inline-flex;align-items:center;gap:7px;
               background:rgba(108,99,255,0.08);
               border:1px solid rgba(108,99,255,0.28);
               border-radius:20px;padding:4px 14px;">
    <span style="width:6px;height:6px;background:#00D4AA;
                 border-radius:50%;display:inline-block;flex-shrink:0;"></span>
    <span style="color:#8B84FF;font-size:0.76rem;font-weight:500;">
      Powered by Gemini AI
    </span>
  </span>
</div>
"""


def render_confidence_bar(score: float) -> str:
    if score > 0.3:
        color, label = "#00D4AA", "HIGH CONFIDENCE"
        bg, bd = "rgba(0,212,170,0.12)", "rgba(0,212,170,0.35)"
    elif score >= 0.1:
        color, label = "#FFD93D", "MEDIUM CONFIDENCE"
        bg, bd = "rgba(255,217,61,0.12)", "rgba(255,217,61,0.35)"
    else:
        color, label = "#FF6B6B", "LOW CONFIDENCE"
        bg, bd = "rgba(255,107,107,0.12)", "rgba(255,107,107,0.35)"

    pct = min(int(score * 300), 100)
    disclaimer = (
        '<p style="color:#FF6B6B;font-size:0.73rem;margin:5px 0 0 0;">'
        '⚠ Low confidence — answer may not be fully grounded in the document</p>'
        if score < 0.1 else ""
    )
    return f"""
<div style="margin-top:12px;padding-top:10px;border-top:1px solid #1E1E2E;">
  <div style="display:flex;align-items:center;gap:8px;margin-bottom:7px;">
    <span style="background:{bg};border:1px solid {bd};color:{color};
                 font-size:0.68rem;font-weight:700;letter-spacing:0.06em;
                 padding:2px 9px;border-radius:10px;">{label}</span>
    <span style="color:#4A4A62;font-size:0.73rem;">score {score:.3f}</span>
  </div>
  <div style="background:#1A1A28;border-radius:4px;height:4px;width:100%;">
    <div style="background:{color};width:{pct}%;height:100%;border-radius:4px;"></div>
  </div>
  {disclaimer}
</div>
"""


def render_healing_badge(attempts: int) -> str:
    if attempts == 1:
        return (
            '<span style="background:rgba(0,212,170,0.1);border:1px solid rgba(0,212,170,0.28);'
            'color:#00D4AA;font-size:0.68rem;padding:2px 9px;border-radius:10px;">✓ Direct Answer</span>'
        )
    return (
        f'<span style="background:rgba(255,140,66,0.1);border:1px solid rgba(255,140,66,0.28);'
        f'color:#FF8C42;font-size:0.68rem;padding:2px 9px;border-radius:10px;">⚡ Healed after {attempts} attempts</span>'
    )


def render_sources(sources: list[str]) -> str:
    if not sources:
        return ""
    items = ""
    for i, chunk in enumerate(sources[:2], 1):
        preview = _esc(chunk[:220] + ("…" if len(chunk) > 220 else ""))
        items += f"""
<div style="background:#0A0A0F;border:1px solid #1E1E2E;border-radius:7px;
            padding:9px 11px;margin-bottom:6px;">
  <span style="color:#6C63FF;font-size:0.67rem;font-weight:600;
               letter-spacing:0.05em;">CHUNK {i}</span>
  <p style="color:#6B6B8A;font-size:0.77rem;margin:4px 0 0 0;line-height:1.55;">{preview}</p>
</div>
"""
    return f"""
<div style="margin-top:10px;">
  <p style="color:#4A4A62;font-size:0.68rem;font-weight:600;
            letter-spacing:0.07em;margin:0 0 6px 0;">SOURCES USED</p>
  {items}
</div>
"""


def render_user_bubble(content: str) -> str:
    safe = _esc(content)
    return f"""
<div class="msg-bubble" style="display:flex;justify-content:flex-end;margin:10px 0;">
  <div style="max-width:76%;background:linear-gradient(135deg,#6C63FF,#5148D4);
              border-radius:16px 16px 4px 16px;padding:11px 15px;">
    <p style="color:#fff;margin:0;font-size:0.88rem;line-height:1.55;">{safe}</p>
  </div>
</div>
"""


def render_ai_bubble(content: str, confidence: float, sources: list[str], attempts: int) -> str:
    safe  = _esc(content).replace("\n", "<br>")
    conf  = render_confidence_bar(confidence)
    srcs  = render_sources(sources)
    badge = render_healing_badge(attempts)
    return f"""
<div class="msg-bubble" style="display:flex;justify-content:flex-start;margin:10px 0;">
  <div style="max-width:88%;background:#111118;border:1px solid #1E1E2E;
              border-radius:16px 16px 16px 4px;padding:13px 15px;">
    <div style="display:flex;align-items:center;gap:8px;margin-bottom:9px;">
      <div style="width:22px;height:22px;
                  background:linear-gradient(135deg,#6C63FF,#00D4AA);
                  border-radius:6px;display:flex;align-items:center;
                  justify-content:center;font-size:11px;color:#fff;flex-shrink:0;">✦</div>
      <span style="color:#4A4A62;font-size:0.73rem;font-weight:500;">Rishi's RAG</span>
      <div style="margin-left:auto;">{badge}</div>
    </div>
    <p style="color:#E8E8F0;margin:0;font-size:0.88rem;line-height:1.6;">{safe}</p>
    {conf}
    {srcs}
  </div>
</div>
"""


def render_timeline(entries: list) -> str:
    if not entries:
        return ""
    cfg = {
        "info":    ("#4A9EFF", "rgba(74,158,255,0.12)",  "rgba(74,158,255,0.28)",  "○"),
        "warning": ("#FFD93D", "rgba(255,217,61,0.12)",   "rgba(255,217,61,0.28)",  "◐"),
        "success": ("#00D4AA", "rgba(0,212,170,0.12)",    "rgba(0,212,170,0.28)",   "●"),
        "error":   ("#FF6B6B", "rgba(255,107,107,0.12)",  "rgba(255,107,107,0.28)", "✕"),
        "retry":   ("#FF8C42", "rgba(255,140,66,0.12)",   "rgba(255,140,66,0.28)",  "↻"),
    }
    html = '<div style="padding:4px 0;">'
    for i, entry in enumerate(entries):
        level, msg = entry[0], entry[1]
        score = entry[3] if len(entry) > 3 else None
        color, bg, bd, icon = cfg.get(level, ("#E8E8F0", "rgba(232,232,240,0.08)", "rgba(232,232,240,0.18)", "•"))
        delay   = i * 0.07
        s_badge = (
            f'<span style="margin-left:7px;background:{bg};border:1px solid {bd};'
            f'color:{color};font-size:0.63rem;padding:1px 7px;border-radius:8px;">{score:.3f}</span>'
            if score is not None and score > 0 else ""
        )
        connector = (
            "" if i == len(entries) - 1
            else '<div style="width:2px;background:#1E1E2E;height:14px;margin:2px 0 2px 13px;"></div>'
        )
        html += f"""
<div class="tl-step" style="animation-delay:{delay}s;">
  <div style="display:flex;align-items:center;gap:9px;">
    <div style="width:26px;height:26px;background:{bg};border:1px solid {bd};
                border-radius:50%;display:flex;align-items:center;justify-content:center;
                font-size:11px;color:{color};flex-shrink:0;">{icon}</div>
    <span style="color:#D0D0E0;font-size:0.78rem;line-height:1.4;">{_esc(msg)}{s_badge}</span>
  </div>
  {connector}
</div>
"""
    html += "</div>"
    return html


def render_doc_card(ds: dict) -> str:
    name = ds["name"]
    short = name[:30] + "…" if len(name) > 30 else name
    return f"""
<div style="background:#0D0D15;border:1px solid #1E1E2E;border-radius:10px;
            padding:12px 14px;margin:10px 0 8px 0;">
  <div style="display:flex;align-items:center;gap:8px;margin-bottom:9px;">
    <span style="font-size:1.1rem;">📄</span>
    <span style="color:#E8E8F0;font-size:0.83rem;font-weight:500;">{_esc(short)}</span>
  </div>
  <div style="display:flex;gap:6px;flex-wrap:wrap;">
    <span style="background:rgba(108,99,255,0.1);border:1px solid rgba(108,99,255,0.22);
                 color:#8B84FF;font-size:0.68rem;padding:2px 8px;border-radius:8px;">
      {ds["pages"]} pages
    </span>
    <span style="background:rgba(0,212,170,0.1);border:1px solid rgba(0,212,170,0.22);
                 color:#00D4AA;font-size:0.68rem;padding:2px 8px;border-radius:8px;">
      ✓ Indexed
    </span>
  </div>
</div>
<div style="display:grid;grid-template-columns:1fr 1fr;gap:7px;margin-bottom:8px;">
  <div style="background:#0D0D15;border:1px solid #1E1E2E;border-radius:8px;padding:10px 12px;">
    <p style="color:#4A4A62;font-size:0.62rem;font-weight:600;
              letter-spacing:0.07em;margin:0 0 3px 0;">TOTAL CHUNKS</p>
    <p style="color:#6C63FF;font-size:1.15rem;font-weight:700;margin:0;">{ds["chunks"]}</p>
  </div>
  <div style="background:#0D0D15;border:1px solid #1E1E2E;border-radius:8px;padding:10px 12px;">
    <p style="color:#4A4A62;font-size:0.62rem;font-weight:600;
              letter-spacing:0.07em;margin:0 0 3px 0;">AVG CHUNK SIZE</p>
    <p style="color:#00D4AA;font-size:1.15rem;font-weight:700;margin:0;">
      {ds["avg_chunk_size"]}<span style="font-size:0.68rem;color:#4A4A62;"> chars</span>
    </p>
  </div>
  <div style="background:#0D0D15;border:1px solid #1E1E2E;border-radius:8px;
              padding:10px 12px;grid-column:span 2;">
    <p style="color:#4A4A62;font-size:0.62rem;font-weight:600;
              letter-spacing:0.07em;margin:0 0 3px 0;">PROCESSING TIME</p>
    <p style="color:#E8E8F0;font-size:1rem;font-weight:600;margin:0;">
      {ds["processing_time"]}s
    </p>
  </div>
</div>
"""


def render_how_it_works() -> str:
    steps = [
        ("#6C63FF", "rgba(108,99,255,0.18)", "rgba(108,99,255,0.35)",
         "1", "Upload PDF", "Chunked and indexed with TF-IDF"),
        ("#6C63FF", "rgba(108,99,255,0.18)", "rgba(108,99,255,0.35)",
         "2", "Ask questions", "Relevant chunks retrieved and sent to Gemini"),
        ("#6C63FF", "rgba(108,99,255,0.18)", "rgba(108,99,255,0.35)",
         "3", "System auto-heals", "Low confidence triggers automatic query refinement"),
    ]
    items = ""
    for color, bg, bd, num, title, desc in steps:
        items += f"""
<div style="display:flex;align-items:flex-start;gap:10px;">
  <div style="width:23px;height:23px;background:{bg};border:1px solid {bd};
              border-radius:50%;display:flex;align-items:center;justify-content:center;
              color:{color};font-size:0.68rem;font-weight:700;flex-shrink:0;">{num}</div>
  <div>
    <p style="color:#E8E8F0;font-size:0.82rem;font-weight:500;margin:0;">{title}</p>
    <p style="color:#6B6B8A;font-size:0.73rem;margin:2px 0 0 0;">{desc}</p>
  </div>
</div>
"""
    return f'<div style="display:flex;flex-direction:column;gap:12px;">{items}</div>'


def render_empty_no_doc() -> str:
    return """
<div style="text-align:center;padding:3.5rem 1rem;">
  <div style="font-size:2.8rem;margin-bottom:1rem;opacity:0.5;">📄</div>
  <h3 style="color:#E8E8F0;margin:0 0 0.5rem 0;font-size:1rem;">No document loaded</h3>
  <p style="color:#4A4A62;font-size:0.85rem;margin:0;line-height:1.6;">
    Upload a PDF in the left panel<br>to start asking questions
  </p>
</div>
"""


def render_empty_doc_ready() -> str:
    return """
<div style="text-align:center;padding:2.2rem 1rem 1.2rem 1rem;">
  <div style="font-size:2.2rem;margin-bottom:0.7rem;">💬</div>
  <h3 style="color:#E8E8F0;margin:0 0 0.4rem 0;font-size:0.95rem;">Document ready</h3>
  <p style="color:#4A4A62;font-size:0.82rem;margin:0;">
    Ask anything, or try a suggestion below
  </p>
</div>
"""


# ── Main app ──────────────────────────────────────────────────────────────────

def main():
    st.set_page_config(
        page_title="Rishi's Self-Healing RAG",
        page_icon="✦",
        layout="wide",
    )
    st.markdown("""
<style>
.stApp {
    background-color: #0A0A0F;
}
section[data-testid="stSidebar"] {
    background-color: #111118;
}
</style>
""", unsafe_allow_html=True)
    st.markdown(DARK_CSS, unsafe_allow_html=True)

    for k, v in dict(collection=None, doc_stats=None, messages=[], last_log=[]).items():
        st.session_state.setdefault(k, v)

    gem = get_gemini_client()

    st.markdown("""
<div style='text-align: center; padding: 20px 0 10px 0;'>
    <h1 style='color: #E8E8F0; font-size: 2.5rem; font-weight: 700;
    margin-bottom: 0;'>🧠 Rishi's Self-Healing RAG</h1>
</div>
""", unsafe_allow_html=True)
    st.markdown(render_header(), unsafe_allow_html=True)

    left, right = st.columns([3, 7], gap="medium")

    # ── LEFT PANEL ────────────────────────────────────────────────────────────
    with left:
        st.markdown(
            '<p style="color:#4A4A62;font-size:0.7rem;font-weight:600;'
            'letter-spacing:0.09em;margin:0 0 8px 0;">DOCUMENT</p>',
            unsafe_allow_html=True,
        )

        uploaded = st.file_uploader("Upload PDF", type="pdf", label_visibility="collapsed")

        if uploaded is not None:
            prev = st.session_state.doc_stats
            if prev is None or uploaded.name != prev.get("name"):
                with st.spinner("Processing document…"):
                    t0 = time.time()
                    raw, pages = extract_text_and_pages(uploaded.getvalue())
                if not raw:
                    st.error("Could not extract text — this may be a scanned PDF.")
                else:
                    with st.spinner("Building index…"):
                        chunks = chunk_text(raw)
                        st.session_state.collection = build_vector_store(chunks)
                    st.session_state.doc_stats = {
                        "name": uploaded.name,
                        "pages": pages,
                        "chunks": len(chunks),
                        "avg_chunk_size": int(np.mean([len(c) for c in chunks])),
                        "processing_time": round(time.time() - t0, 2),
                    }
                    st.session_state.messages = []
                    st.session_state.last_log = []

        if st.session_state.doc_stats:
            st.markdown(render_doc_card(st.session_state.doc_stats), unsafe_allow_html=True)

        st.markdown('<hr style="border-color:#1E1E2E;margin:14px 0;">', unsafe_allow_html=True)

        st.markdown(
            '<p style="color:#4A4A62;font-size:0.7rem;font-weight:600;'
            'letter-spacing:0.09em;margin:0 0 10px 0;">HOW IT WORKS</p>',
            unsafe_allow_html=True,
        )
        st.markdown(render_how_it_works(), unsafe_allow_html=True)

    # ── RIGHT PANEL ───────────────────────────────────────────────────────────
    with right:
        hdr_l, hdr_r = st.columns([6, 1])
        with hdr_l:
            st.markdown(
                '<p style="color:#4A4A62;font-size:0.7rem;font-weight:600;'
                'letter-spacing:0.09em;margin:0 0 8px 0;">CONVERSATION</p>',
                unsafe_allow_html=True,
            )
        with hdr_r:
            if st.session_state.messages:
                if st.button("Clear", key="clear_conv", type="secondary"):
                    st.session_state.messages = []
                    st.session_state.last_log = []
                    st.rerun()

        # Build chat HTML
        if not st.session_state.collection:
            chat_inner = render_empty_no_doc()
        elif not st.session_state.messages:
            chat_inner = render_empty_doc_ready()
        else:
            parts = []
            for msg in st.session_state.messages:
                if msg["role"] == "user":
                    parts.append(render_user_bubble(msg["content"]))
                else:
                    parts.append(render_ai_bubble(
                        msg["content"],
                        msg.get("confidence", 0.0),
                        msg.get("sources", [])[:2],
                        msg.get("attempts", 1),
                    ))
            chat_inner = "".join(parts)

        st.markdown(
            f'<div style="min-height:280px;max-height:500px;overflow-y:auto;'
            f'background:#0D0D15;border:1px solid #1E1E2E;border-radius:10px;'
            f'padding:14px 16px;margin-bottom:14px;">{chat_inner}</div>',
            unsafe_allow_html=True,
        )

        # Suggested questions (only when doc loaded and no messages yet)
        question_to_process = None

        if st.session_state.collection and not st.session_state.messages:
            cols = st.columns(3)
            for i, q in enumerate(SUGGESTED_QUESTIONS):
                with cols[i]:
                    if st.button(q, key=f"sug_{i}", type="secondary", use_container_width=True):
                        question_to_process = q

        # Input form
        disabled = st.session_state.collection is None
        with st.form("qform", clear_on_submit=True):
            c1, c2 = st.columns([8, 2])
            with c1:
                q_input = st.text_input(
                    "q",
                    placeholder="Ask a question about the document…" if not disabled else "Upload a PDF first…",
                    disabled=disabled,
                    label_visibility="collapsed",
                )
            with c2:
                submitted = st.form_submit_button(
                    "Send →", disabled=disabled, use_container_width=True
                )

        if submitted and q_input.strip():
            question_to_process = q_input.strip()

        # Run pipeline
        if question_to_process:
            log_entries: list = []
            with st.spinner("Running self-healing pipeline…"):
                try:
                    answer, sources, confidence, attempts = run_pipeline(
                        st.session_state.collection,
                        gem,
                        question_to_process,
                        make_log(log_entries),
                    )
                except Exception as exc:
                    answer, sources, confidence, attempts = f"Error: {exc}", [], 0.0, 1
                    log_entries.append(("error", f"Exception: {exc}", 0, None))

            st.session_state.messages.extend([
                {"role": "user", "content": question_to_process},
                {
                    "role": "assistant",
                    "content": answer,
                    "sources": sources,
                    "confidence": confidence,
                    "attempts": attempts,
                },
            ])
            st.session_state.last_log = log_entries
            st.rerun()

        # Healing log timeline — below conversation
        if st.session_state.last_log:
            st.markdown('<hr style="border-color:#1E1E2E;margin:18px 0 12px 0;">', unsafe_allow_html=True)
            st.markdown(
                '<p style="color:#4A4A62;font-size:0.7rem;font-weight:600;'
                'letter-spacing:0.09em;margin:0 0 10px 0;">HEALING LOG</p>',
                unsafe_allow_html=True,
            )
            st.markdown(render_timeline(st.session_state.last_log), unsafe_allow_html=True)


if __name__ == "__main__":
    main()
