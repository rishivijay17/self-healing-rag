# Self-Healing RAG
A PDF question-answering app I built to experiment with making RAG pipelines more reliable.
The idea was simple: instead of returning a bad answer silently, the system notices when
retrieval or the answer is poor, and tries again with a refined approach.

![Main](screenshots/main.png)
![Healing Log](screenshots/healing.png)

---

## What it does
- Upload any PDF and ask questions about it
- Retrieves relevant chunks using adaptive strategies — TF-IDF, BM25, or keyword fallback depending on confidence
- Sends context to Gemini to generate an answer
- Automatically retries up to 3 times if the answer seems weak
- Shows a live healing log with confidence scores, strategy used, and query rewrites
- Answer quality indicators — HIGH/MEDIUM/LOW confidence badges
- Document statistics — total chunks, average chunk size, processing time

---

## How the self-healing works
Each question goes through up to 3 attempts:
1. **Attempt 1** — searches with your original query using TF-IDF, fetches top 5 chunks, checks if the retrieved context is relevant enough (cosine similarity ≥ 0.10) and if the answer sounds confident
2. **Attempt 2** — if either check fails, switches to BM25 retrieval, rewrites the query as *"What does the document say about: [your question]"* and fetches 7 chunks
3. **Attempt 3** — falls back to keyword matching with a more detailed rephrasing and fetches 9 chunks; returns whatever it has at this point regardless

The healing log panel shows the score, strategy, and outcome of every step in real time.

---

## Tech stack
| Layer | Library |
|---|---|
| UI | Streamlit |
| PDF parsing | pdfplumber |
| Text splitting | langchain-text-splitters |
| Retrieval | scikit-learn (TF-IDF + cosine similarity), BM25 |
| Answer generation | Google Gemini 2.5 Flash via google-genai |
| Config | python-dotenv |

---

## Setup

### Easy Way (Recommended)
Double click `Launch RAG.bat` in the project folder.
It will automatically start the app and open it in your browser.

### Manual Way

**1. Clone and install dependencies**
```bash
git clone <repo-url>
cd self-healing-rag
pip install -r requirements.txt
```

**2. Add your Gemini API key**
Create a `.env` file in the project root:
```
GEMINI_API_KEY=your_key_here
```
You can get a free key at [aistudio.google.com](https://aistudio.google.com).

**3. Run the app**
```bash
streamlit run app.py
```

---

## Troubleshooting
**"GEMINI_API_KEY not found"** — make sure `.env` is in the same folder as `app.py` and the key name matches exactly.

**PDF shows no text** — pdfplumber only works on text-based PDFs. Scanned/image PDFs won't work without OCR.

**Relevance scores are always low** — TF-IDF works on exact keyword overlap. If your question uses different wording than the document, scores will be low. Try rephrasing to match terms used in the PDF.

**App won't start** — check that you're using Python 3.10+ (`python --version`) and that all packages installed without errors.
