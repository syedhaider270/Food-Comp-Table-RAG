import base64
import io
import os
from contextlib import asynccontextmanager
from pathlib import Path

import faiss
import numpy as np
import pypdfium2 as pdfium
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse
from groq import Groq
from PIL import Image
from pydantic import BaseModel
from pypdf import PdfReader
from sklearn.feature_extraction.text import TfidfVectorizer

GROQ_MODEL = os.environ.get("GROQ_MODEL", "openai/gpt-oss-20b")
GROQ_VISION_MODEL = os.environ.get("GROQ_VISION_MODEL", "qwen/qwen3.8-27b")
DEFAULT_MAX_OCR_PAGES = int(os.environ.get("MAX_OCR_PAGES", "5"))

PDF_CANDIDATES = [
    Path("data/food_composition_table.pdf"),
    Path("food_composition_table.pdf"),
]


class TfidfFaissRetriever:
    def __init__(self, chunks: list[str]):
        self.chunks = chunks
        self.vectorizer = TfidfVectorizer(
            lowercase=True,
            stop_words="english",
            ngram_range=(1, 2),
            max_features=20000,
        )
        self.index = None
        if chunks:
            self._build_index()

    def _build_index(self) -> None:
        matrix = self.vectorizer.fit_transform(self.chunks).astype(np.float32).toarray()
        faiss.normalize_L2(matrix)
        dim = matrix.shape[1]
        self.index = faiss.IndexFlatIP(dim)
        self.index.add(matrix)

    def search(self, query: str, top_k: int = 4) -> list[dict]:
        if not self.index or not self.chunks:
            return []
        q_vec = self.vectorizer.transform([query]).astype(np.float32).toarray()
        faiss.normalize_L2(q_vec)
        k = min(top_k, len(self.chunks))
        scores, indices = self.index.search(q_vec, k)

        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx != -1:
                results.append({
                    "text": self.chunks[idx],
                    "score": float(score),
                })
        return results


retriever: TfidfFaissRetriever | None = None
source_mode: str = "uninitialized"
chunk_count: int = 0
ocr_pages_used: int = 0


def chunk_page_text(page_num: int, text: str, chunk_size: int = 800, overlap: int = 120) -> list[str]:
    cleaned = " ".join(text.split()).strip()
    if not cleaned:
        return []
    step = max(1, chunk_size - overlap)
    out: list[str] = []
    for start in range(0, len(cleaned), step):
        piece = cleaned[start : start + chunk_size].strip()
        if piece:
            out.append(f"[Page {page_num}] {piece}")
    return out


def render_page_jpeg_b64(doc: pdfium.PdfDocument, page_index: int) -> str:
    page = doc[page_index]
    bitmap = page.render(scale=1.15)
    pil_img: Image.Image = bitmap.to_pil().convert("RGB")
    pil_img.thumbnail((1150, 1150))

    buf = io.BytesIO()
    pil_img.save(buf, format="JPEG", quality=75)
    return base64.b64encode(buf.getvalue()).decode("utf-8")


def ocr_batch_via_groq(batch_items: list[tuple[int, str]], api_key: str) -> dict[int, str]:
    if not batch_items:
        return {}

    page_nums = [p_num for p_num, _ in batch_items]
    content_blocks: list[dict] = [
        {
            "type": "text",
            "text": (
                f"Extract readable text and table values from pages {page_nums}. "
                "Prefix each page's output clearly with '--- PAGE <number> ---' "
                "and preserve food names, units, and numeric values."
            ),
        }
    ]
    for _, b64_img in batch_items:
        content_blocks.append({
            "type": "image_url",
            "image_url": {"url": f"data:image/jpeg;base64,{b64_img}"},
        })

    client = Groq(api_key=api_key)
    resp = client.chat.completions.create(
        model=GROQ_VISION_MODEL,
        temperature=0.0,
        messages=[{"role": "user", "content": content_blocks}],
    )
    raw = (resp.choices[0].message.content or "").strip()
    if not raw:
        return {}

    if len(batch_items) == 1:
        return {batch_items[0][0]: raw}

    return {p_num: raw for p_num, _ in batch_items}


def extract_chunks_from_pdf_bytes(
    pdf_bytes: bytes, max_ocr_pages: int = DEFAULT_MAX_OCR_PAGES
) -> tuple[list[str], int, bool, str | None]:
    reader = PdfReader(io.BytesIO(pdf_bytes))
    chunks: list[str] = []
    page_texts: dict[int, str] = {}
    pages_needing_ocr: list[int] = []

    for idx, page in enumerate(reader.pages):
        page_num = idx + 1
        text = (page.extract_text() or "").strip()
        if len(text) >= 25:
            page_texts[page_num] = text
        elif len(pages_needing_ocr) < max(0, max_ocr_pages):
            pages_needing_ocr.append(idx)

    ocr_count = 0
    used_ocr = False
    last_ocr_error: str | None = None
    api_key = os.environ.get("GROQ_API_KEY")

    if pages_needing_ocr:
        if not api_key:
            last_ocr_error = "GROQ_API_KEY is missing, so scanned pages could not be OCR'd."
        else:
            doc = pdfium.PdfDocument(pdf_bytes)
            try:
                batch_size = 2
                for i in range(0, len(pages_needing_ocr), batch_size):
                    sub_indices = pages_needing_ocr[i : i + batch_size]
                    batch_items: list[tuple[int, str]] = []
                    for p_idx in sub_indices:
                        try:
                            b64_img = render_page_jpeg_b64(doc, p_idx)
                            batch_items.append((p_idx + 1, b64_img))
                        except Exception as exc:
                            last_ocr_error = str(exc)

                    if not batch_items:
                        continue

                    try:
                        ocr_map = ocr_batch_via_groq(batch_items, api_key)
                        for p_num, ocr_txt in ocr_map.items():
                            if ocr_txt:
                                page_texts[p_num] = ocr_txt
                        ocr_count += len(batch_items)
                        used_ocr = True
                    except Exception as exc:
                        last_ocr_error = str(exc)
            finally:
                doc.close()

    for page_num in sorted(page_texts.keys()):
        chunks.extend(chunk_page_text(page_num, page_texts[page_num]))

    return chunks, ocr_count, used_ocr, last_ocr_error


def find_pdf_path() -> Path | None:
    for candidate in PDF_CANDIDATES:
        if candidate.exists() and candidate.is_file():
            return candidate
    for pdf_file in Path(".").glob("*.pdf"):
        return pdf_file
    return None


def index_pdf_bytes(
    filename: str, pdf_bytes: bytes, max_ocr_pages: int = DEFAULT_MAX_OCR_PAGES
) -> dict:
    global retriever, source_mode, chunk_count, ocr_pages_used

    chunks, ocr_count, used_ocr, last_ocr_error = extract_chunks_from_pdf_bytes(
        pdf_bytes, max_ocr_pages=max_ocr_pages
    )
    if not chunks:
        detail = "No readable text could be extracted from this PDF."
        if last_ocr_error:
            detail += f" OCR detail: {last_ocr_error}"
        raise ValueError(detail)

    retriever = TfidfFaissRetriever(chunks)
    chunk_count = len(chunks)
    ocr_pages_used = ocr_count
    mode_tag = "scanned+typed" if used_ocr else "typed"
    source_mode = f"pdf:{filename} ({mode_tag})"

    return {
        "filename": filename,
        "source_mode": source_mode,
        "chunks_indexed": chunk_count,
        "ocr_pages": ocr_pages_used,
    }


def build_index_on_startup() -> None:
    global retriever, source_mode, chunk_count, ocr_pages_used
    pdf_path = find_pdf_path()
    if pdf_path:
        try:
            index_pdf_bytes(pdf_path.name, pdf_path.read_bytes())
            return
        except Exception:
            pass

    chunks = [
        "Pakistan Food Composition Table sample entry: Boiled Basmati Rice (100g) provides energy, carbohydrate, protein, and fat values.",
        "Pakistan Food Composition Table sample entry: Chicken Biryani (100g) contains cooked rice, chicken, spices, and cooking oil.",
    ]
    retriever = TfidfFaissRetriever(chunks)
    chunk_count = len(chunks)
    ocr_pages_used = 0
    source_mode = "fallback_sample"


@asynccontextmanager
async def lifespan(app: FastAPI):
    build_index_on_startup()
    yield


app = FastAPI(title="Food Composition Table RAG", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


class AskRequest(BaseModel):
    question: str
    top_k: int = 4


class AskResponse(BaseModel):
    answer: str
    sources: list[dict]


@app.get("/health")
def health():
    return {
        "status": "ok",
        "model": GROQ_MODEL,
        "vision_model": GROQ_VISION_MODEL,
        "source_mode": source_mode,
        "chunks_indexed": chunk_count,
        "ocr_pages": ocr_pages_used,
    }


@app.post("/upload")
async def upload_pdf(
    file: UploadFile = File(...),
    max_ocr_pages: int = Form(DEFAULT_MAX_OCR_PAGES),
):
    if not file.filename or not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Please upload a valid .pdf file.")

    pdf_bytes = await file.read()
    if not pdf_bytes:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")

    try:
        info = index_pdf_bytes(file.filename, pdf_bytes, max_ocr_pages=max_ocr_pages)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Failed to process PDF: {exc}") from exc

    return {"status": "indexed", **info}


@app.get("/", response_class=HTMLResponse)
def home():
    return """
    <!DOCTYPE html>
    <html lang="en">
    <head>
      <meta charset="UTF-8" />
      <meta name="viewport" content="width=device-width, initial-scale=1.0" />
      <title>Food Composition Table RAG</title>
      <style>
        :root {
          --bg-1: #0f172a;
          --bg-2: #1e1b4b;
          --card: #ffffff;
          --ink: #0f172a;
          --muted: #64748b;
          --grad-main: linear-gradient(135deg, #ff5f6d 0%, #ffc371 50%, #38bdf8 100%);
          --grad-btn: linear-gradient(135deg, #7c3aed 0%, #ec4899 55%, #f97316 100%);
          --grad-upload: linear-gradient(135deg, #06b6d4 0%, #3b82f6 55%, #8b5cf6 100%);
        }
        * { box-sizing: border-box; }
        body {
          margin: 0;
          min-height: 100vh;
          font-family: "Segoe UI", system-ui, -apple-system, sans-serif;
          color: var(--ink);
          background:
            radial-gradient(circle at 12% 15%, rgba(236, 72, 153, 0.35), transparent 40%),
            radial-gradient(circle at 88% 20%, rgba(56, 189, 248, 0.35), transparent 42%),
            radial-gradient(circle at 50% 90%, rgba(249, 115, 22, 0.28), transparent 45%),
            linear-gradient(135deg, var(--bg-1), var(--bg-2));
          padding: 32px 16px 60px;
        }
        .container {
          max-width: 880px;
          margin: 0 auto;
        }
        .hero {
          background: rgba(255, 255, 255, 0.95);
          border-radius: 22px;
          padding: 24px 28px;
          box-shadow: 0 20px 50px rgba(0, 0, 0, 0.3);
          border: 2px solid transparent;
          background-clip: padding-box;
          position: relative;
          margin-bottom: 22px;
        }
        .hero::before {
          content: "";
          position: absolute;
          inset: -2px;
          border-radius: 24px;
          background: var(--grad-main);
          z-index: -1;
        }
        .hero-top {
          display: flex;
          flex-wrap: wrap;
          justify-content: space-between;
          align-items: center;
          gap: 12px;
        }
        h1 {
          margin: 0;
          font-size: 1.75rem;
          background: linear-gradient(90deg, #7c3aed, #ec4899, #f97316);
          -webkit-background-clip: text;
          -webkit-text-fill-color: transparent;
        }
        .subtitle {
          margin: 6px 0 0;
          color: var(--muted);
          font-size: 0.95rem;
        }
        .pills {
          display: flex;
          flex-wrap: wrap;
          gap: 8px;
          margin-top: 14px;
        }
        .pill {
          padding: 6px 12px;
          border-radius: 999px;
          font-size: 0.8rem;
          font-weight: 600;
          color: #fff;
          background: linear-gradient(90deg, #0ea5e9, #6366f1);
        }
        .pill.warm {
          background: linear-gradient(90deg, #f97316, #ec4899);
        }
        .grid {
          display: grid;
          grid-template-columns: 1fr;
          gap: 20px;
        }
        .card {
          background: var(--card);
          border-radius: 20px;
          padding: 22px 24px;
          box-shadow: 0 14px 35px rgba(15, 23, 42, 0.25);
        }
        .card h2 {
          margin: 0 0 12px;
          font-size: 1.15rem;
          display: flex;
          align-items: center;
          gap: 8px;
        }
        .upload-row {
          display: flex;
          flex-wrap: wrap;
          align-items: center;
          gap: 12px;
        }
        input[type="file"] {
          flex: 1 1 220px;
          padding: 10px;
          border: 2px dashed #a855f7;
          border-radius: 12px;
          background: #faf5ff;
          font-size: 0.9rem;
        }
        .ocr-limit {
          display: flex;
          align-items: center;
          gap: 6px;
          font-size: 0.88rem;
          font-weight: 600;
          color: #334155;
        }
        input[type="number"] {
          width: 68px;
          padding: 9px 8px;
          border: 2px solid #cbd5e1;
          border-radius: 10px;
          font-size: 0.9rem;
        }
        button {
          border: none;
          border-radius: 12px;
          padding: 11px 20px;
          font-size: 0.95rem;
          font-weight: 700;
          color: #fff;
          cursor: pointer;
          transition: transform 0.12s ease, box-shadow 0.12s ease;
        }
        button:hover:not(:disabled) {
          transform: translateY(-1px);
          box-shadow: 0 8px 20px rgba(236, 72, 153, 0.35);
        }
        button:disabled {
          opacity: 0.65;
          cursor: not-allowed;
        }
        .btn-upload {
          background: var(--grad-upload);
        }
        .btn-ask {
          background: var(--grad-btn);
          margin-top: 12px;
        }
        textarea {
          width: 100%;
          min-height: 92px;
          padding: 14px;
          border-radius: 14px;
          border: 2px solid #e2e8f0;
          font-size: 1rem;
          font-family: inherit;
          resize: vertical;
          transition: border-color 0.15s ease;
        }
        textarea:focus {
          outline: none;
          border-color: #ec4899;
        }
        .status-msg {
          margin-top: 10px;
          font-size: 0.9rem;
          font-weight: 600;
          color: #0284c7;
          min-height: 20px;
        }
        .answer-box {
          margin-top: 14px;
          padding: 16px;
          border-radius: 14px;
          background: linear-gradient(135deg, #fff7ed 0%, #fdf2f8 50%, #eff6ff 100%);
          border-left: 5px solid #ec4899;
          white-space: pre-wrap;
          line-height: 1.55;
          font-size: 0.98rem;
        }
        .sources {
          margin-top: 14px;
          display: grid;
          gap: 10px;
        }
        .src-item {
          background: #f8fafc;
          border: 1px solid #e2e8f0;
          border-radius: 12px;
          padding: 10px 12px;
          font-size: 0.85rem;
          color: #334155;
        }
        .src-score {
          font-weight: 700;
          color: #7c3aed;
          margin-bottom: 4px;
        }
      </style>
    </head>
    <body>
      <div class="container">
        <div class="hero">
          <div class="hero-top">
            <div>
              <h1>Food Composition Table RAG</h1>
              <p class="subtitle">Upload a typed or scanned PDF and ask nutrition & composition questions</p>
            </div>
          </div>
          <div class="pills">
            <span class="pill warm" id="pill-source">Source: loading...</span>
            <span class="pill" id="pill-chunks">Chunks: 0</span>
            <span class="pill warm" id="pill-model">Model: loading...</span>
          </div>
        </div>

        <div class="grid">
          <div class="card">
            <h2>1. Upload PDF (Typed or Scanned)</h2>
            <div class="upload-row">
              <input type="file" id="pdfFile" accept="application/pdf,.pdf" />
              <label class="ocr-limit">
                Max OCR pages:
                <input type="number" id="maxOcrPages" min="0" max="50" value="5" />
              </label>
              <button class="btn-upload" id="uploadBtn" onclick="uploadPdf()">Upload & Index PDF</button>
            </div>
            <div class="status-msg" id="uploadStatus">Tip: Keep "Max OCR pages" small (e.g., 3–6) for faster uploads on free hosting.</div>
          </div>

          <div class="card">
            <h2>2. Ask About Food & Nutrition Values</h2>
            <textarea id="question" placeholder="Example: What is the energy, protein, fat, and carbohydrate content per 100g of Roti?"></textarea>
            <button class="btn-ask" id="askBtn" onclick="askQuestion()">Get Answer</button>
            <div class="answer-box" id="answerBox">Your answer will appear here...</div>
            <div class="sources" id="sourcesBox"></div>
          </div>
        </div>
      </div>

      <script>
        async function refreshHealth() {
          try {
            const res = await fetch("/health");
            const data = await res.json();
            document.getElementById("pill-source").textContent = "Source: " + (data.source_mode || "ready");
            document.getElementById("pill-chunks").textContent = "Chunks: " + (data.chunks_indexed ?? 0);
            document.getElementById("pill-model").textContent = "Model: " + (data.model || "");
          } catch (_) {}
        }

        async function uploadPdf() {
          const input = document.getElementById("pdfFile");
          const maxPagesInput = document.getElementById("maxOcrPages");
          const uploadBtn = document.getElementById("uploadBtn");
          const statusEl = document.getElementById("uploadStatus");
          if (!input.files || !input.files[0]) {
            statusEl.textContent = "Please choose a PDF file first.";
            return;
          }
          const formData = new FormData();
          formData.append("file", input.files[0]);
          formData.append("max_ocr_pages", String(Math.max(0, Math.min(50, Number(maxPagesInput.value) || 5))));

          uploadBtn.disabled = true;
          statusEl.textContent = "Uploading and running batched text/OCR extraction...";
          try {
            const res = await fetch("/upload", { method: "POST", body: formData });
            const data = await res.json();
            if (!res.ok) {
              statusEl.textContent = "Error: " + (data.detail || "Upload failed");
              return;
            }
            statusEl.textContent =
              `Indexed "${data.filename}" — ${data.chunks_indexed} chunks (OCR pages: ${data.ocr_pages}).`;
            refreshHealth();
          } catch (err) {
            statusEl.textContent = "Request timed out or network error — try a lower Max OCR pages value.";
          } finally {
            uploadBtn.disabled = false;
          }
        }

        async function askQuestion() {
          const qEl = document.getElementById("question");
          const ansEl = document.getElementById("answerBox");
          const srcEl = document.getElementById("sourcesBox");
          const askBtn = document.getElementById("askBtn");
          const question = qEl.value.trim();
          if (!question) return;

          askBtn.disabled = true;
          ansEl.textContent = "Retrieving relevant sections and generating answer...";
          srcEl.innerHTML = "";
          try {
            const res = await fetch("/ask", {
              method: "POST",
              headers: { "Content-Type": "application/json" },
              body: JSON.stringify({ question, top_k: 4 })
            });
            const data = await res.json();
            if (!res.ok) {
              ansEl.textContent = "Error: " + (data.detail || "Request failed");
              return;
            }
            ansEl.textContent = data.answer || "No answer returned.";
            if (Array.isArray(data.sources) && data.sources.length) {
              srcEl.innerHTML = data.sources.map((s, i) =>
                `<div class="src-item"><div class="src-score">Match #${i + 1} (score: ${Number(s.score).toFixed(3)})</div>${escapeHtml(s.text)}</div>`
              ).join("");
            }
          } catch (_) {
            ansEl.textContent = "Network error while querying /ask.";
          } finally {
            askBtn.disabled = false;
          }
        }

        function escapeHtml(str) {
          return String(str)
            .replace(/&/g, "&amp;")
            .replace(/</g, "&lt;")
            .replace(/>/g, "&gt;")
            .replace(/"/g, "&quot;");
        }

        refreshHealth();
      </script>
    </body>
    </html>
    """


@app.post("/ask", response_model=AskResponse)
def ask(payload: AskRequest):
    question = payload.question.strip()
    if not question:
        raise HTTPException(status_code=400, detail="Question cannot be empty.")

    api_key = os.environ.get("GROQ_API_KEY")
    if not api_key:
        raise HTTPException(status_code=500, detail="GROQ_API_KEY is not configured in environment variables.")

    matches = retriever.search(question, top_k=payload.top_k) if retriever else []
    context_block = "\n\n".join(m["text"] for m in matches) if matches else "No matching context found."

    client = Groq(api_key=api_key)
    completion = client.chat.completions.create(
        model=GROQ_MODEL,
        temperature=0.2,
        messages=[
            {
                "role": "system",
                "content": (
                    "You are a helpful assistant answering questions strictly from the provided "
                    "Food Composition Table context. Cite page numbers when available and state "
                    "clearly if a value is not present in the context."
                ),
            },
            {
                "role": "user",
                "content": f"Context:\n{context_block}\n\nQuestion:\n{question}",
            },
        ],
    )

    answer_text = completion.choices[0].message.content or ""
    return AskResponse(answer=answer_text, sources=matches)


if __name__ == "__main__":
    import uvicorn

    port = int(os.environ.get("PORT", 8000))
    uvicorn.run("app:app", host="0.0.0.0", port=port, reload=False)
