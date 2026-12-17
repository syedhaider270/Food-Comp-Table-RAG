import os
import re
from contextlib import asynccontextmanager
from pathlib import Path
from typing import List, Dict, Any

import faiss
import numpy as np
import torch
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from groq import Groq
from pydantic import BaseModel
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer

# Keep CPU thread usage low for free-tier cloud containers (e.g., Render 512MB RAM)
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
torch.set_num_threads(1)

PDF_FILENAME = "Book_Food_Composition_Table_for_Pakistan_.pdf"
EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
GROQ_MODEL_NAME = os.getenv("GROQ_MODEL", "openai/gpt-oss-20b")
TOP_K = 6

RAG_STATE: Dict[str, Any] = {
    "index": None,
    "chunks": [],
    "embedder": None,
    "pdf_loaded": False,
    "pdf_path": None,
    "error": None,
}


class QueryRequest(BaseModel):
    question: str
    top_k: int = TOP_K


class SourceChunk(BaseModel):
    chunk_id: int
    page: int
    score: float
    preview: str


class QueryResponse(BaseModel):
    answer: str
    model: str
    sources: List[SourceChunk]


def resolve_pdf_path() -> Path | None:
    """Locate the Pakistan Food Composition Table PDF in common directories."""
    env_path = os.getenv("FCT_PDF_PATH")
    candidates = []
    if env_path:
        candidates.append(Path(env_path))
    candidates.extend([
        Path(__file__).resolve().parent / PDF_FILENAME,
        Path.cwd() / PDF_FILENAME,
        Path("/content") / PDF_FILENAME,
    ])
    for candidate in candidates:
        if candidate.exists() and candidate.is_file():
            return candidate
    return None


def clean_text(text: str) -> str:
    """Normalize whitespace while preserving line breaks for table rows."""
    text = text.replace("\x00", " ")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def chunk_page_text(page_num: int, text: str, chunk_size: int = 900, overlap: int = 150) -> List[Dict[str, Any]]:
    """Split a single PDF page into overlapping text chunks with page metadata."""
    chunks: List[Dict[str, Any]] = []
    if not text:
        return chunks

    lines = text.splitlines()
    current_lines: List[str] = []
    current_len = 0

    for line in lines:
        line_len = len(line) + 1
        if current_len + line_len > chunk_size and current_lines:
            chunk_str = "\n".join(current_lines).strip()
            if chunk_str:
                chunks.append({
                    "page": page_num,
                    "text": f"[Page {page_num}] {chunk_str}",
                })
            # Retain trailing lines for overlap
            overlap_lines: List[str] = []
            overlap_len = 0
            for prev_line in reversed(current_lines):
                if overlap_len + len(prev_line) + 1 > overlap:
                    break
                overlap_lines.insert(0, prev_line)
                overlap_len += len(prev_line) + 1
            current_lines = overlap_lines
            current_len = overlap_len

        current_lines.append(line)
        current_len += line_len

    if current_lines:
        chunk_str = "\n".join(current_lines).strip()
        if chunk_str:
            chunks.append({
                "page": page_num,
                "text": f"[Page {page_num}] {chunk_str}",
            })

    return chunks


def build_rag_index_on_startup() -> None:
    """Extract PDF text, generate embeddings, and build a FAISS index on startup."""
    pdf_path = resolve_pdf_path()
    if pdf_path is None:
        RAG_STATE["pdf_loaded"] = False
        RAG_STATE["error"] = (
            f"Could not find '{PDF_FILENAME}'. Place it in the repository root or set FCT_PDF_PATH."
        )
        print(f"[WARN] {RAG_STATE['error']}")
        return

    print(f"[STARTUP] Loading PDF: {pdf_path}")
    reader = PdfReader(str(pdf_path))
    all_chunks: List[Dict[str, Any]] = []

    for idx, page in enumerate(reader.pages, start=1):
        raw = page.extract_text() or ""
        cleaned = clean_text(raw)
        if len(cleaned) < 20:
            continue
        page_chunks = chunk_page_text(idx, cleaned)
        all_chunks.extend(page_chunks)

    if not all_chunks:
        RAG_STATE["pdf_loaded"] = False
        RAG_STATE["error"] = "PDF was found, but no extractable text could be read."
        print(f"[ERROR] {RAG_STATE['error']}")
        return

    print(f"[STARTUP] Extracted {len(all_chunks)} chunks. Loading embedding model: {EMBEDDING_MODEL_NAME}")
    embedder = SentenceTransformer(EMBEDDING_MODEL_NAME, device="cpu")
    texts = [c["text"] for c in all_chunks]

    embeddings = embedder.encode(
        texts,
        batch_size=32,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=False,
    ).astype("float32")

    dimension = embeddings.shape[1]
    index = faiss.IndexFlatIP(dimension)
    index.add(embeddings)

    RAG_STATE["index"] = index
    RAG_STATE["chunks"] = all_chunks
    RAG_STATE["embedder"] = embedder
    RAG_STATE["pdf_loaded"] = True
    RAG_STATE["pdf_path"] = str(pdf_path)
    RAG_STATE["error"] = None
    print(f"[STARTUP] FAISS index ready with {index.ntotal} vectors (dim={dimension}).")


@asynccontextmanager
async def lifespan(app: FastAPI):
    build_rag_index_on_startup()
    yield


app = FastAPI(
    title="Pakistan Food Composition Table (2001) RAG API",
    description="Free RAG app over the Pakistan Food Composition Table using FAISS and Groq.",
    lifespan=lifespan,
)


def retrieve_context(question: str, top_k: int = TOP_K) -> List[Dict[str, Any]]:
    if not RAG_STATE["pdf_loaded"] or RAG_STATE["index"] is None:
        raise HTTPException(
            status_code=503,
            detail=RAG_STATE["error"] or "RAG index is not initialized.",
        )

    embedder: SentenceTransformer = RAG_STATE["embedder"]
    index: faiss.IndexFlatIP = RAG_STATE["index"]
    chunks: List[Dict[str, Any]] = RAG_STATE["chunks"]

    q_emb = embedder.encode(
        [question],
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=False,
    ).astype("float32")

    k = min(max(1, top_k), len(chunks))
    scores, indices = index.search(q_emb, k)

    results: List[Dict[str, Any]] = []
    for score, chunk_idx in zip(scores[0], indices[0]):
        if chunk_idx < 0:
            continue
        item = chunks[int(chunk_idx)]
        results.append({
            "chunk_id": int(chunk_idx),
            "page": item["page"],
            "score": float(score),
            "text": item["text"],
        })
    return results


def generate_answer_with_groq(question: str, retrieved: List[Dict[str, Any]]) -> str:
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        raise HTTPException(
            status_code=400,
            detail="GROQ_API_KEY environment variable is not set. Add it in Render or Colab.",
        )

    context_block = "\n\n---\n\n".join(item["text"] for item in retrieved)

    system_prompt = (
        "You are a knowledgeable nutrition and food-data assistant grounded strictly in the "
        "'Food Composition Table for Pakistan (Revised 2001)' provided in the context.\n"
        "Rules:\n"
        "1. Answer questions accurately using ONLY the provided context from the Pakistan Food Composition Table.\n"
        "2. When quoting nutrient values, include the exact units and basis (e.g., per 100 g of edible portion, "
        "K.cal, g, mg, mcg, R.E., ppm) as shown in the table.\n"
        "3. You may compare foods, list ingredients/methods for traditional foods or weaning mixes, or check "
        "recommended allowances/dietary patterns if present in the retrieved context.\n"
        "4. If the retrieved context does not contain enough information to answer a question, clearly state "
        "that the information is not found in the retrieved sections of the Pakistan Food Composition Table.\n"
        "5. Cite page numbers (e.g., [Page 15]) when referencing specific figures."
    )

    user_prompt = (
        f"Context from Pakistan Food Composition Table (2001):\n{context_block}\n\n"
        f"Question: {question}"
    )

    client = Groq(api_key=api_key)
    completion = client.chat.completions.create(
        model=GROQ_MODEL_NAME,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        temperature=0.2,
        max_tokens=1024,
    )
    return completion.choices[0].message.content or ""


@app.get("/health")
def health() -> Dict[str, Any]:
    return {
        "status": "ok",
        "pdf_loaded": RAG_STATE["pdf_loaded"],
        "pdf_path": RAG_STATE["pdf_path"],
        "total_chunks": len(RAG_STATE["chunks"]),
        "groq_model": GROQ_MODEL_NAME,
        "has_groq_key": bool(os.getenv("GROQ_API_KEY")),
        "error": RAG_STATE["error"],
    }


@app.post("/ask", response_model=QueryResponse)
def ask_question(payload: QueryRequest) -> QueryResponse:
    q = payload.question.strip()
    if not q:
        raise HTTPException(status_code=400, detail="Question cannot be empty.")

    retrieved = retrieve_context(q, top_k=payload.top_k)
    answer = generate_answer_with_groq(q, retrieved)

    sources = [
        SourceChunk(
            chunk_id=item["chunk_id"],
            page=item["page"],
            score=round(item["score"], 4),
            preview=item["text"][:220] + ("..." if len(item["text"]) > 220 else ""),
        )
        for item in retrieved
    ]

    return QueryResponse(
        answer=answer,
        model=GROQ_MODEL_NAME,
        sources=sources,
    )


@app.get("/", response_class=HTMLResponse)
def home() -> str:
    return """
<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Pakistan Food Composition RAG</title>
  <style>
    body { font-family: system-ui, -apple-system, sans-serif; max-width: 860px; margin: 2rem auto; padding: 0 1rem; background: #f8fafc; color: #0f172a; }
    h1 { margin-bottom: 0.25rem; }
    .sub { color: #475569; margin-bottom: 1.5rem; }
    .box { background: #ffffff; border: 1px solid #e2e8f0; border-radius: 10px; padding: 1.25rem; margin-bottom: 1rem; }
    textarea { width: 100%; height: 85px; padding: 0.75rem; border: 1px solid #cbd5e1; border-radius: 8px; font-size: 1rem; box-sizing: border-box; }
    button { margin-top: 0.75rem; background: #0f766e; color: #fff; border: none; padding: 0.65rem 1.25rem; border-radius: 8px; font-size: 1rem; cursor: pointer; }
    button:hover { background: #115e59; }
    .answer { white-space: pre-wrap; line-height: 1.55; }
    .sources { font-size: 0.875rem; color: #334155; margin-top: 1rem; border-top: 1px solid #e2e8f0; padding-top: 0.75rem; }
    .src-item { margin-bottom: 0.5rem; background: #f1f5f9; padding: 0.5rem 0.75rem; border-radius: 6px; }
  </style>
</head>
<body>
  <h1>Pakistan Food Composition Table (2001) RAG</h1>
  <p class="sub">Ask about nutrients, Urdu/English food names, weaning mixes, RDA tables, or traditional Pakistani dishes.</p>
  <div class="box">
    <textarea id="question" placeholder="Example: What is the energy, protein, and iron in 100g of Masur lentil or Biryani?"></textarea>
    <button onclick="ask()">Ask Question</button>
  </div>
  <div class="box" id="resultBox" style="display:none;">
    <h3>Answer</h3>
    <div class="answer" id="answer"></div>
    <div class="sources" id="sources"></div>
  </div>
  <script>
    async function ask() {
      const q = document.getElementById('question').value.trim();
      if (!q) return;
      const box = document.getElementById('resultBox');
      const ans = document.getElementById('answer');
      const srcs = document.getElementById('sources');
      box.style.display = 'block';
      ans.textContent = 'Retrieving data from FAISS and generating answer via Groq...';
      srcs.innerHTML = '';
      try {
        const res = await fetch('/ask', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ question: q, top_k: 6 })
        });
        const data = await res.json();
        if (!res.ok) {
          ans.textContent = 'Error: ' + (data.detail || res.statusText);
          return;
        }
        ans.textContent = data.answer;
        srcs.innerHTML = '<strong>Retrieved PDF Sources:</strong><br/>' + data.sources.map(s =>
          `<div class="src-item"><strong>Page ${s.page}</strong> (score: ${s.score}) — ${s.preview}</div>`
        ).join('');
      } catch (err) {
        ans.textContent = 'Request failed: ' + err;
      }
    }
  </script>
</body>
</html>
"""


if __name__ == "__main__":
    import uvicorn
    port = int(os.getenv("PORT", "8000"))
    uvicorn.run("app:app", host="0.0.0.0", port=port, reload=False)
