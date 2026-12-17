import os
from contextlib import asynccontextmanager
from pathlib import Path

import faiss
import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse
from groq import Groq
from pydantic import BaseModel
from pypdf import PdfReader
from sklearn.feature_extraction.text import TfidfVectorizer

GROQ_MODEL = os.environ.get("GROQ_MODEL", "openai/gpt-oss-20b")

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


def find_pdf_path() -> Path | None:
    for candidate in PDF_CANDIDATES:
        if candidate.exists() and candidate.is_file():
            return candidate
    for pdf_file in Path(".").glob("*.pdf"):
        return pdf_file
    return None


def extract_chunks_from_pdf(pdf_path: Path, chunk_size: int = 800, overlap: int = 120) -> list[str]:
    reader = PdfReader(str(pdf_path))
    chunks: list[str] = []

    for page_num, page in enumerate(reader.pages, start=1):
        text = (page.extract_text() or "").strip()
        if not text:
            continue
        cleaned = " ".join(text.split())
        step = max(1, chunk_size - overlap)
        for start in range(0, len(cleaned), step):
            piece = cleaned[start : start + chunk_size].strip()
            if piece:
                chunks.append(f"[Page {page_num}] {piece}")

    return chunks


def build_index_on_startup() -> None:
    global retriever, source_mode, chunk_count
    pdf_path = find_pdf_path()
    if pdf_path:
        chunks = extract_chunks_from_pdf(pdf_path)
        source_mode = f"pdf:{pdf_path.name}"
    else:
        chunks = [
            "Pakistan Food Composition Table sample entry: Boiled Basmati Rice (100g) provides energy, carbohydrate, protein, and fat values.",
            "Pakistan Food Composition Table sample entry: Chicken Biryani (100g) contains cooked rice, chicken, spices, and cooking oil.",
        ]
        source_mode = "fallback_sample"

    retriever = TfidfFaissRetriever(chunks)
    chunk_count = len(chunks)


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
        "source_mode": source_mode,
        "chunks_indexed": chunk_count,
    }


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
        body { font-family: Arial, sans-serif; max-width: 760px; margin: 40px auto; padding: 0 16px; }
        textarea { width: 100%; height: 80px; padding: 10px; font-size: 15px; }
        button { margin-top: 10px; padding: 10px 18px; font-size: 15px; cursor: pointer; }
        pre { background: #f4f4f4; padding: 14px; white-space: pre-wrap; border-radius: 6px; }
      </style>
    </head>
    <body>
      <h2>Food Composition Table RAG</h2>
      <textarea id="q" placeholder="Ask about nutrition values per 100g (e.g., energy, protein, fat, carbohydrates)..."></textarea><br />
      <button onclick="ask()">Ask</button>
      <h3>Answer</h3>
      <pre id="ans">Waiting for a question...</pre>
      <script>
        async function ask() {
          const question = document.getElementById("q").value.trim();
          const ansEl = document.getElementById("ans");
          if (!question) return;
          ansEl.textContent = "Searching...";
          const res = await fetch("/ask", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ question, top_k: 4 })
          });
          const data = await res.json();
          ansEl.textContent = res.ok ? data.answer : (data.detail || "Error");
        }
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
