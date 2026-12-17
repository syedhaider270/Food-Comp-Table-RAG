import base64
import io
import os
from contextlib import asynccontextmanager
from pathlib import Path

import faiss
import gradio as gr
import numpy as np
import pypdfium2 as pdfium
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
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


def generate_rag_answer(question: str, top_k: int = 4) -> tuple[str, list[dict]]:
    q = (question or "").strip()
    if not q:
        raise ValueError("Question cannot be empty.")

    api_key = os.environ.get("GROQ_API_KEY")
    if not api_key:
        raise RuntimeError("GROQ_API_KEY is not configured in environment variables.")

    matches = retriever.search(q, top_k=top_k) if retriever else []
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
                "content": f"Context:\n{context_block}\n\nQuestion:\n{q}",
            },
        ],
    )

    answer_text = completion.choices[0].message.content or ""
    return answer_text, matches


def format_status_md() -> str:
    return (
        f"**Source:** `{source_mode}` &nbsp;|&nbsp; "
        f"**Chunks:** `{chunk_count}` &nbsp;|&nbsp; "
        f"**OCR Pages:** `{ocr_pages_used}` &nbsp;|&nbsp; "
        f"**Model:** `{GROQ_MODEL}`"
    )


def gradio_upload_handler(file_path: str | None, max_ocr_pages: int) -> tuple[str, str]:
    if not file_path:
        return "Please select a `.pdf` file first.", format_status_md()
    path = Path(file_path)
    if not path.exists() or path.suffix.lower() != ".pdf":
        return "Please upload a valid `.pdf` file.", format_status_md()

    try:
        info = index_pdf_bytes(
            path.name,
            path.read_bytes(),
            max_ocr_pages=int(max_ocr_pages or 0),
        )
        msg = (
            f"Indexed **{info['filename']}** — **{info['chunks_indexed']}** chunks "
            f"(OCR pages: **{info['ocr_pages']}**)."
        )
        return msg, format_status_md()
    except Exception as exc:
        return f"Error: {exc}", format_status_md()


def gradio_ask_handler(question: str, top_k: int) -> tuple[str, str]:
    try:
        answer_text, matches = generate_rag_answer(question, top_k=int(top_k or 4))
    except Exception as exc:
        return f"Error: {exc}", ""

    if not matches:
        sources_md = "_No matching context chunks found._"
    else:
        parts = [
            f"**Match #{i + 1}** (score: `{m['score']:.3f}`)\n\n{m['text']}"
            for i, m in enumerate(matches)
        ]
        sources_md = "\n\n---\n\n".join(parts)

    return answer_text, sources_md


@asynccontextmanager
async def lifespan(app: FastAPI):
    build_index_on_startup()
    yield


fastapi_app = FastAPI(title="Food Composition Table RAG", lifespan=lifespan)

fastapi_app.add_middleware(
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


@fastapi_app.get("/health")
def health():
    return {
        "status": "ok",
        "model": GROQ_MODEL,
        "vision_model": GROQ_VISION_MODEL,
        "source_mode": source_mode,
        "chunks_indexed": chunk_count,
        "ocr_pages": ocr_pages_used,
    }


@fastapi_app.post("/upload")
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


@fastapi_app.post("/ask", response_model=AskResponse)
def ask(payload: AskRequest):
    try:
        answer_text, matches = generate_rag_answer(payload.question, top_k=payload.top_k)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    return AskResponse(answer=answer_text, sources=matches)


CUSTOM_CSS = """
.gradio-container {
    max-width: 920px !important;
    margin: auto !important;
}
.hero-banner {
    background: linear-gradient(135deg, #7c3aed 0%, #ec4899 55%, #f97316 100%);
    color: #ffffff;
    padding: 20px 24px;
    border-radius: 16px;
    margin-bottom: 12px;
}
.hero-banner h1 {
    margin: 0 0 6px 0;
    font-size: 1.75rem;
    color: #ffffff;
}
.hero-banner p {
    margin: 0;
    opacity: 0.95;
}
"""

with gr.Blocks(title="Food Composition Table RAG") as demo:
    gr.HTML(
        """
        <div class="hero-banner">
            <h1>Food Composition Table RAG</h1>
            <p>Upload a typed or scanned PDF and ask nutrition &amp; composition questions</p>
        </div>
        """
    )
    status_bar = gr.Markdown(format_status_md())

    with gr.Group():
        gr.Markdown("### 1. Upload PDF (Typed or Scanned)")
        with gr.Row():
            pdf_input = gr.File(label="Select PDF", file_types=[".pdf"], type="filepath")
            with gr.Column(scale=1):
                max_ocr_input = gr.Number(
                    label="Max OCR Pages",
                    value=DEFAULT_MAX_OCR_PAGES,
                    precision=0,
                    minimum=0,
                    maximum=50,
                )
                upload_btn = gr.Button("Upload & Index PDF", variant="primary")
        upload_status = gr.Markdown(
            "Scanned pages automatically render and run OCR via Groq vision. "
            "Keep **Max OCR Pages** low (e.g., 3–6) for faster uploads on free hosting."
        )

    with gr.Group():
        gr.Markdown("### 2. Ask About Food & Nutrition Values")
        question_input = gr.Textbox(
            label="Your Question",
            lines=3,
            placeholder="Example: What is the energy, protein, fat, and carbohydrate content per 100g of Roti?",
        )
        with gr.Row():
            top_k_input = gr.Slider(label="Top Chunks (top_k)", minimum=1, maximum=8, value=4, step=1)
            ask_btn = gr.Button("Get Answer", variant="primary")

        answer_output = gr.Markdown(label="Answer", value="_Your answer will appear here..._")
        with gr.Accordion("Retrieved Context Sources", open=False):
            sources_output = gr.Markdown("_No sources yet._")

    upload_btn.click(
        fn=gradio_upload_handler,
        inputs=[pdf_input, max_ocr_input],
        outputs=[upload_status, status_bar],
    )
    ask_btn.click(
        fn=gradio_ask_handler,
        inputs=[question_input, top_k_input],
        outputs=[answer_output, sources_output],
    )

app = gr.mount_gradio_app(
    fastapi_app,
    demo,
    path="/",
    theme=gr.themes.Soft(primary_hue="pink", secondary_hue="violet"),
    css=CUSTOM_CSS,
)

if __name__ == "__main__":
    import uvicorn

    port = int(os.environ.get("PORT", 8000))
    uvicorn.run("app:app", host="0.0.0.0", port=port, reload=False)
