import os
import re
from contextlib import asynccontextmanager
from typing import List, Optional

import faiss
import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from groq import Groq
from pydantic import BaseModel
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer

DEFAULT_PDF_FILENAME = "Book_Food_Composition_Table_for_Pakistan_.pdf"
EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
GROQ_MODEL_NAME = "llama-3.3-70b-versatile"

# Embedded reference knowledge from Food Composition Table for Pakistan (Revised 2001)
# (NWFP Agricultural University, Peshawar / UNICEF / Ministry of Planning and Development)
# so the app starts reliably even if only app.py, requirements.txt, and README.md are uploaded.
FALLBACK_KB_CHUNKS: List[str] = [
    (
        "Document Overview (Food Composition Table for Pakistan, Revised 2001): "
        "Compiled by the Department of Agricultural Chemistry, NWFP Agricultural University, Peshawar, "
        "with UNICEF Islamabad and the Ministry of Planning and Development, Government of Pakistan. "
        "Covers ~200 food commodities across 13 groups (A-M), infant weaning and supplementary food mixes, "
        "and 17 traditional Pakistani dishes (nutrient composition per 100 g edible portion, ingredients, and methods)."
    ),
    (
        "Dietary Patterns & RDA (Tables 1-3, Revised 2001): "
        "Pakistani 2100-calorie food basket includes: Wheat (atta) 300 g, Rice 60 g, Other Cereals 15 g, "
        "Pulses 30 g, Meat products 40 g, Dairy products 150 g, Fats/Oils 30 g, Sugar 50 g, Fruits and Vegetables 100 g. "
        "RDA highlights: Moderately active men (55 kg): 2550 kcal, 0.57 g/kg protein, 750 RE Vit A, 2.5 ug Vit D, "
        "20 mg Iron, 150 ug Iodine, 15 mg Zinc. Moderately active women childbearing age (46 kg): 2160 kcal, "
        "0.52 g/kg protein, 750 RE Vit A, 2.5 ug Vit D, 30 mg Iron, 150 ug Iodine, 20 mg Zinc "
        "(Pregnant: +350 kcal, +10 g protein, 40 mg Iron, 200 ug Iodine; Lactating: +350 kcal, +26 g protein, 1200 RE Vit A, 200 ug Iodine, 25 mg Zinc)."
    ),
    (
        "Analytical Methodology (Revised 2001, AOAC 1994): "
        "Energy determined by adiabatic bomb calorimeter; moisture by oven at 110 C; protein via Kjeltec autoanalyser; "
        "crude fat via Labconco Soxtec with petroleum ether; crude fibre via Tecator Fibertec; ash at 550-600 C; "
        "carbohydrates by difference. Ca, Fe, Zn via atomic absorption spectrophotometry; Iodine via spectrophotometric "
        "and ion selective electrode methods; Thiamin & Riboflavin via Turner 450 fluorometer; Niacin via Gallenkamp "
        "colorimeter; Vitamin C via 2,6-dichlorophenol-indophenol; Vitamin A & beta-carotene via HPLC; Cholesterol via GLC."
    ),
    (
        "Group A - Cereals & Cereal Products (per 100 g): "
        "Wheat whole grain flour (Atta): 357 kcal, 10.0 g protein, 1.2 g fat, 75.1 g carb, 1.0 g fibre, 4.5 mg iron, 2.9 mg Zn. "
        "Wheat flour refined (Maida): 350 kcal, 10.8 g protein, 1.4 g fat, 75.8 g carb, 2.6 mg iron. "
        "Suji: 370 kcal, 10.2 g protein, 2.0 g fat, 77.3 g carb. "
        "Nan: 369 kcal, 10.3 g protein, 1.7 g fat, 75.5 g carb. "
        "Chapati (table): 259 kcal, 8.8 g protein, 1.2 g fat, 57.0 g carb, 81 mg Ca, 5.6 mg iron. "
        "Parata: 364 kcal, 8.6 g protein, 21.4 g fat, 39.8 g carb, 4.6 mg iron. "
        "Puri: 293 kcal, 8.6 g protein, 9.1 g fat, 44.3 g carb. "
        "Double Roti: 263 kcal, 8.4 g protein, 1.3 g fat, 54.8 g carb. "
        "Rice polished raw (Chaval): 360 kcal, 6.7 g protein, 0.9 g fat, 79.5 g carb; Boiled: 163 kcal, 3.2 g protein, 28.8 g carb; Fried: 268 kcal, 12.4 g fat. "
        "Corn whole grain flour (Makai): 276 kcal, 9.6 g protein, 3.2 g fat, 70.0 g carb; Corn Bread: 203 kcal, 5.4 g protein, 38.8 g carb. "
        "Bajra (Pearl millet): 345 kcal, 10.5 g protein, 4.0 g fat, 69.0 g carb, 6.5 mg Zn. "
        "Oat whole grain flour (Jei): 354 kcal, 12.6 g protein, 5.9 g fat, 63.2 g carb, 9.5 g fibre, 4.2 mg iron. "
        "Barley flour (Jou): 339 kcal, 9.6 g protein, 2.5 g fat, 72.6 g carb, 5.3 g fibre."
    ),
    (
        "Group B - Legumes (per 100 g): "
        "Chickpea raw (Channa): 360 kcal, 20.5 g protein, 3.8 g fat, 60.7 g carb, 5.8 mg iron, 128 mg Ca; Cooked: 187 kcal, 12.4 g protein, 28.8 g carb. "
        "Lentil raw (Masur): 348 kcal, 24.8 g protein, 1.1 g fat, 59.7 g carb, 10.9 mg iron, 3.9 mg Zn; Cooked: 178 kcal, 11.2 g protein, 16.6 g carb. "
        "Mung bean raw: 337 kcal, 22.5 g protein, 1.4 g fat, 63.8 g carb, 6.1 mg iron; Cooked: 120 kcal, 9.2 g protein, 23.4 g carb. "
        "Mash bean raw: 363 kcal, 23.4 g protein, 1.5 g fat, 62.2 g carb; Cooked: 158 kcal, 10.6 g protein, 22.5 g carb. "
        "Soybean seed: 411 kcal, 36.0 g protein, 18.3 g fat, 28.9 g carb, 229 mg Ca, 7.6 mg iron, 4.9 mg Zn."
    ),
    (
        "Group C & D - Vegetables, Roots & Tubers (per 100 g): "
        "Spinach (Palak): 27 kcal, 2.1 g protein, 4.2 g carb, 76 mg Ca, 4.3 mg iron, 57 mg Vit C, 4991 mcg beta-carotene. "
        "Lady finger (Bhindi): 35 kcal, 2.1 g protein, 7.9 g carb, 74 mg Ca. "
        "Bitter gourd (Karela): 19 kcal, 64 mg Vit C. Mustard leaves (Sag Sarson): 55 kcal, 3.7 g protein, 172 mg Ca, 8.9 mg iron. "
        "Mint leaves (Podina): 38 kcal, 184 mg Ca, 9.0 mg iron. Tomato (Tamatar): 21 kcal, 23 mg Vit C. "
        "Carrots (Gajor): 37 kcal, 9.2 g carb, 8836 mcg beta-carotene, 2813 RE Vit A. "
        "Potato (Alu): 83 kcal, 1.9 g protein, 19.3 g carb, 15 mg Vit C. Onion (Piaz): 44 kcal, 9.8 g carb. Garlic (Lahsen): 121 kcal, 3.7 g protein, 25.7 g carb."
    ),
    (
        "Group E, F & G - Spices, Fruits, Nuts & Dry Fruits (per 100 g): "
        "Spices are rich in minerals per 100 g (e.g., Cumin/Zera: 336 kcal, 970 mg Ca, 431 mg Fe; Caraway/Ajvain: 377 kcal, 1147 mg Ca, 483 mg Fe). "
        "Fruits: Banana ripe (Kela): 96 kcal, 23.6 g carb; Dates dried (Khajur): 293 kcal, 77.3 g carb; Dates fresh: 131 kcal, 31.6 g carb; "
        "Guava whole (Amrud): 73 kcal, 217 mg Vit C; Mango ripe (Aam): 64 kcal, 37 mg Vit C, 1280 mcg beta-carotene; Kinno: 44 kcal, 25 mg Vit C. "
        "Nuts & Dry Fruits: Almond (Badam): 613 kcal, 18.3 g protein, 55.0 g fat, 263 mg Ca; Walnut (Akhrot): 654 kcal, 17.5 g protein, 63.4 g fat; "
        "Peanut (Mongphali): 552 kcal, 25.0 g protein, 44.1 g fat; Pistachio (Pista): 590 kcal, 22.5 g protein, 55.7 g fat; Sesame seed (Till): 580 kcal, 19.2 g protein, 51.6 g fat, 694 mg Ca, 16.9 mg Fe, 7.8 mg Zn."
    ),
    (
        "Group H, I, J, K, L & M - Dairy, Meat, Fish, Eggs, Fats/Oils, Sweets & Beverages (per 100 g): "
        "Milk buffalo whole: 105 kcal, 4.5 g protein, 7.8 g fat, 4.4 g carb, 173 mg Ca. Milk cow whole: 66 kcal, 3.3 g protein, 3.9 g fat, 4.6 g carb, 120 mg Ca. "
        "Curd (Dahi): 52 kcal, 2.9 g protein, 3.1 g fat; Lassi: 31 kcal; Paneer: 22.4 g protein, 26.7 g fat, 105 mg cholesterol. "
        "Beef: 244 kcal, 17.6 g protein, 18.6 g fat, 99 mg chol; Buffalo meat: 123 kcal, 19.0 g protein, 3.2 g fat, 46 mg chol; "
        "Chicken meat: 187 kcal, 18.8 g protein, 17.6 g fat, 70 mg chol; Goat meat: 164 kcal, 19.6 g protein, 11.2 g fat, 84 mg chol; Beef liver: 136 kcal, 19.1 g protein, 7.4 mg Fe, 354 mg chol. "
        "Fish (Roa): 101 kcal, 19.0 g protein, 2.2 g fat; Pomfret: 87 kcal, 18.9 g protein; Surmai: 103 kcal, 21.0 g protein. "
        "Chicken egg whole raw: 155 kcal, 12.2 g protein, 11.2 g fat, 425 mg chol; Boiled: 163 kcal, 12.8 g protein, 11.7 g fat, 424 mg chol. "
        "Ghee: 874 kcal, 99.1 g fat; Ghee (buffalo): 900 kcal, 99.5 g fat, 80 mg chol; Butter: 721 kcal, 80.6 g fat, 219 mg chol; Vegetable oils (Corn, Sunflower, Olive, Dalda): ~882-900 kcal, ~99.9-100 g fat, 0 mg chol. "
        "Sugar white: 390 kcal, 99.5 g carb; Gur: 310 kcal, 90.1 g carb; Honey: 310 kcal, 81.5 g carb; Barfi: 384 kcal; Jaleebi: 395 kcal; Halwa Sohen: 481 kcal."
    ),
    (
        "Weaning & Supplementary Food Mixes (Revised 2001): "
        "Kitchri (60 g rice, 30 g dal mung, 5 g fat/oil, iodized salt): per 100 g -> 300 kcal, 11.4 g protein, 5.2 g fat, 120 mg Ca, 500 mg P, 6 mg Fe. "
        "Rice Kheer (30 g rice, 120 ml milk, 5 g sugar): per 100 g -> 220 kcal, 5.2 g protein, 3.0 g fat, 150 mg Ca, 180 mg P, 3 mg Fe. "
        "Feerni (20 g suji, 120 ml milk, 5 g sugar): per 100 g -> 200 kcal, 5.2 g protein, 3.0 g fat, 150 mg Ca, 250 mg P, 3 mg Fe. "
        "Wheat Dalia (20 g dalia, 120 ml milk, 5 g sugar, 200 ml water): per 100 g -> 400 kcal, 8.4 g protein, 6.0 g fat, 300 mg Ca, 380 mg P, 2 mg Fe. "
        "Banana Kheer (80 g banana, 120 ml milk, 5 g sugar): per 100 g -> 200 kcal, 3.0 g protein, 2.8 g fat, 160 mg Ca, 140 mg P, 1.5 mg Fe. "
        "Supplementary Mixes (per 100 g): Recipe-1 (wheat flour, roasted channa, fat/oil, gur/sugar): 460 kcal, 10.4 g protein, 4 mg Fe; "
        "Recipe-2 (wheat flour, groundnuts, gur/sugar): 520 kcal, 13.8 g protein, 12.2 g fat, 3 mg Fe; "
        "Recipe-3 (dal channa, groundnut, gur/sugar): 610 kcal, 16.4 g protein, 15.8 g fat, 4 mg Fe; "
        "Recipe-4 (wheat flour, groundnut, dal mung, gur/sugar): 440 kcal, 14.1 g protein, 11.7 g fat, 3 mg Fe."
    ),
    (
        "Traditional Pakistani Dishes - Nutrient Composition per 100 g (Revised 2001): "
        "1. Chapati: 282 kcal, 9.7 g protein, 2.0 g fat, 54.7 g carb, 1.0 g fibre, 0.5 mg Ca, 0.2 mg Fe, 0.9 mg Vit C. "
        "2. Daal Masoor Curry: 96 kcal, 5.2 g protein, 2.5 g fat, 12.6 g carb, 1.0 g fibre, 0.8 mg Ca, 1.1 mg Fe, 3.0 mg Vit C. "
        "3. Alu Ghosht: 120 kcal, 7.0 g protein, 4.0 g fat, 13.0 g carb, 2.0 g fibre, 1.1 mg Ca, 0.5 mg Fe, 1.4 mg Vit C. "
        "4. Kalool (Kidney Bean Curry): 162 kcal, 11.7 g protein, 1.5 g fat, 24.3 g carb, 2.5 g fibre, 1.0 mg Ca, 0.8 mg Fe, 2.1 mg Vit C. "
        "5. Kofta (Meat balls): 152 kcal, 13.5 g protein, 4.0 g fat, 14.5 g carb, 1.1 mg Ca, 1.0 mg Fe, 0.3 mg Vit C. "
        "6. Pulao Ghosht: 179 kcal, 11.0 g protein, 6.0 g fat, 18.9 g carb, 1.1 g fibre, 1.0 mg Ca, 0.3 mg Fe. "
        "7. Shami Kabab: 137 kcal, 10.2 g protein, 3.0 g fat, 16.3 g carb, 1.0 mg Ca, 0.9 mg Fe, 0.4 mg Vit C. "
        "8. Chapal Kabab: 134 kcal, 5.0 g protein, 6.5 g fat, 12.8 g carb, 1.5 g fibre, 0.3 mg Ca, 1.5 mg Fe, 0.2 mg Vit C. "
        "9. Chicken Curry: 167 kcal, 9.8 g protein, 8.5 g fat, 11.7 g carb, 3.0 mg Ca, 0.5 mg Fe."
    ),
    (
        "Traditional Pakistani Dishes (continued) - Nutrient Composition per 100 g (Revised 2001): "
        "10. Haleem: 156 kcal, 10.2 g protein, 2.0 g fat, 23.2 g carb, 1.0 g fibre, 31.0 mg Ca, 1.2 mg Fe, 8.6 mg Vit C. "
        "11. Machli (Fried Fish): 237 kcal, 23.7 g protein, 14.2 g fat, 1.8 g carb, 0.3 g fibre, 42.0 mg Ca, 1.5 mg Fe, 0.2 mg Vit C. "
        "12. Sajji (Roasted Meat): 157 kcal, 17.2 g protein, 6.6 g fat, 1.5 g carb, 15.0 mg Ca, 1.8 mg Fe. "
        "13. Biryani (Rice with Meat): 197 kcal, 9.1 g protein, 6.7 g fat, 23.8 g carb, 0.8 g fibre, 52.0 mg Ca, 0.9 mg Fe, 3.6 mg Vit C. "
        "14. Halwa Suji: 337 kcal, 2.9 g protein, 12.0 g fat, 52.1 g carb, 12.0 g fibre, 0.7 mg Ca, 0.1 mg Fe. "
        "15. Zarda (Sweet Rice): 246 kcal, 4.5 g protein, 4.0 g fat, 46.5 g carb, 0.5 g fibre, 0.4 mg Ca, 0.5 mg Fe, 0.3 mg Vit C. "
        "16. Kheer (Rice Pudding): 125 kcal, 3.6 g protein, 2.7 g fat, 18.2 g carb, 0.2 g fibre, 137 mg Ca, 0.2 mg Fe, 1.7 mg Vit C. "
        "17. Halwa Gajjar: 410 kcal, 5.1 g protein, 24.2 g fat, 42.0 g carb, 2.1 g fibre, 150 mg Ca, 1.1 mg Fe, 2.0 mg Vit C."
    ),
]


class RAGState:
    embedder: Optional[SentenceTransformer] = None
    index: Optional[faiss.IndexFlatIP] = None
    chunks: List[str] = []
    source_mode: str = "fallback"


state = RAGState()


def clean_text(text: str) -> str:
    text = re.sub(r"\s+", " ", text or "").strip()
    return text


def chunk_text(text: str, chunk_size: int = 750, overlap: int = 120) -> List[str]:
    text = clean_text(text)
    if not text:
        return []
    chunks: List[str] = []
    start = 0
    step = max(1, chunk_size - overlap)
    while start < len(text):
        piece = text[start : start + chunk_size].strip()
        if piece:
            chunks.append(piece)
        start += step
    return chunks


def load_corpus_chunks() -> tuple[List[str], str]:
    pdf_path = os.getenv("PDF_PATH", DEFAULT_PDF_FILENAME)
    extracted: List[str] = []
    if os.path.exists(pdf_path):
        try:
            reader = PdfReader(pdf_path)
            for page_idx, page in enumerate(reader.pages, start=1):
                page_text = clean_text(page.extract_text() or "")
                if len(page_text) > 30:
                    for piece in chunk_text(f"[Page {page_idx}] {page_text}"):
                        extracted.append(piece)
        except Exception:
            extracted = []

    if extracted:
        # Combine extracted PDF text with structured reference chunks for high retrieval accuracy
        return extracted + FALLBACK_KB_CHUNKS, f"pdf+structured ({pdf_path})"
    return FALLBACK_KB_CHUNKS, "embedded_2001_fcts_digest"


def build_embeddings_on_startup() -> None:
    chunks, mode = load_corpus_chunks()
    embedder = SentenceTransformer(EMBEDDING_MODEL_NAME)
    vectors = embedder.encode(
        chunks,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=False,
    ).astype(np.float32)

    dim = vectors.shape[1]
    index = faiss.IndexFlatIP(dim)
    index.add(vectors)

    state.embedder = embedder
    state.index = index
    state.chunks = chunks
    state.source_mode = mode


@asynccontextmanager
async def lifespan(app: FastAPI):
    build_embeddings_on_startup()
    yield


app = FastAPI(title="Pakistan Food Composition RAG (Groq + FAISS)", lifespan=lifespan)


class QuestionRequest(BaseModel):
    question: str
    top_k: int = 4


class AnswerResponse(BaseModel):
    answer: str
    sources: List[str]
    source_mode: str


def retrieve_context(question: str, top_k: int = 4) -> List[str]:
    if not state.embedder or not state.index or not state.chunks:
        build_embeddings_on_startup()
    k = max(1, min(top_k, len(state.chunks)))
    q_vec = state.embedder.encode(
        [question],
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=False,
    ).astype(np.float32)
    _, indices = state.index.search(q_vec, k)
    return [state.chunks[i] for i in indices[0] if 0 <= i < len(state.chunks)]


def get_groq_client() -> Groq:
    api_key = os.getenv("GROQ_API_KEY", "").strip()
    if not api_key:
        raise HTTPException(
            status_code=500,
            detail="GROQ_API_KEY environment variable is not set.",
        )
    return Groq(api_key=api_key)


@app.get("/health")
def health():
    return {
        "status": "ok",
        "chunks_indexed": len(state.chunks),
        "source_mode": state.source_mode,
        "embedding_model": EMBEDDING_MODEL_NAME,
        "llm_model": GROQ_MODEL_NAME,
    }


@app.post("/ask", response_model=AnswerResponse)
def ask_question(payload: QuestionRequest):
    question = payload.question.strip()
    if not question:
        raise HTTPException(status_code=400, detail="Question cannot be empty.")

    contexts = retrieve_context(question, top_k=payload.top_k)
    context_block = "\n\n---\n\n".join(
        f"Excerpt {idx + 1}: {c}" for idx, c in enumerate(contexts)
    )

    system_prompt = (
        "You are a nutrition and data assistant grounded in the 'Food Composition Table for "
        "Pakistan (Revised 2001)'. Answer strictly using the provided context excerpts. "
        "If a specific food, nutrient value, recipe, or statistic is not present in the excerpts, "
        "clearly state that it is not found in the retrieved Food Composition Table data rather than guessing. "
        "Specify units (e.g., per 100 g edible portion, Kcal, g, mg, mcg, RE, ppm) whenever available."
    )

    user_prompt = (
        f"Context from Food Composition Table for Pakistan (Revised 2001):\n{context_block}\n\n"
        f"Question: {question}"
    )

    client = get_groq_client()
    completion = client.chat.completions.create(
        model=GROQ_MODEL_NAME,
        temperature=0.1,
        max_tokens=900,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
    )

    answer_text = (completion.choices[0].message.content or "").strip()
    return AnswerResponse(
        answer=answer_text,
        sources=contexts,
        source_mode=state.source_mode,
    )


@app.get("/", response_class=HTMLResponse)
def home():
    return """
    <!DOCTYPE html>
    <html lang="en">
    <head>
      <meta charset="UTF-8" />
      <meta name="viewport" content="width=device-width, initial-scale=1.0" />
      <title>Pakistan Food Composition RAG (Groq + FAISS)</title>
      <style>
        body { font-family: system-ui, -apple-system, sans-serif; max-width: 820px; margin: 40px auto; padding: 0 16px; line-height: 1.5; background: #f8fafc; color: #0f172a; }
        h1 { margin-bottom: 6px; }
        .sub { color: #475569; margin-bottom: 24px; font-size: 0.95rem; }
        textarea { width: 100%; height: 95px; padding: 12px; border-radius: 8px; border: 1px solid #cbd5e1; font-size: 1rem; box-sizing: border-box; }
        button { margin-top: 10px; padding: 10px 20px; border: none; border-radius: 8px; background: #0f766e; color: #fff; font-size: 1rem; cursor: pointer; }
        button:hover { background: #115e59; }
        .card { background: #fff; border: 1px solid #e2e8f0; border-radius: 10px; padding: 18px; margin-top: 20px; white-space: pre-wrap; }
        .meta { font-size: 0.85rem; color: #64748b; margin-top: 12px; }
      </style>
    </head>
    <body>
      <h1>Pakistan Food Composition RAG</h1>
      <div class="sub">Powered by Groq, FAISS &amp; SentenceTransformers &mdash; Food Composition Table for Pakistan (Revised 2001)</div>
      <textarea id="q" placeholder="Ask about calories, protein, iron, vitamins, weaning mixes, or traditional dishes (e.g., 'Compare protein and energy per 100g of Chapati, Biryani, and Kheer')..."></textarea>
      <br />
      <button id="btn" onclick="ask()">Ask Question</button>
      <div id="out" class="card" style="display:none;"></div>
      <div id="src" class="meta"></div>
      <script>
        async function ask() {
          const q = document.getElementById("q").value.trim();
          if (!q) return;
          const btn = document.getElementById("btn");
          const out = document.getElementById("out");
          const src = document.getElementById("src");
          btn.disabled = true;
          btn.textContent = "Retrieving & Generating...";
          out.style.display = "block";
          out.textContent = "Thinking...";
          src.textContent = "";
          try {
            const res = await fetch("/ask", {
              method: "POST",
              headers: { "Content-Type": "application/json" },
              body: JSON.stringify({ question: q, top_k: 4 })
            });
            const data = await res.json();
            if (!res.ok) {
              out.textContent = "Error: " + (data.detail || res.statusText);
            } else {
              out.textContent = data.answer;
              src.textContent = "Source mode: " + data.source_mode + " | Chunks retrieved: " + data.sources.length;
            }
          } catch (err) {
            out.textContent = "Request failed: " + err;
          } finally {
            btn.disabled = false;
            btn.textContent = "Ask Question";
          }
        }
      </script>
    </body>
    </html>
    """


if __name__ == "__main__":
    import uvicorn

    port = int(os.getenv("PORT", "10000"))
    uvicorn.run("app:app", host="0.0.0.0", port=port, reload=False)
