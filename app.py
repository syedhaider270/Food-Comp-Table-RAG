
import os
import io
import shutil
import tempfile
from pathlib import Path

import gradio as gr
import faiss
import fitz
import numpy as np
import pandas as pd
import pytesseract

from PIL import Image, ImageOps
from docx import Document
from fastembed import TextEmbedding
from groq import Groq


# =========================================================
# CONFIGURATION
# =========================================================

APP_TITLE = "Pakistani Food Composition RAG Assistant"

GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
GROQ_MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")

EMBEDDING_MODEL = os.getenv(
    "EMBEDDING_MODEL",
    "BAAI/bge-small-en-v1.5"
)

TOP_K = int(os.getenv("TOP_K", "5"))
MAX_UPLOAD_MB = int(os.getenv("MAX_UPLOAD_MB", "50"))

FOOD_TABLE_PATH = os.getenv("FOOD_TABLE_PATH", "")

# Global application state
embedding_model = None
faiss_index = None
document_chunks = []
indexed_filename = None


# =========================================================
# TESSERACT OCR CONFIGURATION
# =========================================================

def check_tesseract():
    """
    Detect the Tesseract OCR executable.
    """

    tesseract_path = shutil.which("tesseract")

    if not tesseract_path:
        raise RuntimeError(
            "Tesseract OCR is not installed or is not in PATH. "
            "Install tesseract-ocr before indexing scanned PDFs."
        )

    pytesseract.pytesseract.tesseract_cmd = tesseract_path

    try:
        version = pytesseract.get_tesseract_version()
        print("Tesseract detected:", tesseract_path)
        print("Tesseract version:", version)
    except Exception as exc:
        raise RuntimeError(
            f"Tesseract was found but could not be executed: {exc}"
        )


# =========================================================
# EMBEDDING MODEL
# =========================================================

def load_embedding_model():
    global embedding_model

    if embedding_model is None:
        embedding_model = TextEmbedding(
            model_name=EMBEDDING_MODEL
        )

    return embedding_model


def generate_embeddings(texts):
    model = load_embedding_model()

    vectors = list(model.embed(texts))

    return np.asarray(vectors, dtype="float32")


# =========================================================
# TEXT CHUNKING
# =========================================================

def chunk_text(text, chunk_size=1000, overlap=150):
    """
    Split extracted content into overlapping text chunks.
    """

    text = " ".join(text.split())

    if not text:
        return []

    chunks = []
    start = 0

    while start < len(text):
        end = start + chunk_size

        chunk = text[start:end].strip()

        if chunk:
            chunks.append(chunk)

        start += chunk_size - overlap

    return chunks


# =========================================================
# PDF EXTRACTION WITH OCR
# =========================================================

def extract_pdf(file_path):
    """
    Extract text from searchable PDFs.

    If a PDF page has little or no readable text,
    use Tesseract OCR to read the scanned page.
    """

    check_tesseract()

    extracted_pages = []

    pdf_document = fitz.open(file_path)

    try:
        for page_number, page in enumerate(pdf_document):

            # First attempt: normal PDF text extraction
            page_text = page.get_text("text").strip()

            # Second attempt: OCR for scanned/image-based pages
            if len(page_text) < 40:

                print(
                    f"Applying OCR to PDF page {page_number + 1}"
                )

                zoom = 300 / 72

                pixmap = page.get_pixmap(
                    matrix=fitz.Matrix(zoom, zoom),
                    alpha=False
                )

                image_bytes = pixmap.tobytes("png")

                image = Image.open(
                    io.BytesIO(image_bytes)
                )

                image = ImageOps.grayscale(image)

                page_text = pytesseract.image_to_string(
                    image,
                    lang="eng",
                    config="--psm 6"
                ).strip()

            if page_text:
                extracted_pages.append(
                    f"Page {page_number + 1}\n{page_text}"
                )

    finally:
        pdf_document.close()

    return "\n\n".join(extracted_pages)


# =========================================================
# EXCEL EXTRACTION
# =========================================================

def extract_excel(file_path):
    """
    Extract all worksheets from Excel files.
    """

    excel_file = pd.ExcelFile(file_path)

    extracted_text = []

    for sheet_name in excel_file.sheet_names:

        df = pd.read_excel(
            file_path,
            sheet_name=sheet_name
        )

        df = df.fillna("")

        extracted_text.append(
            f"Worksheet: {sheet_name}\n"
            + df.to_string(index=False)
        )

    return "\n\n".join(extracted_text)


# =========================================================
# CSV EXTRACTION
# =========================================================

def extract_csv(file_path):

    try:
        df = pd.read_csv(
            file_path,
            encoding="utf-8-sig"
        )
    except UnicodeDecodeError:
        df = pd.read_csv(
            file_path,
            encoding="latin-1"
        )

    df = df.fillna("")

    return df.to_string(index=False)


# =========================================================
# WORD DOCUMENT EXTRACTION
# =========================================================

def extract_docx(file_path):

    document = Document(file_path)

    paragraphs = [
        paragraph.text
        for paragraph in document.paragraphs
        if paragraph.text.strip()
    ]

    table_text = []

    for table in document.tables:

        for row in table.rows:

            row_values = [
                cell.text.strip()
                for cell in row.cells
            ]

            table_text.append(
                " | ".join(row_values)
            )

    return "\n".join(paragraphs + table_text)


# =========================================================
# TXT EXTRACTION
# =========================================================

def extract_txt(file_path):

    try:
        with open(
            file_path,
            "r",
            encoding="utf-8"
        ) as file:
            return file.read()

    except UnicodeDecodeError:
        with open(
            file_path,
            "r",
            encoding="latin-1"
        ) as file:
            return file.read()


# =========================================================
# FILE PROCESSING
# =========================================================

def extract_file_content(file_path):

    extension = Path(file_path).suffix.lower()

    if extension == ".pdf":
        return extract_pdf(file_path)

    elif extension in [".xlsx", ".xls"]:
        return extract_excel(file_path)

    elif extension == ".csv":
        return extract_csv(file_path)

    elif extension == ".docx":
        return extract_docx(file_path)

    elif extension == ".txt":
        return extract_txt(file_path)

    else:
        raise ValueError(
            f"Unsupported file format: {extension}"
        )


# =========================================================
# FAISS INDEXING
# =========================================================

def index_document(file_path):

    global faiss_index
    global document_chunks
    global indexed_filename

    if not file_path:
        raise ValueError("Please upload a dataset first.")

    file_size_mb = os.path.getsize(file_path) / (
        1024 * 1024
    )

    if file_size_mb > MAX_UPLOAD_MB:
        raise ValueError(
            f"File exceeds the {MAX_UPLOAD_MB} MB upload limit."
        )

    extracted_text = extract_file_content(file_path)

    if not extracted_text.strip():
        raise ValueError(
            "No readable text or table data was found. "
            "Check the PDF quality or try a searchable PDF."
        )

    chunks = chunk_text(extracted_text)

    if not chunks:
        raise ValueError("No usable text chunks were generated.")

    embeddings = generate_embeddings(chunks)

    # Normalize vectors for cosine similarity
    faiss.normalize_L2(embeddings)

    dimension = embeddings.shape[1]

    index = faiss.IndexFlatIP(dimension)

    index.add(embeddings)

    # Update global state only after successful indexing
    faiss_index = index
    document_chunks = chunks
    indexed_filename = os.path.basename(file_path)

    return (
        f"Indexing completed successfully!\n\n"
        f"Dataset: {indexed_filename}\n"
        f"Total chunks: {len(chunks)}\n"
        f"Embedding dimensions: {dimension}\n"
        f"Vector database: FAISS CPU"
    )


# =========================================================
# RETRIEVAL
# =========================================================

def retrieve_relevant_chunks(question):

    if faiss_index is None:
        raise ValueError(
            "Please upload and index your food composition dataset first."
        )

    query_embedding = generate_embeddings([question])

    faiss.normalize_L2(query_embedding)

    scores, indices = faiss_index.search(
        query_embedding,
        min(TOP_K, len(document_chunks))
    )

    retrieved_chunks = []

    for score, index in zip(scores[0], indices[0]):

        if index < 0:
            continue

        retrieved_chunks.append(
            {
                "text": document_chunks[index],
                "score": float(score)
            }
        )

    return retrieved_chunks


# =========================================================
# GROQ RESPONSE GENERATION
# =========================================================

def generate_answer(question, retrieved_chunks):

    if not GROQ_API_KEY:
        raise ValueError(
            "GROQ_API_KEY is missing. Configure it in your environment variables."
        )

    client = Groq(api_key=GROQ_API_KEY)

    context = "\n\n".join(
        [
            item["text"]
            for item in retrieved_chunks
        ]
    )

    system_prompt = """
You are a Pakistani Food Composition Table Assistant.

Your task is to answer questions using ONLY the
retrieved dataset context provided to you.

Instructions:

1. Use the retrieved context as your primary source.
2. Do not invent nutritional values.
3. If the requested information is not available,
   clearly say that it was not found in the uploaded dataset.
4. Preserve units such as grams, milligrams,
   kilocalories and percentages.
5. Present nutritional information in tables when appropriate.
6. Clearly distinguish between values per 100 g
   and values per serving.
7. Do not assume that missing values are zero.
8. Provide concise and factual responses.
"""

    user_prompt = f"""
DATASET CONTEXT:

{context}

USER QUESTION:

{question}

Answer using the dataset context only.
"""

    response = client.chat.completions.create(
        model=GROQ_MODEL,
        messages=[
            {
                "role": "system",
                "content": system_prompt
            },
            {
                "role": "user",
                "content": user_prompt
            }
        ],
        temperature=0.1
    )

    return response.choices[0].message.content


# =========================================================
# CHAT FUNCTION
# =========================================================

def chat_with_dataset(message, history):

    if not message or not message.strip():
        return "Please enter a question."

    try:

        retrieved_chunks = retrieve_relevant_chunks(
            message.strip()
        )

        answer = generate_answer(
            message.strip(),
            retrieved_chunks
        )

        return answer

    except Exception as exc:

        return f"Error: {str(exc)}"


# =========================================================
# STARTUP DATASET INDEXING
# =========================================================

def startup_index():

    if not FOOD_TABLE_PATH:
        print(
            "No startup dataset configured. "
            "Upload a dataset through the Gradio interface."
        )
        return

    if not os.path.exists(FOOD_TABLE_PATH):
        print(
            f"Startup dataset not found: {FOOD_TABLE_PATH}"
        )
        return

    try:

        print("Indexing startup dataset...")

        result = index_document(
            FOOD_TABLE_PATH
        )

        print(result)

    except Exception as exc:

        print(
            f"Startup indexing failed: {exc}"
        )


# =========================================================
# GRADIO INTERFACE
# =========================================================

with gr.Blocks(
    title=APP_TITLE,
    theme=gr.themes.Soft()
) as demo:

    gr.Markdown(
        f"""
        # 🍎 {APP_TITLE}

        Ask questions about nutritional composition
        using your uploaded Pakistani Food Composition Table.

        **Powered by:** FAISS CPU | FastEmbed | Groq | Tesseract OCR
        """
    )

    with gr.Tab("Upload & Index Dataset"):

        gr.Markdown(
            """
            Upload your food composition dataset.

            Supported formats: PDF, XLSX, XLS, CSV, DOCX and TXT.

            Scanned PDFs are processed using OCR.
            """
        )

        file_upload = gr.File(
            label="Upload Food Composition Dataset",
            type="filepath",
            file_types=[
                ".pdf",
                ".xlsx",
                ".xls",
                ".csv",
                ".docx",
                ".txt"
            ]
        )

        index_button = gr.Button(
            "Process & Index Dataset",
            variant="primary"
        )

        indexing_status = gr.Textbox(
            label="Indexing Status",
            lines=7,
            interactive=False
        )

        index_button.click(
            fn=index_document,
            inputs=file_upload,
            outputs=indexing_status
        )

    with gr.Tab("Ask Questions"):

        chatbot = gr.Chatbot(
            label="Food Composition Assistant",
            height=450
        )

        question = gr.Textbox(
            label="Enter your question",
            placeholder=(
                "Example: What is the protein content "
                "of 100 g of wheat?"
            ),
            lines=2
        )

        with gr.Row():

            submit_button = gr.Button(
                "Ask",
                variant="primary"
            )

            clear_button = gr.Button(
                "Clear Chat"
            )

        def respond(message, history):

            answer = chat_with_dataset(
                message,
                history
            )

            updated_history = history + [
                {
                    "role": "user",
                    "content": message
                },
                {
                    "role": "assistant",
                    "content": answer
                }
            ]

            return updated_history, ""

        submit_button.click(
            fn=respond,
            inputs=[question, chatbot],
            outputs=[chatbot, question]
        )

        question.submit(
            fn=respond,
            inputs=[question, chatbot],
            outputs=[chatbot, question]
        )

        clear_button.click(
            fn=lambda: ([], ""),
            outputs=[chatbot, question]
        )

    gr.Markdown(
        """
        ---
        **Note:** Answers depend on the dataset currently indexed.
        Upload and index your dataset before asking questions.
        """
    )


# =========================================================
# APPLICATION ENTRY POINT
# =========================================================

if __name__ == "__main__":

    try:
        check_tesseract()
    except Exception as exc:
        print(f"OCR availability warning: {exc}")
        print(
            "Searchable PDFs and other supported formats "
            "may still work. Scanned PDF OCR requires Tesseract."
        )

    startup_index()

    demo.launch(
        server_name="0.0.0.0",
        server_port=int(os.getenv("PORT", "7860")),
        share=os.getenv("GRADIO_SHARE", "false").lower() == "true"
    )
