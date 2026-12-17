# Pakistan Food Composition Table (2001) — RAG App

A free-to-run Retrieval-Augmented Generation (RAG) application built with **Python**, **FastAPI**, **FAISS**, **SentenceTransformers**, and the **Groq API** using `Book_Food_Composition_Table_for_Pakistan_.pdf` (*Food Composition Table for Pakistan, Revised 2001*).

Embeddings and the in-memory **FAISS** index are generated automatically **on startup**—no external vector database required.

## Project Files
- `app.py` — FastAPI server, startup PDF parser + FAISS indexer, Groq RAG endpoint (`/ask`), health check (`/health`), and simple web UI (`/`).
- `requirements.txt` — Python dependencies for Google Colab and Render.
- `README.md` — Setup and deployment guide.

*(Make sure `Book_Food_Composition_Table_for_Pakistan_.pdf` is placed alongside `app.py` in your repository or Colab working directory.)*

---

## Step-by-Step: Upload via GitHub UI & Deploy Free on Render

### 1. Upload Files to GitHub via Web UI
1. Go to [GitHub](https://github.com) and create a **New repository** (public or private).
2. Click **Add file → Upload files**.
3. Upload:
   - `app.py`
   - `requirements.txt`
   - `README.md`
   - `Book_Food_Composition_Table_for_Pakistan_.pdf`
4. Click **Commit changes**.

### 2. Deploy Free on Render
1. Get a free API key from [Groq Console](https://console.groq.com/).
2. Sign in to [Render](https://render.com) and click **New → Web Service**.
3. Connect your GitHub repository.
4. Configure the service:
   - **Runtime:** `Python 3`
   - **Build Command:** `pip install -r requirements.txt`
   - **Start Command:** `uvicorn app:app --host 0.0.0.0 --port $PORT`
   - **Plan:** **Free**
5. Under **Environment Variables**, add:
   - `GROQ_API_KEY` = `your_groq_api_key_here`
   - Optional: `GROQ_MODEL` = `openai/gpt-oss-20b`
6. Click **Create Web Service**. On startup, Render downloads the embedding model, reads the PDF, builds the FAISS index, and serves the app.

> **Free Tier Note:** Render's free web service spins down after inactivity and has a 512 MB RAM limit. The first request after idle may take a few seconds while the service wakes and builds embeddings on startup.

---

## Run Free in Google Colab

```python
!pip install -q -r requirements.txt
import os
os.environ["GROQ_API_KEY"] = "your_groq_api_key_here"

# Ensure Book_Food_Composition_Table_for_Pakistan_.pdf is uploaded to /content/
import subprocess, time
proc = subprocess.Popen(["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"])
time.sleep(8)

# Preview inside Colab
from google.colab import output
output.serve_kernel_port_as_iframe(8000, width="100%", height="650px")
