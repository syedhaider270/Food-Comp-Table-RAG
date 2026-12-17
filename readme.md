# Pakistan Food Composition RAG (Groq + FAISS + Render + Google Colab)

A free-tier Retrieval-Augmented Generation (RAG) application built with **FastAPI**, **FAISS**, **SentenceTransformers**, and the **Groq API**, grounded in the **Food Composition Table for Pakistan (Revised 2001)**. Embeddings are generated automatically in memory on application startup.

## Project Structure (3 Files Only)
- `app.py` — FastAPI server, startup embedding + FAISS index builder, Groq LLM query handler, and web UI.
- `requirements.txt` — Python dependencies.
- `README.md` — Setup and deployment guide.

## 1. Get a Free Groq API Key
1. Sign up at [Groq Console](https://console.groq.com/) and create a `GROQ_API_KEY`.

## 2. Upload to GitHub via UI
1. Create a new repository on GitHub.
2. Click **Add file → Upload files** and upload `app.py`, `requirements.txt`, and `README.md`.
3. Commit the files to your main branch.

## 3. Deploy Free on Render
1. Go to [Render Dashboard](https://dashboard.render.com/) and click **New → Web Service**.
2. Connect your GitHub repository.
3. Configure the service:
   - **Runtime:** Python 3
   - **Instance Type:** Free
   - **Build Command:** `pip install -r requirements.txt`
   - **Start Command:** `uvicorn app:app --host 0.0.0.0 --port $PORT`
4. Under **Environment Variables**, add:
   - Key: `GROQ_API_KEY`
   - Value: `<your_groq_api_key>`
5. Click **Create Web Service**. Embeddings build automatically on startup. *(Note: Render free web services spin down after 15 minutes of inactivity and wake up on the next request.)*

## 4. Run Free in Google Colab
Run this in a Colab cell:

```python
!pip install -q fastapi uvicorn groq faiss-cpu sentence-transformers numpy pypdf python-multipart nest-asyncio pyngrok

import os, threading, time, urllib.request
os.environ["GROQ_API_KEY"] = "YOUR_GROQ_API_KEY"
os.environ["PORT"] = "8000"

import uvicorn
from app import app

threading.Thread(target=lambda: uvicorn.run(app, host="0.0.0.0", port=8000, log_level="warning"), daemon=True).start()
time.sleep(5)
print(urllib.request.urlopen("[http://127.0.0.1:8000/health](http://127.0.0.1:8000/health)").read().decode())
