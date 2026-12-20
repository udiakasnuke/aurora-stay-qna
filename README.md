# AuroraStay Policy Assistant (RAG POC)

Internal POC: hotel staff ask policy questions and get answers grounded in four AuroraStay policy PDFs, with the supporting excerpts.

## Structure
- `backend/`: Flask API (`app.py`, `rag_utils.py`), FAISS index (`faiss_index/index.faiss`, `faiss_index/index.pkl`), `requirements.txt`, `Dockerfile` (port 7860)
- `frontend/`: Streamlit UI (`app.py`), `requirements.txt`, `Dockerfile` (port 8501)

## Run in GitHub Codespaces
1. Add Codespace secrets `OPENAI_API_KEY` and `OPENAI_API_BASE`.
2. Backend (first terminal):
   ```bash
   cd backend
   docker build -t aurora-backend .
   docker run -p 7860:7860 -e OPENAI_API_KEY=$OPENAI_API_KEY -e OPENAI_API_BASE=$OPENAI_API_BASE aurora-backend
   ```
   Wait until Gunicorn reports it is listening on port 7860.
3. Frontend (second terminal):
   ```bash
   cd frontend
   docker build -t aurora-frontend .
   docker run --network host aurora-frontend
   ```
4. In the Ports tab, set ports 7860 and 8501 to **Public** and open the 8501 forwarded address.

## API
- `POST /v1/relevant_chunks` with `{"query": "...", "k": 3}`
- `POST /v1/answer_with_relevant_chunks` with `{"query": "...", "k": 3, "model_name": "gpt-4o-mini", "temperature": 0, "top_p": 1, "max_tokens": 512}`
- `POST /v1/answer` (same body), returns only the answer
