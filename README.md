# RAG Document Chatbot 🤖📄

Upload a PDF or TXT document and ask questions about it in plain English. Answers are grounded in your document and come with the source passages they were drawn from.

**Live demo:** https://rag-document-chatbot-production-4e48.up.railway.app
**Inference service (companion repo):** https://github.com/kumarvijay35/rag-inference-service

## 🏗️ Architecture

This is a two-service system. This repo is the user-facing Django web service; all AI work runs in a separate FastAPI inference service.

```
Browser ──▶ Django web service (this repo) ──httpx + shared-secret header──▶ FastAPI inference service
            auth, uploads, text extraction,                                  chunking, embeddings,
            chat sessions, history                                           ChromaDB search, Groq LLM
```

- **Django (this repo):** JWT authentication, document upload and text extraction (pypdf), chat sessions and history, frontend.
- **FastAPI ([rag-inference-service](https://github.com/kumarvijay35/rag-inference-service)):** chunking, HuggingFace embeddings, ChromaDB vector search filtered to the user's selected documents, and answer generation with Groq LLaMA 3.3.
- All calls to the inference service go through one module, `chatbot/inference_client.py`, authenticated with a shared-secret header.

**Why two services?** Embedding models and LLM calls are slow and memory-heavy. Keeping them out of Django keeps the web tier light and lets each service be deployed and scaled separately.

## ✨ Features

- Register and log in (JWT)
- Upload PDF or TXT documents
- Select one or more documents and start a chat session
- Answers use only content from your documents, with source references
- Each user only ever searches their own documents
- Chat history saved per session

## 🛠️ Tech Stack

| Layer             | Technology                                          |
| ----------------- | --------------------------------------------------- |
| Web service       | Django 5.2, Django REST Framework, SimpleJWT         |
| Inference service | FastAPI, Pydantic v2, httpx (separate repo)         |
| Embeddings        | HuggingFace all-MiniLM-L6-v2 (self-hosted, free)    |
| Vector database   | ChromaDB with per-user metadata filtering           |
| LLM               | Groq API — Llama 3.3 70B                            |
| Database          | PostgreSQL (production), SQLite (local)             |
| Frontend          | HTML, CSS, Vanilla JavaScript                       |
| Deployment        | Railway                                             |

## 📡 API Endpoints

All endpoints are under `/api/`.

| Method | Endpoint                    | Description                          |
| ------ | --------------------------- | ------------------------------------ |
| POST   | `/api/auth/register/`       | Create an account                    |
| POST   | `/api/auth/login/`          | Log in and get JWT tokens            |
| POST   | `/api/upload/`              | Upload and index a document          |
| GET    | `/api/documents/`           | List your documents                  |
| DELETE | `/api/documents/<id>/`      | Delete a document                    |
| POST   | `/api/sessions/`            | Start a chat session with documents  |
| GET    | `/api/sessions/list/`       | List your chat sessions              |
| POST   | `/api/ask/`                 | Ask a question in a session          |
| GET    | `/api/history/<session_id>/`| Get a session's chat history         |

## 🔧 Run Locally

You need both services running. Start the [inference service](https://github.com/kumarvijay35/rag-inference-service) first (port 8001), then:

```bash
git clone https://github.com/kumarvijay35/rag-document-chatbot.git
cd rag-document-chatbot
python -m venv venv
venv\Scripts\activate        # Mac/Linux: source venv/bin/activate
pip install -r requirements.txt
```

Create a `.env` file:

```
DJANGO_SECRET_KEY=any-long-random-string
INFERENCE_SERVICE_URL=http://localhost:8001
INFERENCE_INTERNAL_API_KEY=same-secret-as-the-inference-service
```

```bash
python manage.py migrate
python manage.py runserver
```

Open `http://127.0.0.1:8000`.

## 📁 Project Structure

```
rag-document-chatbot/
├── chatbot/
│   ├── models.py             # Document, ChatSession, ChatMessage
│   ├── views.py              # REST API endpoints
│   ├── inference_client.py   # The only place Django calls the inference service
│   ├── text_extraction.py    # PDF/TXT text extraction
│   └── urls.py
├── core/                     # Django settings and root URLs
├── templates/index.html      # Frontend
└── requirements.txt
```
