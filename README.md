# AI Resume Screening System (SmartMatchAI)

A full-stack, RAG-based (Retrieval-Augmented Generation) AI Resume Screening and Job Matching platform built with **Django**, **FAISS**, **Sentence Transformers**, and **Groq LLM**. Aligned with **UN Sustainable Development Goal 8 (Decent Work & Economic Growth)**, the application supports both candidate-to-job TF-IDF matching and evidence-grounded AI candidate screening for recruiters.

---

## Key Features

- **RAG-Based Candidate Screening**
  - Upload single or multiple PDF resumes (up to 16 MB each) via drag-and-drop.
  - Extracts text with **PyMuPDF**, explicitly detecting digital, empty, and scanned (image-only) PDFs.
  - Splits resume text into overlapping word-based chunks (`200` words, `40`-word overlap) and embeds them using **Sentence Transformers** (`all-MiniLM-L6-v2`).
  - Stores L2-normalized 384-dimensional vectors in a persistent **FAISS** `IndexFlatIP` index for fast cosine-similarity retrieval.
  - Evaluates top matching candidates with **Groq** (`llama-3.3-70b-versatile`) using strictly the retrieved resume excerpts as evidence—preventing hallucinated qualifications and producing a structured 6-section Markdown report with a recruiter disclaimer.
- **Job Seeker & Employer Dashboards**
  - **Job Seeker View**: Upload a resume, inspect/edit parsed profile details (name, email, phone, skills, experience), and view TF-IDF job recommendations with matched and missing skills.
  - **Employer View**: Post new job openings and view ranked candidate matches per job.
  - **RAG Screening View**: Monitor FAISS index status, batch-upload PDF resumes, paste a job description, configure retrieval `top_k`, and inspect AI evaluations alongside retrieved source excerpts.

---

## Tech Stack

| Layer | Technology |
| --- | --- |
| **Web Framework** | Django (`>=6.1.2`) |
| **Database** | SQLite (`database/jobs.db`) |
| **PDF Extraction** | PyMuPDF (`pymupdf>=1.28.0`) |
| **Embeddings** | Sentence Transformers (`all-MiniLM-L6-v2`) |
| **Vector Store** | FAISS (`faiss-cpu`, `IndexFlatIP`) |
| **LLM Inference** | Groq API (`llama-3.3-70b-versatile`) |
| **Legacy NLP Matcher** | `scikit-learn` TF-IDF + Cosine Similarity (with pure-Python fallback) |
| **Frontend** | HTML5, CSS3, Vanilla JavaScript (SPA in `templates/index.html`) |

---

## Project Structure

```text
├── config/                         # Django project configuration (settings, urls, wsgi/asgi)
├── screening/                      # Main Django app
│   ├── management/commands/
│   │   └── rebuild_faiss_index.py  # CLI command to rebuild the FAISS vector store
│   ├── services/
│   │   ├── pdf_extractor.py        # PyMuPDF text extraction & scanned PDF detection
│   │   ├── chunker.py              # Overlapping word-based text chunker
│   │   ├── embedder.py             # L2-normalized SentenceTransformer embeddings
│   │   ├── vector_store.py         # Persistent FAISS IndexFlatIP + metadata wrapper
│   │   ├── llm_service.py          # Groq API prompt & structured evaluation generator
│   │   └── rag_pipeline.py         # End-to-end indexing and RAG screening orchestration
│   ├── models.py                   # Job, Candidate, ResumeFile, ScreeningSession, CandidateEvaluation
│   ├── urls.py                     # API and SPA routes
│   └── views.py                    # JSON API endpoints and SPA view
├── models/                         # Legacy NLP resume parser & TF-IDF job matcher
├── templates/index.html            # Multi-tab frontend SPA (Job Seeker, Employer, RAG Screening)
├── static/style.css                # Application styles
├── database/                       # SQLite database directory (jobs.db)
├── uploads/                        # Uploaded resume PDFs (MEDIA_ROOT)
├── manage.py                       # Django management entrypoint
├── requirements.txt                # Python dependencies
└── .env.example                    # Environment variable template
```

---

## Getting Started

### 1. Clone the Repository

```bash
git clone https://github.com/YugandranD/AI-Resume-Screening-System.git
cd AI-Resume-Screening-System
```

### 2. Create and Activate a Virtual Environment

```bash
python -m venv venv
# Windows
venv\Scripts\activate
# macOS / Linux
source venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure Environment Variables

Copy `.env.example` to `.env` and fill in your credentials:

```bash
cp .env.example .env
```

```env
GROQ_API_KEY=your_groq_api_key_here
GROQ_MODEL=llama-3.3-70b-versatile

DJANGO_SECRET_KEY=change-this-to-a-long-random-secret-key
DEBUG=True
ALLOWED_HOSTS=localhost,127.0.0.1

EMBEDDING_MODEL=all-MiniLM-L6-v2
```

### 5. Apply Database Migrations

```bash
python manage.py makemigrations screening
python manage.py migrate
```

### 6. Run the Development Server

```bash
python manage.py runserver
```

Open `http://127.0.0.1:8000/` in your browser.

---

## Rebuilding the FAISS Index

If you need to re-index stored resumes from the database:

```bash
# Index only un-indexed resume files
python manage.py rebuild_faiss_index

# Clear the existing index and re-index all resume files
python manage.py rebuild_faiss_index --force
```

---

## API Endpoints

| Method | Endpoint | Description |
| --- | --- | --- |
| `GET` | `/` | Renders the main SPA (`templates/index.html`) |
| `GET` | `/api/jobs/` | List all job openings |
| `POST` | `/api/jobs/` | Create a new job opening |
| `GET` | `/api/jobs/<job_id>/matches/` | Get TF-IDF candidate matches for a specific job |
| `GET` | `/api/candidates/` | List all candidates |
| `POST` | `/api/match/` | Recalculate TF-IDF job recommendations for a candidate profile |
| `POST` | `/api/upload/` | Upload one or more PDF resumes, parse profile, and index into FAISS |
| `POST` | `/api/screen/` | Run the RAG pipeline against a job description and return AI evaluations |
| `GET` | `/api/index-status/` | Return FAISS vector count and indexed file count |
| `POST` | `/api/rebuild-index/` | Trigger a FAISS index rebuild |

---

## Disclaimer

AI-generated candidate evaluations and similarity scores are intended solely to assist human recruiters—not replace human judgment. Always review source resume excerpts and make final hiring decisions manually.
