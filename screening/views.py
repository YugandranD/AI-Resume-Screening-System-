"""
views.py — Django views for the RAG-based resume screening system.

All API endpoints return JSON.  The main page renders the full-stack SPA
(index.html), which communicates with these endpoints via fetch().

Endpoints:
  GET  /                              → Main SPA page
  GET  /api/jobs/                     → List all jobs
  POST /api/jobs/                     → Create a new job
  GET  /api/candidates/               → List all candidates
  GET  /api/jobs/<id>/matches/        → TF-IDF matches for a job (legacy)
  POST /api/upload/                   → Upload + index one or more resumes
  POST /api/screen/                   → Run RAG screening for a job description
  GET  /api/index-status/             → FAISS index statistics
  POST /api/rebuild-index/            → Rebuild FAISS index from all resumes
"""

import json
import logging
import os
from pathlib import Path

from django.conf import settings
from django.http import JsonResponse
from django.utils.decorators import method_decorator
from django.views import View
from django.views.decorators.csrf import csrf_exempt
from django.views.generic import TemplateView
from django.utils.text import get_valid_filename

from screening.models import Candidate, CandidateEvaluation, Job, ResumeFile, ScreeningSession
from models.job_matcher import get_job_recommendations  # preserve legacy matching

logger = logging.getLogger(__name__)

ALLOWED_EXTENSIONS = {"pdf"}
MAX_FILE_SIZE = 16 * 1024 * 1024  # 16 MB


# ── Helpers ──────────────────────────────────────────────────────────────────

def _allowed_file(filename: str) -> bool:
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


def _json_error(message: str, status: int = 400) -> JsonResponse:
    return JsonResponse({"success": False, "error": message}, status=status)


# ── Main SPA Page ─────────────────────────────────────────────────────────────

class IndexView(TemplateView):
    template_name = "index.html"


# ── Job Endpoints ─────────────────────────────────────────────────────────────

@method_decorator(csrf_exempt, name="dispatch")
class JobListView(View):
    """GET: list jobs.  POST: create job."""

    def get(self, request):
        jobs = list(
            Job.objects.all()
            .order_by("-id")
            .values("id", "title", "company", "description",
                    "skills_required", "experience_required", "location", "salary")
        )
        return JsonResponse(jobs, safe=False)

    def post(self, request):
        try:
            data = json.loads(request.body)
        except json.JSONDecodeError:
            return _json_error("Invalid JSON body.")

        title = (data.get("title") or "").strip()
        company = (data.get("company") or "").strip()
        if not title or not company:
            return _json_error("Missing required fields: title, company.")

        job = Job.objects.create(
            title=title,
            company=company,
            description=data.get("description", ""),
            skills_required=data.get("skills_required", ""),
            experience_required=int(data.get("experience_required", 0) or 0),
            location=data.get("location", ""),
            salary=data.get("salary", ""),
        )
        return JsonResponse({"success": True, "message": "Job added successfully!", "job_id": job.pk}, status=201)


# ── Candidate Endpoints ───────────────────────────────────────────────────────

class CandidateListView(View):
    def get(self, request):
        candidates = []
        for c in Candidate.objects.all().order_by("-id"):
            d = {
                "id": c.pk,
                "name": c.name,
                "email": c.email,
                "phone": c.phone,
                "experience_years": c.experience_years,
                "skills_list": c.skills_list,
            }
            candidates.append(d)
        return JsonResponse(candidates, safe=False)


class JobMatchView(View):
    """Legacy TF-IDF matching — preserved from the original Flask app."""

    def get(self, request, job_id: int):
        try:
            job = Job.objects.get(pk=job_id)
        except Job.DoesNotExist:
            return _json_error("Job not found.", status=404)

        job_dict = {
            "id": job.pk, "title": job.title, "company": job.company,
            "description": job.description, "skills_required": job.skills_required,
            "experience_required": job.experience_required,
            "location": job.location, "salary": job.salary,
        }

        matches = []
        for cand in Candidate.objects.all():
            profile = {
                "resume_text": cand.resume_text or "",
                "skills_list": cand.skills_list,
                "experience_years": cand.experience_years,
            }
            try:
                recs = get_job_recommendations(profile, [job_dict])
                if recs:
                    rec = recs[0]
                    matches.append({
                        "id": cand.pk,
                        "name": cand.name,
                        "email": cand.email,
                        "phone": cand.phone,
                        "experience_years": cand.experience_years,
                        "skills_list": cand.skills_list,
                        "match_percentage": rec["match_percentage"],
                        "matched_skills": rec["matched_skills"],
                        "missing_skills": rec["missing_skills"],
                        "career_alignment": rec["career_alignment"],
                    })
            except Exception as exc:
                logger.warning("Legacy match error for candidate %d: %s", cand.pk, exc)

        matches.sort(key=lambda x: x.get("match_percentage", 0), reverse=True)
        return JsonResponse({"job": job_dict, "matches": matches})


# ── Resume Upload Endpoint ────────────────────────────────────────────────────

@method_decorator(csrf_exempt, name="dispatch")
class UploadResumeView(View):
    """
    Accepts one or more PDF resumes via multipart/form-data.
    For each file:
      1. Validates extension and size.
      2. Saves to MEDIA_ROOT.
      3. Parses candidate info using the legacy resume_parser.
      4. Creates / updates Candidate and ResumeFile records.
      5. Triggers FAISS indexing asynchronously (in-process for simplicity).
    """

    def post(self, request):
        files = request.FILES.getlist("resume")
        if not files:
            files = [request.FILES.get("resume")] if "resume" in request.FILES else []
        if not files or files[0] is None:
            return _json_error("No files provided. Send files under the 'resume' field.")

        results = []
        media_root = Path(settings.MEDIA_ROOT)
        media_root.mkdir(parents=True, exist_ok=True)

        for uploaded_file in files:
            original_name = uploaded_file.name or "resume.pdf"

            if not _allowed_file(original_name):
                results.append({
                    "filename": original_name,
                    "success": False,
                    "error": "Only PDF files are accepted.",
                })
                continue

            if uploaded_file.size > MAX_FILE_SIZE:
                results.append({
                    "filename": original_name,
                    "success": False,
                    "error": f"File exceeds the 16 MB limit ({uploaded_file.size // 1024} KB).",
                })
                continue

            # Safe filename for storage
            safe_name = get_valid_filename(original_name)
            dest_path = media_root / safe_name

            # Deduplicate: if same filename already exists, prefix with pk later
            try:
                with open(dest_path, "wb+") as dest:
                    for chunk in uploaded_file.chunks():
                        dest.write(chunk)
            except Exception as exc:
                results.append({
                    "filename": original_name,
                    "success": False,
                    "error": f"Could not save file: {exc}",
                })
                continue

            # --- Legacy parser for candidate info extraction ---
            try:
                from models.resume_parser import parse_resume
                parsed = parse_resume(str(dest_path))
            except Exception as exc:
                logger.warning("Resume parser error for %s: %s", original_name, exc)
                parsed = {
                    "name": "Unknown Candidate",
                    "email": "", "phone": "",
                    "skills_list": [], "experience_years": 0,
                    "resume_text": "",
                }

            # --- Create Candidate record ---
            candidate = Candidate.objects.create(
                name=parsed.get("name", "Unknown Candidate"),
                email=parsed.get("email") or "",
                phone=parsed.get("phone") or "",
                skills=",".join(parsed.get("skills_list", [])),
                experience_years=parsed.get("experience_years", 0),
                resume_text=parsed.get("resume_text", ""),
            )

            # --- Create ResumeFile record ---
            resume_file = ResumeFile.objects.create(
                candidate=candidate,
                original_filename=original_name,
                stored_filename=safe_name,
                file_size_bytes=uploaded_file.size,
                text_extraction_status="pending",
                is_indexed=False,
            )

            # --- Trigger indexing ---
            try:
                from screening.services.rag_pipeline import index_resume_file
                index_result = index_resume_file(resume_file.pk)
            except Exception as exc:
                logger.error("Indexing error for %s: %s", original_name, exc)
                index_result = {"success": False, "message": str(exc), "chunk_count": 0}

            results.append({
                "filename": original_name,
                "success": True,
                "candidate": {
                    "id": candidate.pk,
                    "name": candidate.name,
                    "email": candidate.email,
                    "phone": candidate.phone,
                    "skills_list": candidate.skills_list,
                    "experience_years": candidate.experience_years,
                },
                "indexing": {
                    "success": index_result.get("success", False),
                    "chunk_count": index_result.get("chunk_count", 0),
                    "message": index_result.get("message", ""),
                    "status": index_result.get("status", ""),
                },
                # legacy job-matching recommendations
                "recommendations": _legacy_recommendations(parsed),
            })

        # Return the first result directly if only one file was uploaded
        # (matches the existing JS which expects data.candidate / data.recommendations)
        if len(results) == 1:
            r = results[0]
            if r["success"]:
                return JsonResponse({
                    "message": "Resume uploaded and processed successfully!",
                    "candidate": r["candidate"],
                    "recommendations": r.get("recommendations", []),
                    "indexing": r["indexing"],
                })
            else:
                return _json_error(r["error"])

        return JsonResponse({"message": "Batch upload complete.", "results": results})


def _legacy_recommendations(parsed: dict) -> list:
    """Run legacy TF-IDF matching against all jobs."""
    try:
        jobs = list(Job.objects.all().values())
        return get_job_recommendations(parsed, jobs)
    except Exception:
        return []


# ── RAG Screening Endpoint ────────────────────────────────────────────────────

@method_decorator(csrf_exempt, name="dispatch")
class ScreeningView(View):
    """
    POST: Accept a job description, run RAG pipeline, return evaluations.

    Request body (JSON):
        job_description (str)  : Free-text job description.
        job_id (int, optional) : If provided, associates the session with a DB job.
        top_k (int, optional)  : Chunks to retrieve from FAISS (default 30).
    """

    def post(self, request):
        try:
            data = json.loads(request.body)
        except json.JSONDecodeError:
            return _json_error("Invalid JSON body.")

        jd_text = (data.get("job_description") or "").strip()
        if not jd_text:
            return _json_error("job_description must not be empty.")

        job_id = data.get("job_id")
        top_k = int(data.get("top_k", 30))

        # Check Groq API key upfront for a clear user-facing message
        groq_key = getattr(settings, "GROQ_API_KEY", "")
        if not groq_key:
            return _json_error(
                "GROQ_API_KEY is not configured. "
                "Set it in your .env file and restart the server.",
                status=503,
            )

        # Create a session record
        session = ScreeningSession.objects.create(
            job_id=job_id if job_id else None,
            job_description_text=jd_text,
            top_k_chunks=top_k,
        )

        # Run pipeline
        from screening.services.rag_pipeline import run_screening
        pipeline_result = run_screening(
            job_description=jd_text,
            top_k_global=top_k,
        )

        if not pipeline_result["success"]:
            return JsonResponse(
                {
                    "success": False,
                    "error": pipeline_result.get("error", "Unknown pipeline error."),
                    "total_indexed": pipeline_result.get("total_indexed", 0),
                },
                status=500,
            )

        # Persist evaluations
        evaluations_out = []
        for ev in pipeline_result.get("candidates", []):
            eval_obj = CandidateEvaluation.objects.create(
                session=session,
                candidate_id=ev["candidate_id"],
                resume_file_id=ev["resume_file_id"] or None,
                retrieved_chunks_json=json.dumps(ev["retrieved_chunks"]),
                llm_response=ev["llm_response"],
                similarity_score=ev["similarity_score"],
                llm_success=ev["llm_success"],
                error_message=ev.get("llm_error") or "",
            )

            evaluations_out.append({
                "evaluation_id": eval_obj.pk,
                "candidate_id": ev["candidate_id"],
                "candidate_name": ev["candidate_name"],
                "candidate_email": ev["candidate_email"],
                "resume_filename": ev["resume_filename"],
                "similarity_score": ev["similarity_score"],
                "llm_success": ev["llm_success"],
                "llm_response": ev["llm_response"],
                "llm_error": ev.get("llm_error"),
                "retrieved_chunks": ev["retrieved_chunks"],
            })

        return JsonResponse(
            {
                "success": True,
                "session_id": session.pk,
                "total_indexed": pipeline_result["total_indexed"],
                "candidates_evaluated": len(evaluations_out),
                "evaluations": evaluations_out,
                "warning": pipeline_result.get("error"),  # non-fatal warnings
            }
        )


# ── Index Status & Rebuild ────────────────────────────────────────────────────

class IndexStatusView(View):
    def get(self, request):
        try:
            from screening.services.rag_pipeline import get_vector_store
            store = get_vector_store()
            indexed_ids = store.get_indexed_resume_file_ids()
            return JsonResponse({
                "total_vectors": store.total_vectors,
                "indexed_resume_file_count": len(indexed_ids),
                "is_empty": store.is_empty(),
            })
        except Exception as exc:
            return _json_error(str(exc), status=500)


@method_decorator(csrf_exempt, name="dispatch")
class RebuildIndexView(View):
    def post(self, request):
        try:
            from django.core import management
            management.call_command("rebuild_faiss_index")
            return JsonResponse({"success": True, "message": "FAISS index rebuilt successfully."})
        except Exception as exc:
            return _json_error(f"Rebuild failed: {exc}", status=500)


# ── Match endpoint for legacy profile re-calculation ─────────────────────────

@method_decorator(csrf_exempt, name="dispatch")
class MatchProfileView(View):
    def post(self, request):
        try:
            data = json.loads(request.body)
        except json.JSONDecodeError:
            return _json_error("Invalid JSON.")

        skills_raw = data.get("skills_list", [])
        if isinstance(skills_raw, str):
            skills_raw = [s.strip() for s in skills_raw.split(",") if s.strip()]

        profile = {
            "name": data.get("name", "Unknown"),
            "email": data.get("email", ""),
            "phone": data.get("phone", ""),
            "skills_list": skills_raw,
            "experience_years": int(data.get("experience_years", 0) or 0),
            "resume_text": data.get("resume_text", "") or " ".join(skills_raw),
        }

        jobs = list(Job.objects.all().values())
        recs = get_job_recommendations(profile, jobs)
        return JsonResponse({"candidate": profile, "recommendations": recs})
