"""
Models for the RAG-Based AI Resume Screening System.

Preserves the existing 'jobs' and 'candidates' tables from the Flask project
and adds new models for resume indexing history and screening sessions.
"""

from django.db import models


# ---------------------------------------------------------------------------
# Existing tables – replicated as Django managed models.
# The table names match the original Flask SQLite schema so existing records
# are preserved automatically (Django will use them as-is).
# ---------------------------------------------------------------------------

class Job(models.Model):
    """A job opening posted by a recruiter."""
    title = models.TextField()
    company = models.TextField()
    description = models.TextField()
    skills_required = models.TextField()
    experience_required = models.IntegerField(default=0)
    location = models.TextField(blank=True, null=True)
    salary = models.TextField(blank=True, null=True)

    class Meta:
        db_table = 'jobs'          # Reuse the existing table
        managed = True

    def __str__(self):
        return f"{self.title} @ {self.company}"

    @property
    def skills_list(self):
        """Return skills_required as a Python list."""
        return [s.strip() for s in self.skills_required.split(',') if s.strip()]


class Candidate(models.Model):
    """A candidate who has uploaded a resume."""
    name = models.TextField()
    email = models.TextField(blank=True, null=True)
    phone = models.TextField(blank=True, null=True)
    skills = models.TextField(blank=True, null=True)
    experience_years = models.IntegerField(default=0)
    resume_text = models.TextField(blank=True, null=True)

    class Meta:
        db_table = 'candidates'    # Reuse the existing table
        managed = True

    def __str__(self):
        return self.name

    @property
    def skills_list(self):
        """Return skills as a Python list."""
        if not self.skills:
            return []
        return [s.strip() for s in self.skills.split(',') if s.strip()]


# ---------------------------------------------------------------------------
# New models for the RAG pipeline
# ---------------------------------------------------------------------------

class ResumeFile(models.Model):
    """
    Tracks individual uploaded PDF resume files and their FAISS indexing status.
    Multiple ResumeFile records can map to the same Candidate (re-uploads).
    """
    candidate = models.ForeignKey(
        Candidate,
        on_delete=models.CASCADE,
        related_name='resume_files'
    )
    original_filename = models.CharField(max_length=512)
    stored_filename = models.CharField(max_length=512)  # secure_filename on disk
    file_size_bytes = models.PositiveIntegerField(default=0)
    extracted_text = models.TextField(blank=True, null=True)
    text_extraction_status = models.CharField(
        max_length=32,
        choices=[
            ('pending', 'Pending'),
            ('success', 'Success'),
            ('failed', 'Failed'),
            ('scanned', 'Scanned PDF – OCR required'),
            ('empty', 'Empty – no text found'),
        ],
        default='pending'
    )
    is_indexed = models.BooleanField(default=False)
    uploaded_at = models.DateTimeField(auto_now_add=True)
    indexed_at = models.DateTimeField(blank=True, null=True)

    class Meta:
        db_table = 'screening_resumefile'

    def __str__(self):
        return f"{self.original_filename} → {self.candidate.name}"


class ScreeningSession(models.Model):
    """
    Records a recruiter's screening request: the job description they entered
    and when the screening was performed.
    """
    job = models.ForeignKey(
        Job,
        on_delete=models.SET_NULL,
        null=True,
        blank=True,
        related_name='screening_sessions'
    )
    # Free-form job description text entered by the recruiter
    job_description_text = models.TextField()
    top_k_chunks = models.IntegerField(default=5)
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        db_table = 'screening_session'
        ordering = ['-created_at']

    def __str__(self):
        return f"Session {self.pk} at {self.created_at:%Y-%m-%d %H:%M}"


class CandidateEvaluation(models.Model):
    """
    Stores the LLM-generated evaluation for one candidate in a screening session.
    """
    session = models.ForeignKey(
        ScreeningSession,
        on_delete=models.CASCADE,
        related_name='evaluations'
    )
    candidate = models.ForeignKey(
        Candidate,
        on_delete=models.CASCADE,
        related_name='evaluations'
    )
    resume_file = models.ForeignKey(
        ResumeFile,
        on_delete=models.SET_NULL,
        null=True,
        blank=True,
        related_name='evaluations'
    )
    # JSON-serialised list of retrieved chunk texts used as evidence
    retrieved_chunks_json = models.TextField(blank=True, null=True)
    # Raw LLM response text (structured Markdown)
    llm_response = models.TextField(blank=True, null=True)
    # Semantic similarity score (0-100) derived from FAISS cosine distances
    similarity_score = models.FloatField(default=0.0)
    # Whether LLM generation succeeded
    llm_success = models.BooleanField(default=False)
    error_message = models.TextField(blank=True, null=True)
    evaluated_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        db_table = 'screening_candidateevaluation'
        ordering = ['-similarity_score']

    def __str__(self):
        return (
            f"Eval: {self.candidate.name} | "
            f"Session {self.session_id} | "
            f"Score {self.similarity_score:.1f}"
        )
