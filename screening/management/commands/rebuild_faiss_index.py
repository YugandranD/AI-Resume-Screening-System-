"""
Management command: rebuild_faiss_index

Rebuilds the FAISS vector index from scratch using all ResumeFile records
that have successfully extracted text stored in the database.

Usage:
    python manage.py rebuild_faiss_index
    python manage.py rebuild_faiss_index --force   # Re-index even if already indexed
"""

import logging
from django.core.management.base import BaseCommand

logger = logging.getLogger(__name__)


class Command(BaseCommand):
    help = (
        "Rebuild the FAISS vector index from all uploaded resume files. "
        "Use --force to re-index even files marked as already indexed."
    )

    def add_arguments(self, parser):
        parser.add_argument(
            "--force",
            action="store_true",
            help="Re-index all resumes, even those already marked as indexed.",
        )

    def handle(self, *args, **options):
        from screening.models import ResumeFile
        from screening.services.rag_pipeline import index_resume_file, get_vector_store
        from screening.services.vector_store import VectorStore
        from django.conf import settings

        force = options["force"]

        self.stdout.write(self.style.MIGRATE_HEADING("=== Rebuilding FAISS Index ==="))

        if force:
            self.stdout.write("  --force flag set: clearing existing index and re-indexing all files.")
            store = get_vector_store()
            store.rebuild_from_chunks(
                __import__("numpy").empty((0, 384), dtype="float32"), []
            )
            # Mark all as un-indexed so index_resume_file processes them
            ResumeFile.objects.update(is_indexed=False)

        # Get all resume files with extractable text or pending
        resume_files = ResumeFile.objects.all().order_by("id")
        total = resume_files.count()

        if total == 0:
            self.stdout.write(self.style.WARNING("No ResumeFile records found. Nothing to index."))
            return

        self.stdout.write(f"  Found {total} resume file record(s).")

        success_count = 0
        skip_count = 0
        fail_count = 0

        for rf in resume_files:
            label = f"  [{rf.pk}] {rf.original_filename}"

            if not force and rf.is_indexed:
                self.stdout.write(f"{label} → already indexed, skipping.")
                skip_count += 1
                continue

            self.stdout.write(f"{label} → indexing...", ending=" ")
            try:
                result = index_resume_file(rf.pk)
                if result["success"]:
                    self.stdout.write(
                        self.style.SUCCESS(f"OK ({result['chunk_count']} chunks)")
                    )
                    success_count += 1
                else:
                    self.stdout.write(
                        self.style.WARNING(f"SKIPPED — {result['status']}: {result['message']}")
                    )
                    fail_count += 1
            except Exception as exc:
                self.stdout.write(self.style.ERROR(f"ERROR: {exc}"))
                fail_count += 1

        # Summary
        store = get_vector_store()
        self.stdout.write("")
        self.stdout.write(self.style.SUCCESS(
            f"Done. Indexed: {success_count} | Skipped: {skip_count} | Failed: {fail_count}"
        ))
        self.stdout.write(
            f"  FAISS index now contains {store.total_vectors} total vectors."
        )
