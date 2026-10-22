"""
URL patterns for the screening app.
"""
from django.urls import path
from . import views

app_name = 'screening'

urlpatterns = [
    # Main SPA
    path('', views.IndexView.as_view(), name='index'),

    # Jobs
    path('api/jobs/', views.JobListView.as_view(), name='job-list'),
    path('api/jobs/<int:job_id>/matches/', views.JobMatchView.as_view(), name='job-matches'),

    # Candidates
    path('api/candidates/', views.CandidateListView.as_view(), name='candidate-list'),

    # Legacy profile matching
    path('api/match/', views.MatchProfileView.as_view(), name='match-profile'),

    # Resume upload + FAISS indexing
    path('api/upload/', views.UploadResumeView.as_view(), name='upload-resume'),

    # RAG screening
    path('api/screen/', views.ScreeningView.as_view(), name='screen'),

    # Index management
    path('api/index-status/', views.IndexStatusView.as_view(), name='index-status'),
    path('api/rebuild-index/', views.RebuildIndexView.as_view(), name='rebuild-index'),
]
