from django.shortcuts import render

from resume.ml import registry
from resume.models import Resume
from resume.services import insights
from resume.services.pdf_parser import parse


def home(request):
    initial_state = {
        "resume_id": None,
        "extracted_data": {},
        "prediction": {},
        "top_predictions": [],
        "comparison": [],
        "agreement": {},
        "resume_url": "",
        "models": registry.catalog(),
        "default_model": registry.fallback(),
        "selected_model": registry.fallback(),
    }

    latest_resume = None
    if request.user.is_authenticated:
        latest_resume = (
            Resume.objects.filter(user=request.user)
            .prefetch_related("experience_set", "education_set")
            .order_by("-uploadDate")
            .first()
        )
    elif request.session.get("resume_id"):
        latest_resume = (
            Resume.objects.filter(id=request.session["resume_id"], user__isnull=True)
            .prefetch_related("experience_set", "education_set")
            .first()
        )

    if latest_resume:
        parsed = parse(latest_resume.rawText or "")
        db_experience = [
            {"job_title": exp.jobTitle, "company_name": exp.companyName, "description": exp.description}
            for exp in latest_resume.experience_set.all()
        ]
        db_education = [
            {
                "degree": edu.degree,
                "institution": edu.institution,
                "field_of_study": edu.fieldOfStudy,
                "graduation_year": edu.graduationYear,
            }
            for edu in latest_resume.education_set.all()
        ]
        if db_experience:
            parsed["experience"] = db_experience
        if db_education:
            parsed["education"] = db_education

        comparison = insights.history(latest_resume)
        selected = latest_resume.model_key or registry.fallback()
        chosen = insights.pick(comparison, selected)

        initial_state.update({
            "resume_id": latest_resume.id,
            "extracted_data": parsed,
            "prediction": {
                "job_category": latest_resume.predicted_category,
                "confidence": latest_resume.confidence_score,
            },
            "top_predictions": chosen["top_predictions"] if chosen else [],
            "comparison": comparison,
            "agreement": insights.agreement(comparison),
            "selected_model": chosen["model_key"] if chosen else selected,
        })
        if latest_resume.filePath and latest_resume.filePath.storage.exists(latest_resume.filePath.name):
            initial_state["resume_url"] = latest_resume.filePath.url

    context = {
        "initial_resume_state": initial_state,
        "initial_pdf_url": initial_state["resume_url"],
    }
    return render(request, "home.html", context)
