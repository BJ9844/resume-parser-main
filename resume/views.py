import json
import logging

from django.contrib.auth.decorators import login_required
from django.http import JsonResponse
from django.shortcuts import render
from django.views.decorators.http import require_GET, require_POST

from .genai import service as generative
from .ml import registry
from .models import Education, Experience, Prediction, Resume
from .services import insights
from .services.pdf_parser import extract_text_from_pdf, looks_like_resume, parse_resume_text

MAX_UPLOAD_BYTES = 10 * 1024 * 1024  # matches "Max 10 MB" in the upload panel
logger = logging.getLogger(__name__)


def _selected_model(value) -> str:
    return value if value in registry.MODEL_SPECS else registry.default_model_key()


def _prediction_payload(chosen: dict | None, model_key: str) -> tuple[dict, list]:
    """Shape a comparison entry into the keys the front-end has always used."""
    if not chosen or not chosen["top_predictions"]:
        top = [{"job_category": "Not Trained", "confidence": 0.0, "display_confidence": 0.0}]
        return {"job_category": "Not Trained", "confidence": 0.0, "model_accuracy": 0.0,
                "model_key": model_key}, top
    top = chosen["top_predictions"]
    return {
        "job_category": top[0]["job_category"],
        "confidence": top[0]["confidence"],
        "model_accuracy": chosen.get("model_accuracy") or 0.0,
        "model_key": chosen["model_key"],
        "model_name": chosen["model_name"],
    }, top


@require_POST
def upload_resume(request):
    file = request.FILES.get("resume")
    if not file:
        return JsonResponse({"error": "No file uploaded"}, status=400)
    if not file.name.lower().endswith(".pdf"):
        return JsonResponse({"error": "Only PDF files are supported"}, status=400)
    if file.size > MAX_UPLOAD_BYTES:
        return JsonResponse({"error": "File is larger than 10 MB"}, status=400)

    model_key = _selected_model(request.POST.get("model"))

    # Extract text BEFORE Django saves the file; saving can leave the read
    # position at the end so a second read returns nothing.
    raw_text = extract_text_from_pdf(file)
    file.seek(0)

    resume = Resume.objects.create(
        user=request.user if request.user.is_authenticated else None,
        filePath=file,
        fileType=file.name.split(".")[-1].lower(),
        rawText=raw_text,
        model_key=model_key,
    )

    parsed_data = parse_resume_text(raw_text)
    for exp in parsed_data.get("experience", []):
        Experience.objects.create(
            resume=resume,
            jobTitle=exp.get("job_title"),
            companyName=exp.get("company_name"),
            description=exp.get("description"),
        )
    for edu in parsed_data.get("education", []):
        Education.objects.create(
            resume=resume,
            institution=edu.get("institution"),
            degree=edu.get("degree"),
            fieldOfStudy=edu.get("field_of_study"),
            graduationYear=edu.get("graduation_year"),
        )

    # Don't force a guess on a PDF that doesn't look like a resume.
    if not looks_like_resume(parsed_data, raw_text):
        comparison = []
        prediction = {"job_category": "Not a Resume", "confidence": 0.0, "model_accuracy": 0.0,
                      "model_key": model_key}
        top_predictions = [{"job_category": "Not a Resume", "confidence": 0.0, "display_confidence": 0.0}]
        explanation = []
    else:
        _, comparison = insights.record_run(
            resume,
            kind=Prediction.KIND_UPLOAD,
            resume_text=raw_text,
            features=insights.resume_features(parsed_data),
            selected_skills=parsed_data.get("skills", []),
        )
        chosen = insights.pick(comparison, model_key)
        prediction, top_predictions = _prediction_payload(chosen, model_key)
        explanation = chosen["explanation"] if chosen else []

    resume.predicted_category = prediction["job_category"]
    resume.confidence_score = prediction["confidence"]
    resume.save(update_fields=["predicted_category", "confidence_score"])

    request.session["resume_id"] = resume.id
    request.session["latest_extracted_data"] = parsed_data
    request.session["latest_prediction"] = prediction
    request.session["latest_top_predictions"] = top_predictions
    request.session["latest_resume_url"] = resume.filePath.url

    return JsonResponse({
        "message": "File uploaded successfully",
        "resume_id": resume.id,
        "url": resume.filePath.url,
        "extracted_data": parsed_data,
        "prediction": prediction,
        "top_predictions": top_predictions,
        "explanation": explanation,
        "comparison": comparison,
        "agreement": insights.agreement(comparison),
    })


@require_POST
def update_prediction(request):
    """What-if experiment: re-read the resume using only the skills the
    person chose to highlight.

    Expects JSON: {"resume_id": 12, "selected_skills": ["python", "sql"], "model": "logreg"}

    Education and experience lines are still included (they are part of the
    story the person did not choose to change). The original free-form resume
    text is deliberately left out, otherwise
    every skill ever mentioned (including deselected ones) would still reach
    the model. Each experiment is stored as a new run; nothing is overwritten.
    """
    try:
        body = json.loads(request.body.decode("utf-8"))
    except (ValueError, UnicodeDecodeError):
        return JsonResponse({"error": "Invalid JSON body"}, status=400)

    resume_id = body.get("resume_id") or request.session.get("resume_id")
    selected_skills = body.get("selected_skills", [])
    model_key = _selected_model(body.get("model"))

    if not resume_id:
        return JsonResponse({"error": "No resume_id provided"}, status=400)
    resume = Resume.objects.filter(id=resume_id).first()
    if resume is None:
        return JsonResponse({"error": "Resume not found"}, status=404)
    if not insights.can_access(request, resume):
        return JsonResponse({"error": "You do not have access to this resume"}, status=403)
    if not isinstance(selected_skills, list) or not selected_skills:
        return JsonResponse({"error": "No skills selected"}, status=400)

    selected_skills = [str(s)[:80] for s in selected_skills][:50]
    _, comparison = insights.record_run(
        resume,
        kind=Prediction.KIND_WHAT_IF,
        resume_text="",
        features=insights.features_from_db(resume, selected_skills),
        selected_skills=selected_skills,
    )
    chosen = insights.pick(comparison, model_key)
    prediction, top_predictions = _prediction_payload(chosen, model_key)

    request.session["latest_prediction"] = prediction
    request.session["latest_top_predictions"] = top_predictions

    return JsonResponse({
        "message": "Prediction updated",
        "resume_id": resume.id,
        "prediction": prediction,
        "top_predictions": top_predictions,
        "explanation": chosen["explanation"] if chosen else [],
        "comparison": comparison,
        "agreement": insights.agreement(comparison),
    })


@require_POST
def generate(request):
    """A generative model's reading of a stored resume (runs on this computer).

    Expects JSON: {"resume_id": 12, "mode": "write" | "explain"}
    """
    try:
        body = json.loads(request.body.decode("utf-8"))
        mode = body.get("mode", "write")
        resume_id = int(body.get("resume_id") or request.session.get("resume_id") or 0)
    except (ValueError, TypeError, AttributeError, UnicodeDecodeError):
        return JsonResponse({"error": "Invalid JSON body"}, status=400)
    if mode not in ("write", "explain"):
        return JsonResponse({"error": "Unknown mode"}, status=400)

    resume = Resume.objects.filter(id=resume_id).first()
    if resume is None:
        return JsonResponse({"error": "Resume not found"}, status=404)
    if not insights.can_access(request, resume):
        return JsonResponse({"error": "You do not have access to this resume"}, status=403)
    if not (resume.rawText or "").strip():
        return JsonResponse({"error": "No text could be read from this resume"}, status=400)

    available = generative.status()
    if not available["writer" if mode == "write" else "explainer"]:
        return JsonResponse({"error": "This model is not installed. See the README."}, status=503)
    try:
        result = (
            {"top": generative.write_titles(resume.rawText)}
            if mode == "write"
            else generative.explain(resume.rawText)
        )
    except Exception:  # a model failing must not take the page down
        logger.exception("Generative reading failed")
        return JsonResponse({"error": "The model could not read this resume"}, status=500)
    if mode == "explain":
        result["second_opinions"] = _second_opinions(resume, available)
    return JsonResponse({"mode": mode, **result})


def _second_opinions(resume, available) -> list[dict]:
    """What the other readers said about the same resume."""
    opinions = [
        {"name": item["model_short"], "title": item["top_predictions"][0]["job_category"]}
        for item in insights.latest_comparison(resume)
        if item.get("top_predictions")
    ]
    if available["writer"]:
        try:
            top = generative.write_titles(resume.rawText)
            if top:
                opinions.append({"name": "FLAN-T5 (generative)", "title": top[0]["job_category"]})
        except Exception:  # an extra; never lose the explanation over it
            logger.exception("Second opinion from FLAN-T5 failed")
    return opinions


@require_GET
def compare(request):
    """Latest stored reading of a resume by every model (for page reloads)."""
    resume_id = request.GET.get("resume_id") or request.session.get("resume_id")
    resume = Resume.objects.filter(id=resume_id).first() if resume_id else None
    if resume is None:
        return JsonResponse({"error": "Resume not found"}, status=404)
    if not insights.can_access(request, resume):
        return JsonResponse({"error": "You do not have access to this resume"}, status=403)
    comparison = insights.latest_comparison(resume)
    return JsonResponse({
        "resume_id": resume.id,
        "comparison": comparison,
        "agreement": insights.agreement(comparison),
    })


@require_GET
def models_list(request):
    return JsonResponse({"models": registry.available_models(), "default": registry.default_model_key()})


@login_required
def dashboard(request):
    return render(request, "dashboard.html", {"payload": insights.dashboard_payload(request.user)})


@login_required
@require_GET
def dashboard_data(request):
    return JsonResponse(insights.dashboard_payload(request.user))
