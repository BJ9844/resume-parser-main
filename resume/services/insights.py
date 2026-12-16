"""
insights.py

Turns model output into stored readings and dashboard statistics.

A "run" is one moment where every trained model reads the same version of a
resume: either the original upload or a what-if experiment where the person
chose which skills to tell the story with. Each model's reading is stored as
a Prediction row sharing the run id.
"""

from __future__ import annotations

import uuid
from collections import Counter, OrderedDict

from ..ml import registry
from ..ml.predictor import JobPredictor
from ..models import Prediction, Resume
from .pdf_parser import parse_resume_text

EXPLANATION_WORDS = 8


# ---------------------------------------------------------------------------
# Access control
# ---------------------------------------------------------------------------

def can_access(request, resume: Resume) -> bool:
    """Owners can access their resumes; guests only the one in their session."""
    if resume.user_id is not None:
        return request.user.is_authenticated and resume.user_id == request.user.id
    return request.session.get("resume_id") == resume.id


# ---------------------------------------------------------------------------
# Features
# ---------------------------------------------------------------------------

def resume_features(parsed: dict) -> dict:
    """Join the parsed resume sections into the text fields the models expect."""
    return {
        "skills": " ".join(parsed.get("skills", []) or []),
        "education": " ".join((e.get("degree") or "") for e in parsed.get("education", []) or []),
        "experience": " ".join((e.get("job_title") or "") for e in parsed.get("experience", []) or []),
    }


def features_from_db(resume: Resume, selected_skills: list[str]) -> dict:
    return {
        "skills": " ".join(str(s) for s in selected_skills),
        "education": " ".join((e.degree or "") for e in resume.education_set.all()),
        "experience": " ".join((e.jobTitle or "") for e in resume.experience_set.all()),
    }


# ---------------------------------------------------------------------------
# Runs
# ---------------------------------------------------------------------------

def record_run(resume: Resume, *, kind: str, resume_text: str, features: dict,
               selected_skills: list[str] | None = None) -> tuple[str, list[dict]]:
    """Run every trained model on one version of the resume and store each reading."""
    run_id = uuid.uuid4().hex
    comparison = JobPredictor.compare_all(
        resume_text=resume_text,
        skills=features.get("skills", ""),
        education=features.get("education", ""),
        experience=features.get("experience", ""),
        top_n=3,
        k=EXPLANATION_WORDS,
    )
    Prediction.objects.bulk_create([
        Prediction(
            resume=resume,
            run=run_id,
            model_key=item["model_key"],
            kind=kind,
            selected_skills=list(selected_skills or []),
            top_predictions=item["top_predictions"],
            explanation=item["explanation"],
            top_label=item["top_predictions"][0]["job_category"] if item["top_predictions"] else "",
            top_confidence=item["top_predictions"][0]["confidence"] if item["top_predictions"] else 0.0,
        )
        for item in comparison
    ])
    return run_id, comparison


def pick(comparison: list[dict], model_key: str | None) -> dict | None:
    """The comparison entry for the chosen model (falls back to the default)."""
    if not comparison:
        return None
    wanted = model_key or registry.default_model_key()
    for item in comparison:
        if item["model_key"] == wanted:
            return item
    return comparison[0]


def agreement(comparison: list[dict]) -> dict:
    """How many models gave the same top answer as the most common answer."""
    labels = [c["top_predictions"][0]["job_category"] for c in comparison if c.get("top_predictions")]
    if not labels:
        return {"majority_label": "", "agree": 0, "total": 0}
    label, count = Counter(labels).most_common(1)[0]
    return {"majority_label": label, "agree": count, "total": len(labels)}


def latest_comparison(resume: Resume) -> list[dict]:
    """Rebuild the comparison list from the most recent stored run."""
    last = resume.predictions.order_by("-created_at", "-id").first()
    if not last:
        return []
    order = list(registry.MODEL_SPECS)
    rows = sorted(
        resume.predictions.filter(run=last.run),
        key=lambda p: order.index(p.model_key) if p.model_key in order else 99,
    )
    return [_prediction_to_item(p) for p in rows]


def _prediction_to_item(p: Prediction) -> dict:
    spec = registry.MODEL_SPECS.get(p.model_key, {})
    metrics = registry.load_metrics().get("models", {}).get(p.model_key, {})
    return {
        "model_key": p.model_key,
        "model_name": spec.get("name", p.model_key),
        "model_short": spec.get("short", p.model_key),
        "model_accuracy": metrics.get("accuracy"),
        "model_macro_f1": metrics.get("macro_f1"),
        "top_predictions": p.top_predictions,
        "explanation": p.explanation,
        "kind": p.kind,
        "selected_skills": p.selected_skills,
    }


# ---------------------------------------------------------------------------
# Dashboard
# ---------------------------------------------------------------------------

def skill_alignment(user_skills: list[str], label: str) -> dict:
    """Compare a person's skills with the skills most typical of a category in the training data."""
    typical = registry.load_metrics().get("dataset_stats", {}).get("skills_by_category", {}).get(label, [])
    mine = {s.lower().strip() for s in user_skills if s}
    typical_lower = [t.lower() for t in typical]
    shared = [t for t in typical_lower if t in mine]
    missing = [t for t in typical_lower if t not in mine]
    return {
        "label": label,
        "typical": typical_lower,
        "shared": shared,
        "missing": missing,
        "coverage": round(len(shared) / len(typical_lower), 3) if typical_lower else None,
    }


def model_table() -> list[dict]:
    metrics = registry.load_metrics()
    deployed = metrics.get("models", {})
    raw = metrics.get("variants", {}).get("raw", {})
    rows = []
    for key, spec in registry.MODEL_SPECS.items():
        if key not in deployed:
            continue
        m = deployed[key]
        r = raw.get(key, {})
        rows.append({
            "key": key,
            "name": spec["name"],
            "short": spec["short"],
            "about": spec["about"],
            "accuracy": m.get("accuracy"),
            "top3_accuracy": m.get("top3_accuracy"),
            "macro_f1": m.get("macro_f1"),
            "train_seconds": m.get("train_seconds"),
            "ms_per_resume": m.get("ms_per_resume"),
            "raw_accuracy": r.get("accuracy"),
            "raw_on_masked_accuracy": r.get("accuracy_on_masked_test"),
            "top_confusions": m.get("top_confusions", [])[:8],
        })
    return rows


def user_runs(user) -> list[dict]:
    """Every run (upload or experiment) by this user, oldest first."""
    predictions = (
        Prediction.objects.filter(resume__user=user)
        .select_related("resume")
        .order_by("created_at", "id")
    )
    runs: "OrderedDict[str, dict]" = OrderedDict()
    for p in predictions:
        run = runs.setdefault(p.run, {
            "run": p.run,
            "resume_id": p.resume_id,
            "kind": p.kind,
            "created_at": p.created_at.isoformat(),
            "selected_skills": p.selected_skills,
            "by_model": {},
        })
        run["by_model"][p.model_key] = {"label": p.top_label, "confidence": round(p.top_confidence, 4)}

    out = []
    for i, run in enumerate(runs.values(), start=1):
        labels = [v["label"] for v in run["by_model"].values()]
        top_label, top_count = Counter(labels).most_common(1)[0] if labels else ("", 0)
        run["index"] = i
        run["majority_label"] = top_label
        run["agree"] = top_count
        run["total"] = len(labels)
        out.append(run)
    return out


def dashboard_payload(user) -> dict:
    metrics = registry.load_metrics()
    stats = metrics.get("dataset_stats", {})
    default_key = registry.default_model_key()

    runs = user_runs(user)
    resumes = Resume.objects.filter(user=user)
    latest_resume = resumes.order_by("-uploadDate").first()

    latest = None
    if latest_resume:
        comparison = latest_comparison(latest_resume)
        chosen = pick(comparison, latest_resume.model_key or default_key)
        parsed = parse_resume_text(latest_resume.rawText or "")
        label = chosen["top_predictions"][0]["job_category"] if chosen and chosen["top_predictions"] else ""
        kind = chosen.get("kind", Prediction.KIND_UPLOAD) if chosen else Prediction.KIND_UPLOAD
        # A what-if reading only "saw" the skills the person chose, so compare those.
        skills = (chosen.get("selected_skills") or []) if kind == Prediction.KIND_WHAT_IF else parsed.get("skills", [])
        latest = {
            "kind": kind,
            "resume_id": latest_resume.id,
            "uploaded_at": latest_resume.uploadDate.isoformat(),
            "model_key": chosen["model_key"] if chosen else default_key,
            "model_name": chosen["model_name"] if chosen else "",
            "label": label,
            "comparison": comparison,
            "agreement": agreement(comparison),
            "skills": skills,
            "alignment": skill_alignment(skills, label) if label else None,
        }

    category_counts = stats.get("category_counts", {})
    return {
        "user": {
            "name": getattr(user, "fullname", "") or user.get_username(),
            "resume_count": resumes.count(),
            "upload_runs": sum(1 for r in runs if r["kind"] == Prediction.KIND_UPLOAD),
            "experiment_runs": sum(1 for r in runs if r["kind"] == Prediction.KIND_WHAT_IF),
        },
        "default_model": default_key,
        "models": model_table(),
        "model_names": {k: v["short"] for k, v in registry.MODEL_SPECS.items()},
        "runs": runs,
        "latest": latest,
        "dataset": {
            "name": metrics.get("dataset"),
            "deployed_variant": metrics.get("deployed_variant"),
            "rows_in_file": stats.get("rows_in_file"),
            "duplicates_removed": stats.get("duplicates_removed"),
            "rows_used": stats.get("rows_used"),
            "n_categories": stats.get("n_categories"),
            "category_count_min": stats.get("category_count_min"),
            "category_count_max": stats.get("category_count_max"),
            "label_in_text_rate": stats.get("label_in_text_rate"),
            "identity_sentence_rate": stats.get("identity_sentence_rate"),
            "nepal_mention_rate": stats.get("nepal_mention_rate"),
            "top_skills": stats.get("top_skills", [])[:15],
            "top_education": stats.get("top_education", [])[:8],
            "category_count_values": sorted(category_counts.values()),
            "generated_at": metrics.get("generated_at"),
            "test_size": metrics.get("split", {}).get("test"),
            "train_size": metrics.get("split", {}).get("train"),
        },
        "trained": bool(metrics),
    }
