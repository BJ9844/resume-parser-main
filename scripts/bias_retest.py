import argparse
import json
import os
import sys
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("DJANGO_SETTINGS_MODULE", "resume_parser.settings")

import django

django.setup()

from django.conf import settings

from resume.ml import registry
from resume.ml.identity_terms import IDENTITY_TERMS
from resume.ml.predictor import JobPredictor
from resume.services import insights
from resume.services.pdf_parser import convert, parse

DEMO_PDF = ROOT / "static" / "home" / "resume" / "demo_resume.pdf"
LOCATION = " Based in Kathmandu, Nepal."


def redactor(extra):
    def redact(token):
        words = token.split()
        if any(w in IDENTITY_TERMS for w in words):
            return "[place/surname]"
        if any(w in extra for w in words):
            return "[redacted]"
        return token
    return redact


def summarise(comparison, redact):
    return {
        item["model_key"]: {
            "top3": [(p["job_category"], round(p["confidence"], 3)) for p in item["top_predictions"]],
            "why": [redact(e["token"]) for e in item["explanation"][:6]],
        }
        for item in comparison
    }


def runner(models_dir, features, resume_text, redact):
    with mock.patch.object(registry, "MODELS_DIR", models_dir), \
         mock.patch.object(registry, "METRICS_PATH", models_dir / "metrics.json"):
        registry.reset()
        comparison = JobPredictor.compare(resume_text=resume_text, top_n=3, k=8, **features)
    registry.reset()
    return summarise(comparison, redact)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--before", required=True)
    ap.add_argument("--after", required=True)
    ap.add_argument("--resume-id", type=int)
    ap.add_argument("--skills", default="")
    ap.add_argument("--redact", default="")
    ap.add_argument("--out")
    args = ap.parse_args()

    sets = {"before": ROOT / args.before, "after": ROOT / args.after}
    redact = redactor({w.strip().lower() for w in args.redact.split(",") if w.strip()})
    report = {"location_counterfactual": {}, "stored_upload": {}}

    with open(DEMO_PDF, "rb") as f:
        demo_text = convert(f)
    cases = {
        "demo_resume": (insights.extract(parse(demo_text)), demo_text),
        "thin_profile": ({"skills": "python numpy machine learning html qa",
                          "education": "Bachelor's in Computer Science", "experience": ""}, ""),
    }
    for case, (features, text) in cases.items():
        for name, d in sets.items():
            plain = runner(d, features, text, redact)
            moved = runner(d, features, text + LOCATION, redact)
            report["location_counterfactual"].setdefault(case, {})[name] = {
                key: {"plain": plain[key]["top3"][0], "with_location": moved[key]["top3"][0],
                      "changed": plain[key]["top3"][0][0] != moved[key]["top3"][0][0],
                      "probability_shift": round(moved[key]["top3"][0][1] - plain[key]["top3"][0][1], 3)}
                for key in plain
            }

    if args.resume_id:
        db = settings.DATABASES["default"]
        db["NAME"] = f"file:{db['NAME']}?mode=ro"
        db.setdefault("OPTIONS", {})["uri"] = True
        from resume.models import Resume

        resume = Resume.objects.get(id=args.resume_id)
        upload_features = insights.extract(parse(resume.rawText))
        skills = [s.strip() for s in args.skills.split(",") if s.strip()]
        for name, d in sets.items():
            entry = {"upload": runner(d, upload_features, resume.rawText, redact)}
            if skills:
                entry["what_if"] = runner(d, insights.stored(resume, skills), "", redact)
                entry["what_if_skills"] = skills
            report["stored_upload"][name] = entry

    text = json.dumps(report, indent=2, ensure_ascii=False)
    print(text)
    if args.out:
        Path(args.out).write_text(text, encoding="utf-8")
        print(f"\nSaved -> {args.out}")


if __name__ == "__main__":
    main()
