"""
Before/after test for the identity-scrub fix (03 Dec 2026).

Runs two model sets (e.g. the previous "masked" models and the new
"scrubbed" ones) through the app's real input path (pdf_parser ->
insights.resume_features / features_from_db -> JobPredictor.compare_all) on:

1. A location counterfactual: the fictional demo resume, as-is and with
   " Based in Kathmandu, Nepal." appended. A fair model should not change.
2. Optionally, a stored upload (--resume-id): its first reading and a
   what-if reading with the given --skills. The database is opened
   read-only and nothing is written.

Explanation words that are place or family names, plus any extra --redact
words, are printed as placeholders so real-person details never reach the
output or the evidence file.

    venv\\Scripts\\python scripts\\bias_retest.py --before media/models_v3_backup --after media/models \\
        [--resume-id 2 --skills "python,numpy,machine learning,html,qa" --redact word1,word2] [--out file.json]
"""

import argparse
import json
import os
import sys
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("DJANGO_SETTINGS_MODULE", "resume_parser.settings")

import django  # noqa: E402

django.setup()

from django.conf import settings  # noqa: E402

from resume.ml import registry  # noqa: E402
from resume.ml.identity_terms import IDENTITY_TERMS  # noqa: E402
from resume.ml.predictor import JobPredictor  # noqa: E402
from resume.services import insights  # noqa: E402
from resume.services.pdf_parser import extract_text_from_pdf, parse_resume_text  # noqa: E402

DEMO_PDF = ROOT / "static" / "home" / "resume" / "demo_resume.pdf"
LOCATION = " Based in Kathmandu, Nepal."


def redactor(extra: set[str]):
    def redact(token: str) -> str:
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


def run_with(models_dir: Path, features: dict, resume_text: str, redact):
    with mock.patch.object(registry, "MODELS_DIR", models_dir), \
         mock.patch.object(registry, "METRICS_PATH", models_dir / "metrics.json"):
        registry.clear_cache()
        comparison = JobPredictor.compare_all(resume_text=resume_text, top_n=3, k=8, **features)
    registry.clear_cache()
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

    # 1. Location counterfactual on the fictional demo resume.
    with open(DEMO_PDF, "rb") as f:
        demo_text = extract_text_from_pdf(f)
    cases = {
        # The full fictional demo resume (rich evidence).
        "demo_resume": (insights.resume_features(parse_resume_text(demo_text)), demo_text),
        # A thin profile, like a what-if with only a few skills kept.
        "thin_profile": ({"skills": "python numpy machine learning html qa",
                          "education": "Bachelor's in Computer Science", "experience": ""}, ""),
    }
    for case, (features, text) in cases.items():
        for name, d in sets.items():
            plain = run_with(d, features, text, redact)
            moved = run_with(d, features, text + LOCATION, redact)
            report["location_counterfactual"].setdefault(case, {})[name] = {
                key: {"plain": plain[key]["top3"][0], "with_location": moved[key]["top3"][0],
                      "changed": plain[key]["top3"][0][0] != moved[key]["top3"][0][0],
                      "probability_shift": round(moved[key]["top3"][0][1] - plain[key]["top3"][0][1], 3)}
                for key in plain
            }

    # 2. A stored upload, read-only.
    if args.resume_id:
        db = settings.DATABASES["default"]
        db["NAME"] = f"file:{db['NAME']}?mode=ro"
        db.setdefault("OPTIONS", {})["uri"] = True
        from resume.models import Resume

        resume = Resume.objects.get(id=args.resume_id)
        upload_features = insights.resume_features(parse_resume_text(resume.rawText))
        skills = [s.strip() for s in args.skills.split(",") if s.strip()]
        for name, d in sets.items():
            entry = {"upload": run_with(d, upload_features, resume.rawText, redact)}
            if skills:
                entry["what_if"] = run_with(d, insights.features_from_db(resume, skills), "", redact)
                entry["what_if_skills"] = skills
            report["stored_upload"][name] = entry

    text = json.dumps(report, indent=2, ensure_ascii=False)
    print(text)
    if args.out:
        Path(args.out).write_text(text, encoding="utf-8")
        print(f"\nSaved -> {args.out}")


if __name__ == "__main__":
    main()
