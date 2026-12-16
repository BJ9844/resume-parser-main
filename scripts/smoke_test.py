"""
End-to-end smoke test with the REAL trained models (media/models/).

Uses a throwaway SQLite database and media folder, so the project's own
db.sqlite3 and uploads are never touched. Prints what each step returned and
saves a JSON transcript for the portfolio evidence folder.

    venv\\Scripts\\python scripts\\smoke_test.py [--out ../docs/evidence/nlp/smoke_test.json]
"""

import argparse
import json
import os
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("DJANGO_SETTINGS_MODULE", "resume_parser.settings")

TMP = Path(tempfile.mkdtemp(prefix="smoke_"))

from django.conf import settings  # noqa: E402

settings.DATABASES["default"]["NAME"] = str(TMP / "smoke.sqlite3")
settings.MEDIA_ROOT = str(TMP / "media")
settings.ALLOWED_HOSTS = ["testserver", "localhost"]

import django  # noqa: E402

django.setup()

from django.core.management import call_command  # noqa: E402
from django.test import Client  # noqa: E402


def short(comparison):
    return [
        {
            "model": c["model_key"],
            "top3": [(p["job_category"], round(p["confidence"], 3)) for p in c["top_predictions"]],
            "why": [w["token"] for w in c["explanation"][:6]],
        }
        for c in comparison
    ]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="")
    args = parser.parse_args()

    call_command("migrate", verbosity=0)
    client = Client()
    transcript = {}

    r = client.get("/")
    assert r.status_code == 200, r.status_code
    transcript["home_status"] = r.status_code

    r = client.post("/users/register/", {
        "username": "demo_user", "email": "demo@example.com", "password": "demo-pass-12345",
        "fullname": "Demo User",
    })
    transcript["register_redirect"] = r.get("Location")

    for name in ("demo_resume.pdf", "demo_resume_hybrid.pdf"):
        with open(ROOT / "static" / "home" / "resume" / name, "rb") as fh:
            r = client.post("/upload-resume/", {"resume": fh, "model": "logreg"})
        assert r.status_code == 200, r.content
        data = r.json()
        transcript[name] = {
            "skills": data["extracted_data"]["skills"],
            "agreement": data["agreement"],
            "comparison": short(data["comparison"]),
        }
        resume_id = data["resume_id"]

    # What-if on the hybrid resume: tell the story with design skills only, then with code skills only.
    for label, skills in (("design_only", ["figma", "wireframing", "prototyping", "user research", "adobe xd"]),
                          ("code_only", ["javascript", "react", "html", "css"])):
        r = client.post("/upload-resume/update-prediction/",
                        data=json.dumps({"resume_id": resume_id, "selected_skills": skills, "model": "logreg"}),
                        content_type="application/json")
        assert r.status_code == 200, r.content
        data = r.json()
        transcript[f"what_if_{label}"] = {"skills": skills, "agreement": data["agreement"],
                                          "comparison": short(data["comparison"])}

    r = client.get("/dashboard/")
    transcript["dashboard_status"] = r.status_code
    r = client.get("/dashboard/data/")
    payload = r.json()
    transcript["dashboard_summary"] = {
        "user": payload["user"],
        "runs": [(x["index"], x["kind"], x["majority_label"], f'{x["agree"]}/{x["total"]}') for x in payload["runs"]],
        "latest_label": payload["latest"]["label"],
        "alignment": payload["latest"]["alignment"],
    }

    other = Client()
    r = other.post("/upload-resume/update-prediction/",
                   data=json.dumps({"resume_id": resume_id, "selected_skills": ["python"]}),
                   content_type="application/json")
    transcript["guest_access_to_user_resume_status"] = r.status_code

    print(json.dumps(transcript, indent=2))
    if args.out:
        Path(args.out).write_text(json.dumps(transcript, indent=2), encoding="utf-8")
        print("saved", args.out)


if __name__ == "__main__":
    main()
