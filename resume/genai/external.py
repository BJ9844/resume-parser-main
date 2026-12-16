"""
external.py

An outside check: how do models trained on Ndataset_1 read resumes from a
different source?

    venv\\Scripts\\python -m resume.genai.external --systems classifiers,flan_tuned

Data: sukhrobnurali/resume-parsing-vision (CC-BY-4.0, synthetic), validation
and test splits, text only. Download them into
datasets/external/resume-parsing-vision/ (see the README). Needs pyarrow.

The set's role is written inside every resume, so it is masked before reading.
ROLE_MAP was written on 11 Dec 2026, before any model had read these resumes.
A prediction counts as correct if it is any of the listed titles.
"""

from __future__ import annotations

import argparse
import json
import re
import time

from ..ml import registry
from ..ml.preprocessing import scrub_identity
from ..ml.train_model import DEFAULT_EVIDENCE_DIR, PROJECT_ROOT
from .data import GENAI_DIR, format_reading_text, load_splits
from .evaluate import bootstrap_interval

EXTERNAL_DIR = PROJECT_ROOT / "datasets" / "external" / "resume-parsing-vision"

_SUPPORT = ["IT Support Officer", "IT Support Engineer", "Technical Support Engineer", "Help Desk Engineer"]
_SECURITY = ["Security Engineer", "Information Security Analyst", "Cybersecurity Analyst"]

ROLE_MAP: dict[str, list[str]] = {
    "Architect": ["Software Architect", "Enterprise Architect", "Solutions Architect"],
    "Automated QA": ["Automation Test Engineer", "SDET (Software Development Engineer in Test)"],
    "Backend Developer": ["Backend Developer"],
    "Business Analyst": ["Business Analyst"],
    "Cloud Engineer": ["Cloud Engineer"],
    "Cloud Specialist": ["Cloud Engineer", "Cloud Administrator"],
    "DB Administrator": ["Database Administrator (DBA)", "Oracle DBA"],
    "Data Analyst": ["Data Analyst"],
    "Data Scientist": ["Data Scientist"],
    "Data Specialist": ["Data Analyst", "Data Engineer"],
    "DevOps": ["DevOps Engineer"],
    "DevOps Engineer": ["DevOps Engineer"],
    "Developer": ["Software Developer", "Software Engineer"],
    "Frontend Developer": ["Frontend Developer"],
    "Full Stack Developer": ["Full Stack Developer"],
    "Machine Learning Engineer": ["Machine Learning Engineer", "AI/ML Engineer"],
    "Manual QA": ["Manual QA Engineer"],
    "Mobile Developer(IOS/Android)": ["Mobile App Developer", "iOS Developer", "Android Developer"],
    "Networking Specialist": ["Network Engineer", "Network Administrator"],
    "Product Owner": ["Product Owner"],
    "Project Manager": ["Project Manager", "Technical Project Manager"],
    "Quality Assurance (QA) Engineer": ["QA Engineer", "QA Analyst"],
    "Scrum Master": ["Scrum Master"],
    "Security Specialist": _SECURITY,
    "Software Tester": ["Software Test Engineer", "QA Engineer", "Manual QA Engineer"],
    "Solution Architect": ["Solutions Architect"],
    "Support Specialist": _SUPPORT,
    "System Administrator": ["System Administrator"],
    "Technical Writer": ["Technical Writer"],
    "UI / UX Designer": ["UI/UX Designer"],
}
# No fair equivalent among the 151 titles, so these rows are left out:
UNMAPPED = ("Integration Specialist", "System Analyst")


def mask_titles(text: str, titles: list[str]) -> str:
    """Remove each title, allowing different spacing and line breaks."""
    for title in sorted(titles, key=len, reverse=True):
        words = [re.escape(w) for w in re.findall(r"\w+|[^\w\s]", title)]
        text = re.sub(r"\s*".join(words), " ", text, flags=re.IGNORECASE)
    return re.sub(r"[ \t]{2,}", " ", text).strip()


def load_rows() -> list[dict]:
    import pyarrow.parquet as pq

    rows = []
    for split in ("validation", "test"):
        path = EXTERNAL_DIR / f"{split}.parquet"
        rows += pq.ParquetFile(path).read(columns=["resume_text", "desired_position"]).to_pylist()
    out = []
    for row in rows:
        role = row["desired_position"]
        if role in ROLE_MAP:
            masked = mask_titles(row["resume_text"], [role, *ROLE_MAP[role]])
            out.append({"role": role, "accept": ROLE_MAP[role], "text": scrub_identity(masked)})
    return out


def _score(rows: list[dict], tops: list[list[str]]) -> dict:
    first = [bool(t) and t[0] in r["accept"] for r, t in zip(rows, tops)]
    top3 = [any(g in r["accept"] for g in t[:3]) for r, t in zip(rows, tops)]
    return {
        "n": len(rows),
        "accuracy": round(sum(first) / len(rows), 4),
        "accuracy_ci95": bootstrap_interval(first),
        "top3_accuracy": round(sum(top3) / len(rows), 4),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Outside check on a second resume source.")
    parser.add_argument("--systems", default="classifiers", help="classifiers, flan_tuned, flan_base")
    args = parser.parse_args()

    rows = load_rows()
    path = GENAI_DIR / "external.json"
    report = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {"systems": {}}
    report.update(dataset="sukhrobnurali/resume-parsing-vision v1.0 (CC-BY-4.0)", rows=len(rows),
                  unmapped_roles=list(UNMAPPED))

    for system in args.systems.split(","):
        if system == "classifiers":
            for key in registry.MODEL_SPECS:
                model = registry.load_from_path(key, registry.model_path(key))
                report["systems"][key] = _score(rows, [[g["label"] for g in model.predict_top(r["text"], 3)] for r in rows])
        else:
            from .flan import BASE_MODEL, TUNED_DIR, FlanReader

            reader = FlanReader(BASE_MODEL if system == "flan_base" else TUNED_DIR)
            labels = sorted({r["job_category"] for r in load_splits()[0]})
            texts = [format_reading_text(resume_text=r["text"]) for r in rows]
            report["systems"][system] = _score(rows, [[t for t, _ in g] for g in reader.rank(texts, labels, k=3)])

    GENAI_DIR.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    DEFAULT_EVIDENCE_DIR.mkdir(parents=True, exist_ok=True)
    (DEFAULT_EVIDENCE_DIR / f"genai_external_{time.strftime('%Y-%m-%d_%H%M')}.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8")
    for key, result in report["systems"].items():
        print(key, result)


if __name__ == "__main__":
    main()
