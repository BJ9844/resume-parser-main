"""
train_model.py

Trains every swappable model on the same data and split, measures label
leakage, and writes all the metrics the app and dashboard need.

Run from the project root:

    venv\\Scripts\\python -m resume.ml.train_model
    venv\\Scripts\\python -m resume.ml.train_model --dataset datasets/Ndataset_1.csv --deploy scrubbed

Two data "variants" are trained and compared:

* raw    - resume text exactly as in the dataset. The synthetic rows contain
           the answer (job title) inside the text ("Pamela Garcia - Technical
           Writer based in ..."), so models can take a shortcut.
* masked - the identity sentence is stripped and every mention of the job
           title is removed, so models must learn from skills, experience and
           education instead.
* scrubbed - masked, plus every place name, family name and contact detail
           removed (preprocessing.scrub_identity). Added 03 Dec 2026 after a
           real CV was re-labelled ".NET Developer" because of "Nepal". When
           deployed, the app applies the same scrub to every upload.

We also evaluate raw-trained models on the masked test set. This shows how
much each model collapses when the shortcut disappears.

Only the --deploy variant's models are saved to media/models/ for the app.
All results are written to media/models/metrics.json and mirrored to
../docs/evidence/nlp/ for the portfolio.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import random
import statistics
import sys
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

from .clean_dataset import split_and_clean_skills, text_fingerprint
from .naive_bayes import NaiveBayesClassifier
from .preprocessing import (
    combine_feature_text,
    contains_label,
    mask_label,
    scrub_identity,
    strip_identity_sentence,
    tokenize,
)
from .registry import METRICS_PATH, MODEL_SPECS, MODELS_DIR

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATASET = "datasets/Ndataset_1.csv"
DEFAULT_EVIDENCE_DIR = PROJECT_ROOT.parent / "docs" / "evidence" / "nlp"

TRAIN_RATIO = 0.8
SEED = 42
TOP_CONFUSIONS = 15
VARIANTS = ("raw", "masked", "scrubbed")
# Location-sensitivity probe: appended to every test resume; a fair model's
# answer should not change because of where the person lives.
LOCATION_PROBE = " Based in Kathmandu, Nepal."
SKILLS_PER_CATEGORY = 10


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------

def load_dataset(path: str | Path) -> list[dict]:
    """Load dataset rows that have both a label and resume text."""
    csv.field_size_limit(10**9)
    with open(path, "r", encoding="utf-8", newline="") as file:
        reader = csv.DictReader(file)
        return [row for row in reader if row.get("job_category") and row.get("resume_text")]


def deduplicate(rows: list[dict]) -> tuple[list[dict], int]:
    """Drop rows whose resume text is identical (after normalising whitespace/case).

    Duplicates must be removed BEFORE splitting, otherwise the same resume can
    land in both train and test and inflate accuracy.
    """
    seen: set[str] = set()
    unique = []
    for row in rows:
        fp = text_fingerprint(row["resume_text"])
        if fp in seen:
            continue
        seen.add(fp)
        unique.append(row)
    return unique, len(rows) - len(unique)


def prepare_text(row: dict, variant: str = "raw") -> str:
    """Combine resume fields into one feature string for a given variant."""
    resume_text = row.get("resume_text", "")
    experience = row.get("experience", "")
    if variant in ("masked", "scrubbed"):
        label = row["job_category"]
        resume_text = mask_label(strip_identity_sentence(resume_text), label)
        experience = mask_label(experience, label)
    text = combine_feature_text(
        resume_text=resume_text,
        skills=row.get("skills", ""),
        education=row.get("education", ""),
        experience=experience,
    )
    return scrub_identity(text) if variant == "scrubbed" else text


def location_flip_rate(trained: "_Trained", X_test: list[str], scrub: bool) -> float:
    """Share of test resumes whose top prediction changes when a home town is added.

    For a scrubbed model the probe is scrubbed too (exactly as the app does at
    prediction time), so its rate is 0 by construction; that is the point.
    """
    probed = [x + LOCATION_PROBE for x in X_test]
    if scrub:
        probed = [scrub_identity(x) for x in probed]
    before = trained.predict(X_test)
    after = trained.predict(probed)
    return round(sum(a != b for a, b in zip(before, after)) / max(len(X_test), 1), 4)


def split_rows(rows: list[dict]) -> tuple[list[dict], list[dict]]:
    shuffled = list(rows)
    random.Random(SEED).shuffle(shuffled)
    cut = int(len(shuffled) * TRAIN_RATIO)
    return shuffled[:cut], shuffled[cut:]


def dataset_statistics(rows: list[dict], raw_count: int, duplicates: int) -> dict:
    """Descriptive statistics shown on the dashboard's 'dataset lens' panel."""
    category_counts = Counter(r["job_category"] for r in rows)
    leaked = sum(contains_label(r["resume_text"], r["job_category"]) for r in rows)
    identity = sum(strip_identity_sentence(r["resume_text"]) != r["resume_text"].strip() for r in rows)

    skills_overall: Counter[str] = Counter()
    skills_by_category: dict[str, Counter[str]] = defaultdict(Counter)
    skill_counts = []
    for r in rows:
        skills = split_and_clean_skills(r.get("skills", ""))
        skill_counts.append(len(skills))
        skills_overall.update(skills)
        skills_by_category[r["job_category"]].update(skills)

    text_lengths = [len(r["resume_text"]) for r in rows]
    nepal = sum("nepal" in r["resume_text"].lower() for r in rows)
    education_counts = Counter((r.get("education") or "Unknown").strip() or "Unknown" for r in rows)

    return {
        "rows_in_file": raw_count,
        "duplicates_removed": duplicates,
        "rows_used": len(rows),
        "n_categories": len(category_counts),
        "category_counts": dict(category_counts.most_common()),
        "category_count_min": min(category_counts.values()),
        "category_count_max": max(category_counts.values()),
        "category_count_mean": round(statistics.mean(category_counts.values()), 1),
        "label_in_text_rate": round(leaked / len(rows), 4),
        "identity_sentence_rate": round(identity / len(rows), 4),
        "nepal_mention_rate": round(nepal / len(rows), 4),
        "text_length_mean": round(statistics.mean(text_lengths), 1),
        "text_length_median": statistics.median(text_lengths),
        "skills_per_resume_mean": round(statistics.mean(skill_counts), 2),
        "top_skills": skills_overall.most_common(25),
        "top_education": education_counts.most_common(10),
        "skills_by_category": {
            cat: [s for s, _ in counter.most_common(SKILLS_PER_CATEGORY)]
            for cat, counter in sorted(skills_by_category.items())
        },
    }


# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------

def build_sklearn_pipeline(key: str):
    from sklearn.calibration import CalibratedClassifierCV
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.naive_bayes import ComplementNB
    from sklearn.pipeline import Pipeline
    from sklearn.svm import LinearSVC

    # Same tokenizer as the hand-written model, so all models "see" the same words.
    tfidf = TfidfVectorizer(
        tokenizer=tokenize,
        lowercase=False,
        token_pattern=None,
        ngram_range=(1, 2),
        min_df=2,
        max_features=60000,
        sublinear_tf=True,
    )
    if key == "complement_nb":
        clf = ComplementNB(alpha=0.3)
    elif key == "logreg":
        clf = LogisticRegression(C=10.0, max_iter=2000)
    elif key == "linear_svc":
        clf = CalibratedClassifierCV(LinearSVC(C=0.5), method="sigmoid", cv=3)
    else:
        raise KeyError(key)
    return Pipeline([("tfidf", tfidf), ("clf", clf)])


class _Trained:
    """A trained model plus a uniform predict() for evaluation."""

    def __init__(self, key, model):
        self.key = key
        self.model = model

    def predict(self, texts: list[str]) -> list[str]:
        if self.key == "nb_scratch":
            return [p["label"] for p in self.model.predict(texts)]
        return [str(p) for p in self.model.predict(texts)]

    def predict_topk(self, texts: list[str], k: int = 3) -> list[list[str]]:
        """The k most likely labels per text (the UI always shows a top 3)."""
        if self.key == "nb_scratch":
            return [[str(r["label"]) for r in row] for row in self.model.predict_top(texts, top_n=k)]
        import numpy as np

        proba = self.model.predict_proba(texts)
        classes = self.model.classes_
        order = np.argsort(-proba, axis=1)[:, :k]
        return [[str(classes[j]) for j in row] for row in order]

    def save(self, directory: Path) -> Path:
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / MODEL_SPECS[self.key]["file"]
        if self.key == "nb_scratch":
            self.model.save_model(str(path))
        else:
            import joblib

            joblib.dump(self.model, path, compress=3)
        return path


def train_one(key: str, X_train: list[str], y_train: list[str]) -> tuple[_Trained, float]:
    start = time.perf_counter()
    if key == "nb_scratch":
        model = NaiveBayesClassifier()
        model.train(X_train, y_train)
    else:
        model = build_sklearn_pipeline(key)
        model.fit(X_train, y_train)
    return _Trained(key, model), time.perf_counter() - start


def evaluate(trained: _Trained, X_test: list[str], y_test: list[str]) -> dict:
    from sklearn.metrics import accuracy_score, f1_score, precision_recall_fscore_support

    start = time.perf_counter()
    y_pred = trained.predict(X_test)
    predict_seconds = time.perf_counter() - start

    labels = sorted(set(y_test))
    _, _, f1s, support = precision_recall_fscore_support(y_test, y_pred, labels=labels, zero_division=0)
    confusions = Counter((a, p) for a, p in zip(y_test, y_pred) if a != p)
    top3 = trained.predict_topk(X_test, k=3)
    top3_accuracy = sum(actual in guesses for actual, guesses in zip(y_test, top3)) / max(len(y_test), 1)

    return {
        "accuracy": round(accuracy_score(y_test, y_pred), 4),
        "top3_accuracy": round(top3_accuracy, 4),
        "macro_f1": round(f1_score(y_test, y_pred, average="macro", zero_division=0), 4),
        "weighted_f1": round(f1_score(y_test, y_pred, average="weighted", zero_division=0), 4),
        "ms_per_resume": round(1000 * predict_seconds / max(len(X_test), 1), 3),
        "per_class_f1": {lab: round(float(f), 4) for lab, f in zip(labels, f1s)},
        "top_confusions": [
            {"actual": a, "predicted": p, "count": c}
            for (a, p), c in confusions.most_common(TOP_CONFUSIONS)
        ],
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def run(dataset: str, deploy_variant: str, keys: list[str], evidence_dir: Path | None) -> dict:
    dataset_path = Path(dataset)
    if not dataset_path.is_absolute():
        dataset_path = PROJECT_ROOT / dataset_path

    print(f"Loading {dataset_path.name} ...")
    raw_rows = load_dataset(dataset_path)
    rows, duplicates = deduplicate(raw_rows)
    stats = dataset_statistics(rows, len(raw_rows), duplicates)
    print(f"  rows in file        : {len(raw_rows)}")
    print(f"  duplicates removed  : {duplicates}")
    print(f"  rows used           : {len(rows)}  ({stats['n_categories']} categories)")
    print(f"  label-in-text rate  : {stats['label_in_text_rate']:.1%}")
    print(f"  identity sentence   : {stats['identity_sentence_rate']:.1%}")

    train_rows, test_rows = split_rows(rows)
    y_train = [r["job_category"] for r in train_rows]
    y_test = [r["job_category"] for r in test_rows]
    print(f"  train / test        : {len(train_rows)} / {len(test_rows)}")

    texts = {
        variant: (
            [prepare_text(r, variant) for r in train_rows],
            [prepare_text(r, variant) for r in test_rows],
        )
        for variant in VARIANTS
    }

    results: dict[str, dict] = {variant: {} for variant in VARIANTS}
    deployed_models: dict[str, _Trained] = {}

    for variant in VARIANTS:
        X_train, X_test = texts[variant]
        print(f"\n=== Variant: {variant} ===")
        for key in keys:
            trained, train_seconds = train_one(key, X_train, y_train)
            metrics = evaluate(trained, X_test, y_test)
            metrics["train_seconds"] = round(train_seconds, 2)
            if variant == "raw":
                # Shortcut test: a raw-trained model reading resumes that don't state the title.
                cross = evaluate(trained, texts["masked"][1], y_test)
                metrics["accuracy_on_masked_test"] = cross["accuracy"]
                metrics["macro_f1_on_masked_test"] = cross["macro_f1"]
            metrics["location_flip_rate"] = location_flip_rate(trained, X_test, scrub=variant == "scrubbed")
            results[variant][key] = metrics
            extra = f" | location flips {metrics['location_flip_rate']:.1%}"
            if variant == "raw":
                extra += f" | on masked test: acc {metrics['accuracy_on_masked_test']:.3f}"
            print(
                f"  {key:<14} acc {metrics['accuracy']:.3f}  top3 {metrics['top3_accuracy']:.3f}  macroF1 {metrics['macro_f1']:.3f}"
                f"  train {train_seconds:6.1f}s{extra}"
            )
            if variant == deploy_variant:
                deployed_models[key] = trained

    for key, trained in deployed_models.items():
        path = trained.save(MODELS_DIR)
        print(f"Saved {key} -> {path.relative_to(PROJECT_ROOT)}")

    deployed = results[deploy_variant]
    default_model = max(deployed, key=lambda k: deployed[k]["macro_f1"])

    payload = {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "dataset": dataset_path.name,
        "split": {"train_ratio": TRAIN_RATIO, "seed": SEED, "train": len(train_rows), "test": len(test_rows)},
        "deployed_variant": deploy_variant,
        # Tells the predictor to apply the same identity scrub to uploads.
        "input_scrub": deploy_variant == "scrubbed",
        "default_model": default_model,
        "models": deployed,
        "variants": {
            variant: {
                key: {k: v for k, v in m.items() if k not in ("per_class_f1",)}
                for key, m in by_key.items()
            }
            for variant, by_key in results.items()
        },
        "dataset_stats": stats,
        "baseline_note": "Original hand-written NB (notebooks/model_evaluation.ipynb, Ndataset.csv - now archived, "
                         "no dedup, raw text): accuracy 0.702, macro-F1 0.691.",
    }

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    METRICS_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nWrote {METRICS_PATH.relative_to(PROJECT_ROOT)} (default model: {default_model})")

    if evidence_dir:
        evidence_dir.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now().strftime("%Y-%m-%d_%H%M")
        evidence_path = evidence_dir / f"training_{stamp}.json"
        evidence_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"Evidence copy -> {evidence_path}")

    return payload


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Train and compare all job-category models.")
    parser.add_argument("--dataset", default=DEFAULT_DATASET)
    parser.add_argument("--deploy", choices=list(VARIANTS), default="scrubbed",
                        help="Which variant's models are saved for the app (default: scrubbed).")
    parser.add_argument("--models", default=",".join(MODEL_SPECS),
                        help="Comma-separated subset of: " + ", ".join(MODEL_SPECS))
    parser.add_argument("--evidence-dir", default=str(DEFAULT_EVIDENCE_DIR),
                        help="Where to mirror metrics for the portfolio ('' to skip).")
    args = parser.parse_args(argv)

    keys = [k.strip() for k in args.models.split(",") if k.strip()]
    unknown = [k for k in keys if k not in MODEL_SPECS]
    if unknown:
        sys.exit(f"Unknown model(s): {unknown}")

    run(args.dataset, args.deploy, keys, Path(args.evidence_dir) if args.evidence_dir else None)


if __name__ == "__main__":
    os.environ.setdefault("PYTHONHASHSEED", "0")
    main()
