"""
evaluate.py

Runs classical and generative systems over the same held-out resumes.

    venv\\Scripts\\python -m resume.genai.evaluate --systems classifiers,flan_tuned,flan_base
    venv\\Scripts\\python -m resume.genai.evaluate --systems llm_zero,llm_few

Predictions are saved per system in media/genai/predictions/ (a stopped run
continues where it left off). The report is rebuilt from whatever is saved, on
two sets of rows: each system's own, and the sample that every system has read.

The saved v4 classifiers are loaded as they are; nothing here retrains them.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import time

from ..ml import registry
from ..ml.train_model import DEFAULT_EVIDENCE_DIR, LOCATION_PROBE, SEED, prepare_text
from .data import GENAI_DIR, fixed_sample, load_splits, reading_text

PREDICTIONS_DIR = GENAI_DIR / "predictions"
METRICS_PATH = GENAI_DIR / "metrics.json"
FLIP_ROWS = 100
BOOTSTRAPS = 1000
SYSTEMS = ("classifiers", "flan_base", "flan_tuned", "llm_zero", "llm_few")


def bootstrap_interval(correct: list[bool]) -> list[float]:
    """95% percentile interval for accuracy."""
    rng = random.Random(SEED)
    n = len(correct)
    means = sorted(sum(rng.choices(correct, k=n)) / n for _ in range(BOOTSTRAPS))
    return [round(means[int(0.025 * BOOTSTRAPS)], 4), round(means[int(0.975 * BOOTSTRAPS) - 1], 4)]


def score(records: list[dict]) -> dict:
    from sklearn.metrics import f1_score

    if not records:
        return {}
    n = len(records)
    gold = [r["gold"] for r in records]
    first = [r["top"][0] if r["top"] else "" for r in records]
    correct = [p == g for p, g in zip(first, gold)]
    out = {
        "n": n,
        "accuracy": round(sum(correct) / n, 4),
        "accuracy_ci95": bootstrap_interval(correct),
        "macro_f1": round(f1_score(gold, first, labels=sorted(set(gold)), average="macro", zero_division=0), 4),
        "seconds_per_resume": round(sum(r["seconds"] for r in records) / n, 3),
    }
    if any(len(r["top"]) > 1 for r in records):
        out["top3_accuracy"] = round(sum(r["gold"] in r["top"][:3] for r in records) / n, 4)
    if "valid" in records[0]:
        out["invalid_rate"] = round(sum(not r["valid"] for r in records) / n, 4)
    if "evidence" in records[0]:
        quotes = [q["found"] for r in records for q in r["evidence"]]
        out["quotes"] = len(quotes)
        out["quotes_found_rate"] = round(sum(quotes) / len(quotes), 4) if quotes else None
        out["no_quote_rate"] = round(sum(not r["evidence"] for r in records) / n, 4)
    flips = [r["flipped"] for r in records if "flipped" in r]
    if flips:
        out["location_flip_rate"] = round(sum(flips) / len(flips), 4)
    return out


def _load(system: str) -> list[dict]:
    path = PREDICTIONS_DIR / f"{system}.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else []


def _save(system: str, records: list[dict]) -> None:
    PREDICTIONS_DIR.mkdir(parents=True, exist_ok=True)
    (PREDICTIONS_DIR / f"{system}.json").write_text(json.dumps(records), encoding="utf-8")


def run_classifiers(rows: list[dict]) -> None:
    for key in registry.MODEL_SPECS:
        model = registry.load_from_path(key, registry.model_path(key))
        records = []
        for i, row in enumerate(rows):
            text = prepare_text(row, "scrubbed")
            start = time.perf_counter()
            top = [r["label"] for r in model.predict_top(text, n=3)]
            record = {"i": i, "gold": row["job_category"], "top": top, "seconds": time.perf_counter() - start}
            if i < FLIP_ROWS:
                record["flipped"] = model.predict_top(text + LOCATION_PROBE, n=1)[0]["label"] != top[0]
            records.append(record)
        _save(key, records)
        print(key, score(records), flush=True)


def run_flan(system: str, rows: list[dict], labels: list[str]) -> None:
    from .flan import BASE_MODEL, TUNED_DIR, FlanReader

    reader = FlanReader(BASE_MODEL if system == "flan_base" else TUNED_DIR)
    records = _load(system)
    texts = [reading_text(r) for r in rows]
    for start_i in range(len(records), len(rows), 16):
        batch = texts[start_i : start_i + 16]
        start = time.perf_counter()
        ranked = reader.rank(batch, labels, k=3)
        seconds = (time.perf_counter() - start) / len(batch)
        free = reader.generate(batch)
        for offset, (guesses, written) in enumerate(zip(ranked, free)):
            records.append({
                "i": start_i + offset,
                "gold": rows[start_i + offset]["job_category"],
                "top": [title for title, _ in guesses],
                "written": written,
                "valid": written in labels,
                "seconds": seconds,
            })
        if start_i < FLIP_ROWS:
            probed = reader.rank([t + LOCATION_PROBE for t in batch], labels, k=1)
            for record, other in zip(records[start_i:], probed):
                record["flipped"] = [t for t, _ in other] != record["top"][:1]
        _save(system, records)
        print(f"  {system}: {len(records)}/{len(rows)}", flush=True)


def run_llm(system: str, rows: list[dict], labels: list[str]) -> None:
    from .llm import LocalLLMReader, Retriever

    reader = LocalLLMReader()
    retriever = Retriever() if system == "llm_few" else None
    records = _load(system)
    for i in range(len(records), len(rows)):
        text = reading_text(rows[i])
        examples = retriever.similar(text) if retriever else ()
        result = reader.read(text, labels, examples)
        records.append({
            "i": i,
            "gold": rows[i]["job_category"],
            "top": [result["title"]],
            "valid": result["valid"],
            "evidence": result["evidence"],
            "why": result["why"],
            "raw": result["raw"],
            "seconds": result["seconds"],
        })
        _save(system, records)
        print(f"  {system}: {i + 1}/{len(rows)}  {result['seconds']}s  {result['title'][:40]!r}", flush=True)


def build_report(sample_size: int) -> dict:
    keys = [*registry.MODEL_SPECS, "flan_base", "flan_tuned", "llm_zero", "llm_few"]
    saved = {k: _load(k) for k in keys}
    saved = {k: v for k, v in saved.items() if v}
    shared = min((len(v) for v in saved.values()), default=0)
    report = {
        "seed": SEED,
        "test_sample": sample_size,
        "shared_rows": shared,
        "systems": {k: {"own_rows": score(v), "shared_rows": score(v[:shared])} for k, v in saved.items()},
    }
    GENAI_DIR.mkdir(parents=True, exist_ok=True)
    METRICS_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
    DEFAULT_EVIDENCE_DIR.mkdir(parents=True, exist_ok=True)
    evidence = DEFAULT_EVIDENCE_DIR / f"genai_metrics_{time.strftime('%Y-%m-%d_%H%M')}.json"
    evidence.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare classical and generative resume readers.")
    parser.add_argument("--systems", default="classifiers", help="comma-separated: " + ", ".join(SYSTEMS))
    parser.add_argument("--n", type=int, default=480, help="test resumes for classifiers and FLAN-T5")
    parser.add_argument("--llm-n", type=int, default=100, help="the first N of those, for the LLM")
    args = parser.parse_args()

    train_rows, _, test_rows = load_splits()
    rows = fixed_sample(test_rows, args.n)
    labels = sorted({r["job_category"] for r in train_rows})

    for system in [s.strip() for s in args.systems.split(",") if s.strip()]:
        if system == "classifiers":
            run_classifiers(rows)
        elif system in ("flan_base", "flan_tuned"):
            run_flan(system, rows, labels)
        elif system in ("llm_zero", "llm_few"):
            run_llm(system, rows[: args.llm_n], labels)
        else:
            parser.error(f"unknown system {system!r}")

    for key, result in build_report(args.n)["systems"].items():
        print(key, result["own_rows"])


if __name__ == "__main__":
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    main()
