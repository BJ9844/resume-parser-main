"""
service.py

What the web app uses. Both models run on this computer; no resume text is sent
anywhere. If PyTorch or a model is missing, the app says so and carries on.
"""

from __future__ import annotations

import importlib.util
import threading

from ..ml import registry
from ..services import insights
from ..services.pdf_parser import parse_resume_text
from .data import GENAI_DIR, format_reading_text

TUNED_DIR = GENAI_DIR / "flan_t5_small"

_lock = threading.Lock()  # one generation at a time on a small machine
_models: dict[str, object] = {}


def _libraries_installed() -> bool:
    return all(importlib.util.find_spec(name) for name in ("torch", "transformers"))


def _explainer_downloaded() -> bool:
    """True only if the explanation model is already on disk (never download mid-request)."""
    from .llm import LLM_MODEL, LOCAL_DIR

    if (LOCAL_DIR / "model.safetensors").exists():
        return True
    from huggingface_hub import try_to_load_from_cache

    return all(
        isinstance(try_to_load_from_cache(LLM_MODEL, name), str)
        for name in ("config.json", "model.safetensors")
    )


def status() -> dict:
    installed = _libraries_installed()
    return {
        "writer": installed and (TUNED_DIR / "config.json").exists(),
        "explainer": installed and _explainer_downloaded(),
    }


def titles() -> list[str]:
    return sorted(registry.load_metrics().get("dataset_stats", {}).get("category_counts", {}))


def reading_text_for(raw_text: str) -> str:
    skills = parse_resume_text(raw_text).get("skills", [])
    return format_reading_text(skills=", ".join(skills), resume_text=raw_text)


def write_titles(raw_text: str) -> list[dict]:
    """Top 3 titles written by the fine-tuned FLAN-T5."""
    with _lock:
        if "writer" not in _models:
            from .flan import FlanReader

            _models["writer"] = FlanReader(TUNED_DIR)
        ranked = _models["writer"].rank([reading_text_for(raw_text)], titles(), k=3)[0]
    return [{"job_category": title, "share": round(share, 4)} for title, share in ranked]


def explain(raw_text: str) -> dict:
    """A title, quoted evidence (each checked against the resume) and a reason."""
    with _lock:
        if "explainer" not in _models:
            from .llm import LocalLLMReader

            _models["explainer"] = LocalLLMReader()
        result = _models["explainer"].read(reading_text_for(raw_text), titles())
    reading = {key: result[key] for key in ("title", "valid", "evidence", "why", "seconds")}
    # Facts from the training data, not written by the model: how this person's
    # skills compare with those typical of the title it chose.
    if reading["valid"]:
        skills = parse_resume_text(raw_text).get("skills", [])
        fit = insights.skill_alignment(skills, reading["title"])
        reading["skill_fit"] = {"have": fit["shared"], "missing": fit["missing"]}
    return reading
