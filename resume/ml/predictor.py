"""
predictor.py

Thin facade over the model registry used by the views.

    JobPredictor("logreg").predict_top_jobs(resume_text=..., skills=..., ...)
    JobPredictor.compare_all(...)   # every trained model on the same resume

Models are trained by `python -m resume.ml.train_model`. This file does not
train anything; it only loads the cached models and predicts.
"""

from __future__ import annotations

from . import registry
from .preprocessing import combine_feature_text, scrub_identity


def _clamp(value: float, low: float = 0.0, high: float = 0.99) -> float:
    return max(low, min(high, float(value)))


class JobPredictor:
    def __init__(self, model_key: str | None = None):
        self.model_key = model_key if model_key in registry.MODEL_SPECS else registry.default_model_key()
        self.model = registry.get_model(self.model_key)
        self.ready = self.model is not None
        metrics = registry.load_metrics().get("models", {}).get(self.model_key, {})
        self.model_accuracy = float(metrics.get("accuracy", 0.0))
        self.model_macro_f1 = float(metrics.get("macro_f1", 0.0))

    @property
    def model_name(self) -> str:
        return registry.MODEL_SPECS[self.model_key]["name"]

    @staticmethod
    def feature_text(resume_text="", skills="", education="", experience="") -> str:
        text = combine_feature_text(
            resume_text=resume_text, skills=skills, education=education, experience=experience
        )
        # Models trained on the "scrubbed" variant never saw places, family
        # names or contact details, so uploads must be scrubbed the same way.
        if registry.load_metrics().get("input_scrub"):
            text = scrub_identity(text)
        return text

    def predict_top_jobs(self, resume_text="", skills="", education="", experience="", top_n=3):
        """Top-N job categories, most likely first.

        Each item has job_category, confidence (the model's real probability,
        capped at 99% so the UI never claims certainty) and display_confidence
        (softened for Naive Bayes, identical for the other models).
        """
        if not self.ready:
            return [{"job_category": "Not Trained", "confidence": 0.0, "display_confidence": 0.0}]

        text = self.feature_text(resume_text, skills, education, experience)
        if not text.strip():
            return [{"job_category": "Uncertain", "confidence": 0.0, "display_confidence": 0.0}]

        return [
            {
                "job_category": r["label"],
                "confidence": _clamp(r["score"]),
                "display_confidence": _clamp(r["display_score"], high=1.0),
            }
            for r in self.model.predict_top(text, n=top_n)
        ]

    def explain(self, label, resume_text="", skills="", education="", experience="", k=8):
        """Words that pushed this model towards `label` (strongest first)."""
        if not self.ready or not label:
            return []
        text = self.feature_text(resume_text, skills, education, experience)
        return self.model.explain(text, label, k=k)

    @classmethod
    def compare_all(cls, resume_text="", skills="", education="", experience="", top_n=3, k=8) -> list[dict]:
        """Run every trained model on the same resume (the 'how do models disagree' view)."""
        results = []
        for meta in registry.available_models():
            predictor = cls(meta["key"])
            top = predictor.predict_top_jobs(resume_text, skills, education, experience, top_n=top_n)
            best = top[0]["job_category"] if top else ""
            results.append({
                "model_key": meta["key"],
                "model_name": meta["name"],
                "model_short": meta["short"],
                "model_accuracy": meta["accuracy"],
                "model_macro_f1": meta["macro_f1"],
                "top_predictions": top,
                "explanation": predictor.explain(best, resume_text, skills, education, experience, k=k),
            })
        return results
