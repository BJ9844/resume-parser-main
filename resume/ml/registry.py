"""
registry.py

One place that knows about every swappable job-category model.

Every model, whether hand-written or imported from scikit-learn, is wrapped
in the same small interface so the rest of the app (views, dashboard, tests)
never needs to know which one it is talking to:

    model.predict_top(text, n)      -> [{"label", "score", "display_score"}, ...]
    model.explain(text, label, k)   -> [{"token", "weight"}, ...]

"explain" answers the project's central question, "how did the AI read this
resume?", by listing the words that pushed the model towards a label,
relative to an average category.

Trained files live in media/models/ and are produced by
`python -m resume.ml.train_model`.
"""

from __future__ import annotations

import json
import math
import threading
from collections import Counter
from pathlib import Path

from .naive_bayes import NaiveBayesClassifier
from .preprocessing import tokenize

MODELS_DIR = Path(__file__).resolve().parents[2] / "media" / "models"
METRICS_PATH = MODELS_DIR / "metrics.json"

# key -> human-facing details. Order here is the order shown in the UI.
MODEL_SPECS: dict[str, dict] = {
    "nb_scratch": {
        "name": "Naive Bayes (hand-written)",
        "short": "NB (ours)",
        "file": "nb_scratch.pkl",
        "family": "scratch",
        "about": "Our own multinomial Naive Bayes, written without ML libraries. "
                 "Counts how often each word appears per job category.",
    },
    "complement_nb": {
        "name": "Complement Naive Bayes (scikit-learn)",
        "short": "Complement NB",
        "file": "complement_nb.joblib",
        "family": "sklearn",
        "about": "scikit-learn's Complement NB on TF-IDF features: a Naive Bayes "
                 "variant designed for text with many categories. Its percentages are "
                 "poorly calibrated (spread thinly over 151 titles), so read its ranking, "
                 "not its numbers.",
    },
    "logreg": {
        "name": "Logistic Regression (scikit-learn)",
        "short": "Logistic Reg.",
        "file": "logreg.joblib",
        "family": "sklearn",
        "about": "A linear model on TF-IDF word and word-pair features that learns "
                 "one weight per word per category.",
    },
    "linear_svc": {
        "name": "Linear SVM, calibrated (scikit-learn)",
        "short": "Linear SVM",
        "file": "linear_svc.joblib",
        "family": "sklearn",
        "about": "A linear Support Vector Machine on TF-IDF features. Raw SVM scores "
                 "are not probabilities, so they are calibrated with Platt scaling.",
    },
}

# Naive Bayes is extremely over-confident (99%/0%/0%). This "temperature"
# softens the numbers shown in the UI without changing the ranking.
NB_DISPLAY_TEMPERATURE = 10.0


# ---------------------------------------------------------------------------
# Wrappers
# ---------------------------------------------------------------------------

class ResumeModel:
    key: str
    name: str
    score_type: str = "probability"

    def predict_top(self, text: str, n: int = 3) -> list[dict]:
        raise NotImplementedError

    def explain(self, text: str, label: str, k: int = 8) -> list[dict]:
        raise NotImplementedError

    @property
    def labels(self) -> list[str]:
        raise NotImplementedError


class ScratchNBModel(ResumeModel):
    """Adapter around the hand-written NaiveBayesClassifier."""

    def __init__(self, key: str, nb: NaiveBayesClassifier):
        self.key = key
        self.name = MODEL_SPECS[key]["name"]
        self.nb = nb
        self._vocab_size = max(len(nb.vocabulary), 1)

    @property
    def labels(self) -> list[str]:
        return sorted(self.nb.class_priors)

    def predict_top(self, text: str, n: int = 3) -> list[dict]:
        results = self.nb.predict_top([text], top_n=n, display_temperature=NB_DISPLAY_TEMPERATURE)[0]
        return [
            {
                "label": str(r["label"]),
                "score": float(r["confidence"]),
                "display_score": float(r["display_confidence"]),
            }
            for r in results
        ]

    def _log_likelihood(self, token: str, label: str) -> float:
        count = self.nb.word_counts.get(label, {}).get(token, 0)
        total = self.nb.total_words_per_class.get(label, 0)
        return math.log((count + 1) / (total + self._vocab_size))

    def explain(self, text: str, label: str, k: int = 8) -> list[dict]:
        if label not in self.nb.class_priors:
            return []
        counts = Counter(tokenize(text))
        labels = list(self.nb.class_priors)
        contributions = []
        for token, count in counts.items():
            if token not in self.nb.vocabulary:
                continue  # unseen words carry no evidence
            target = self._log_likelihood(token, label)
            average = sum(self._log_likelihood(token, other) for other in labels) / len(labels)
            contributions.append((token, count * (target - average)))
        return _top_positive(contributions, k)


class SklearnModel(ResumeModel):
    """Adapter around a fitted scikit-learn Pipeline(tfidf -> classifier)."""

    def __init__(self, key: str, pipeline):
        self.key = key
        self.name = MODEL_SPECS[key]["name"]
        self.pipeline = pipeline
        self.vectorizer = pipeline.named_steps["tfidf"]
        self.classifier = pipeline.named_steps["clf"]
        self._feature_names = self.vectorizer.get_feature_names_out()
        self._weights = _class_weight_matrix(self.classifier)  # (n_classes, n_features) or None
        if self._weights is not None:
            # Centre each word's weight on the average category, so an
            # explanation means "pushes towards THIS label more than usual".
            self._weights = self._weights - self._weights.mean(axis=0, keepdims=True)

    @property
    def labels(self) -> list[str]:
        return [str(c) for c in self.classifier.classes_]

    def predict_top(self, text: str, n: int = 3) -> list[dict]:
        probabilities = self.pipeline.predict_proba([text])[0]
        ranked = sorted(zip(self.classifier.classes_, probabilities), key=lambda p: p[1], reverse=True)[:n]
        return [
            {"label": str(label), "score": float(p), "display_score": float(p)}
            for label, p in ranked
        ]

    def explain(self, text: str, label: str, k: int = 8) -> list[dict]:
        if self._weights is None:
            return []
        classes = list(self.classifier.classes_)
        if label not in classes:
            return []
        row = self._weights[classes.index(label)]
        x = self.vectorizer.transform([text]).tocoo()
        contributions = [
            (str(self._feature_names[j]), float(v * row[j]))
            for j, v in zip(x.col, x.data)
        ]
        return _top_positive(contributions, k)


def _class_weight_matrix(classifier):
    """Per-class, per-feature weights for the supported classifiers."""
    import numpy as np

    if hasattr(classifier, "calibrated_classifiers_"):  # CalibratedClassifierCV
        mats = [c.estimator.coef_ for c in classifier.calibrated_classifiers_ if hasattr(c.estimator, "coef_")]
        return np.mean(mats, axis=0) if mats else None
    if hasattr(classifier, "feature_log_prob_"):  # ComplementNB / MultinomialNB
        return np.asarray(classifier.feature_log_prob_, dtype=float)
    if hasattr(classifier, "coef_"):  # LogisticRegression, LinearSVC
        return np.asarray(classifier.coef_, dtype=float)
    return None


def _top_positive(contributions: list[tuple[str, float]], k: int) -> list[dict]:
    positive = [(t, w) for t, w in contributions if w > 0]
    positive.sort(key=lambda item: item[1], reverse=True)
    return [{"token": t, "weight": round(w, 4)} for t, w in positive[:k]]


# ---------------------------------------------------------------------------
# Loading + caching (each model is read from disk once per process)
# ---------------------------------------------------------------------------

_cache: dict[str, ResumeModel] = {}
_lock = threading.Lock()


def model_path(key: str, models_dir: Path | None = None) -> Path:
    return (models_dir or MODELS_DIR) / MODEL_SPECS[key]["file"]


def is_available(key: str) -> bool:
    return key in MODEL_SPECS and model_path(key).exists()


def available_models() -> list[dict]:
    """Model metadata for the UI, in display order, only for trained models."""
    metrics = load_metrics().get("models", {})
    out = []
    for key, spec in MODEL_SPECS.items():
        if not is_available(key):
            continue
        m = metrics.get(key, {})
        out.append({
            "key": key,
            "name": spec["name"],
            "short": spec["short"],
            "about": spec["about"],
            "accuracy": m.get("accuracy"),
            "macro_f1": m.get("macro_f1"),
        })
    return out


def default_model_key() -> str:
    preferred = load_metrics().get("default_model")
    if preferred and is_available(preferred):
        return preferred
    for key in MODEL_SPECS:
        if is_available(key):
            return key
    return "nb_scratch"


def load_from_path(key: str, path: Path) -> ResumeModel:
    if MODEL_SPECS[key]["family"] == "scratch":
        nb = NaiveBayesClassifier()
        nb.load_model(str(path))
        return ScratchNBModel(key, nb)
    import joblib

    return SklearnModel(key, joblib.load(path))


def get_model(key: str | None = None) -> ResumeModel | None:
    """Return a loaded model (cached), or None if it has not been trained."""
    key = key or default_model_key()
    if key not in MODEL_SPECS:
        raise KeyError(f"Unknown model '{key}'. Choose from: {', '.join(MODEL_SPECS)}")
    with _lock:
        if key in _cache:
            return _cache[key]
        path = model_path(key)
        if not path.exists():
            return None
        model = load_from_path(key, path)
        _cache[key] = model
        return model


def clear_cache() -> None:
    with _lock:
        _cache.clear()
    _metrics_cache.clear()


_metrics_cache: dict[str, dict] = {}


def load_metrics() -> dict:
    """metrics.json written by the training script ({} if missing/broken)."""
    if "data" in _metrics_cache:
        return _metrics_cache["data"]
    try:
        data = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    _metrics_cache["data"] = data
    return data
