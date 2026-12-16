"""
data.py

The rows and text that every system (classical and generative) is trained and
tested on, so that comparisons are like for like.

* Same file, same de-duplication, same seeded 80/20 split as train_model.py.
* Same cleaning as the deployed "scrubbed" classifiers: job title masked,
  identity sentence stripped, places / family names / contact details removed.
* The dev set (for tuning) is carved out of the TRAIN rows only.
"""

from __future__ import annotations

import random
from collections import defaultdict

from ..ml.preprocessing import mask_label, scrub_identity, strip_identity_sentence
from ..ml.train_model import (
    DEFAULT_DATASET,
    PROJECT_ROOT,
    SEED,
    deduplicate,
    load_dataset,
    split_rows,
)

DEV_FRACTION = 0.05
GENAI_DIR = PROJECT_ROOT / "media" / "genai"


def format_reading_text(resume_text: str = "", skills: str = "", education: str = "", experience: str = "") -> str:
    """Lay out resume fields as prose for a transformer.

    The classifiers repeat skills and experience to weight them; a transformer
    reads word order, so each field appears once, with a short heading.
    """
    parts = [
        f"{heading}: {value.strip()}"
        for heading, value in (
            ("Skills", skills),
            ("Experience", experience),
            ("Education", education),
            ("Resume", resume_text),
        )
        if value and value.strip()
    ]
    return scrub_identity("\n".join(parts))


def reading_text(row: dict) -> str:
    """One dataset row as the generative models see it (title never included)."""
    label = row["job_category"]
    return format_reading_text(
        resume_text=mask_label(strip_identity_sentence(row.get("resume_text", "")), label),
        skills=mask_label(row.get("skills", ""), label),
        education=row.get("education", ""),
        experience=mask_label(row.get("experience", ""), label),
    )


def load_splits(dataset: str = DEFAULT_DATASET) -> tuple[list[dict], list[dict], list[dict]]:
    """(train, dev, test). Test is exactly the classifiers' test split."""
    rows, _ = deduplicate(load_dataset(PROJECT_ROOT / dataset))
    train_rows, test_rows = split_rows(rows)
    cut = int(len(train_rows) * (1 - DEV_FRACTION))
    return train_rows[:cut], train_rows[cut:], test_rows


def sample_per_class(rows: list[dict], per_class: int) -> list[dict]:
    """A seeded, class-balanced subset (keeps CPU training time manageable)."""
    by_label: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        by_label[row["job_category"]].append(row)
    rng = random.Random(SEED)
    picked = []
    for label in sorted(by_label):
        group = by_label[label]
        picked.extend(rng.sample(group, min(per_class, len(group))))
    rng.shuffle(picked)
    return picked


def fixed_sample(rows: list[dict], n: int) -> list[dict]:
    """The same n rows every run, for systems too slow to read the whole test split."""
    return random.Random(SEED).sample(rows, min(n, len(rows)))
