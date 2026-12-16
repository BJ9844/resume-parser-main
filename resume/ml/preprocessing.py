import re
from collections import Counter

from .identity_terms import IDENTITY_TERMS


STOP_WORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "has", "he",
    "in", "is", "it", "its", "of", "on", "that", "the", "to", "was", "were", "will",
    "with", "or", "this", "these", "those", "you", "your", "i", "we", "our", "their",
}


def simple_stem(token: str) -> str:
    for suffix in ("ingly", "edly", "ing", "ed", "ly", "s"):
        if token.endswith(suffix) and len(token) > len(suffix) + 2:
            return token[: -len(suffix)]
    return token


def tokenize(text: str) -> list[str]:
    lowered = text.lower()
    cleaned = re.sub(r"[^a-z0-9+#\s]", " ", lowered)
    raw_tokens = cleaned.split()
    tokens: list[str] = []
    for token in raw_tokens:
        if token in STOP_WORDS:
            continue
        stemmed = simple_stem(token)
        if len(stemmed) < 2:
            continue
        tokens.append(stemmed)
    return tokens


def vectorize_tokens(tokens: list[str]) -> Counter[str]:
    return Counter(tokens)


# --- Label-leakage helpers (used only at TRAINING time) ---------------------
#
# The synthetic training rows are written from a template like:
#   "Pamela Garcia - Technical Writer based in Dharan, Nepal. Dedicated
#    Technical Writer with practical knowledge of ..."
# i.e. the answer (job_category) is written into the input text twice.
# A model can then "cheat" by reading the title instead of learning from
# skills/experience. These helpers remove that shortcut so we can measure
# how much each model actually relies on it.

# The job-title part allows full stops: "Vue.js Developer", "Node.js
# Developer" and ".NET Developer" contain one. Until 03 Dec 2026 it did not,
# so for those three categories the whole sentence (including "Kathmandu,
# Nepal") stayed in the masked text, and the models learned "nepal" as
# evidence for them.
IDENTITY_SENTENCE_PATTERN = re.compile(
    r"^\s*[^.\n]{1,80}?\s[-–—]\s[^\n]{1,120}?\bbased in\b[^.\n]*\.\s*",
    re.IGNORECASE,
)


def strip_identity_sentence(text: str) -> str:
    """Remove a leading 'Name - Job Title based in City, Country.' sentence."""
    if not text:
        return ""
    return IDENTITY_SENTENCE_PATTERN.sub("", text, count=1).strip()


def mask_label(text: str, label: str) -> str:
    """Remove every case-insensitive occurrence of the label phrase from text."""
    if not text or not label:
        return text or ""
    masked = re.sub(re.escape(label), " ", text, flags=re.IGNORECASE)
    return re.sub(r"\s{2,}", " ", masked).strip()


def contains_label(text: str, label: str) -> bool:
    return bool(text and label and label.lower() in text.lower())


def combine_feature_text(resume_text: str, skills: str = "", education: str = "", experience: str = "") -> str:
    parts: list[str] = []
    if skills:
        parts.append((skills + " ") * 3)
    if experience:
        parts.append((experience + " ") * 2)
    if education:
        parts.append(education + " ")
    if resume_text:
        parts.append(resume_text)
    return "".join(parts).strip()


# --- Identity scrub (training AND prediction for the "scrubbed" variant) ----
#
# Removes words that describe who or where a person is rather than what they
# can do: contact details, places and family names. A model that never sees
# them cannot use them as a stand-in for a job. Runs on raw text, before
# tokenize(), so stemming cannot hide a match.

_CONTACT_PATTERNS = [
    re.compile(r"\(cid:\d+\)"),                                       # PDF glyph artefacts
    re.compile(r"\S+@\S+\.\S+"),                                      # e-mail addresses
    re.compile(r"(?:https?://|www\.)\S+", re.IGNORECASE),             # URLs
    re.compile(r"\b(?:github|linkedin|gitlab)\.com/\S*", re.IGNORECASE),
    re.compile(r"\b[\w-]+(?:\.[\w-]+)*\.com\.np\b", re.IGNORECASE),   # personal .com.np sites
]
# Phone numbers: digit runs with separators. Requiring 9+ digits keeps year
# ranges ("2019 - 2023") and version numbers ("3.10.12") intact.
_PHONE_PATTERN = re.compile(r"\+?\d[\d\s().-]{6,}\d")


def _drop_phone(match: re.Match) -> str:
    return " " if sum(ch.isdigit() for ch in match.group()) >= 9 else match.group()

_IDENTITY_PATTERN = re.compile(
    r"(?<![a-z0-9])(?:"
    + "|".join(re.escape(t) for t in sorted(IDENTITY_TERMS, key=len, reverse=True))
    + r")(?![a-z0-9])",
    re.IGNORECASE,
)


def scrub_identity(text: str) -> str:
    """Remove contact details, place names and family names from text."""
    if not text:
        return ""
    for pattern in _CONTACT_PATTERNS:
        text = pattern.sub(" ", text)
    text = _PHONE_PATTERN.sub(_drop_phone, text)
    text = _IDENTITY_PATTERN.sub(" ", text)
    return re.sub(r"[ \t]{2,}", " ", text).strip()
