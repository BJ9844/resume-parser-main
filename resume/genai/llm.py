"""
llm.py

A small open instruction model (runs on this computer, nothing is sent away)
that reads a resume, names a job title, quotes the words it relied on and says
why. Zero-shot over all titles, or with retrieval: TF-IDF finds the most similar
training resumes and only their titles are offered.

The quotes are checked: evidence that does not appear in the resume was made up.
"""

from __future__ import annotations

import re
import time

from .data import GENAI_DIR, load_splits, reading_text

LLM_MODEL = "HuggingFaceTB/SmolLM2-135M-Instruct"  # about 270 MB, Apache-2.0
# A copy kept inside the project travels with it and works offline.
LOCAL_DIR = GENAI_DIR / "smollm2_135m"
MAX_NEW_TOKENS = 80  # title and quotes
MAX_WHY_TOKENS = 45  # the reason, asked for separately so it is never cut off
MAX_QUOTES = 8
MAX_RESUME_CHARS = 1500

SYSTEM = "You read resumes and choose the most suitable job title from a fixed list."
# A fictional worked example. With only a blank template the 135M model copied
# the template back; shown one filled-in answer, it follows the format.
EXAMPLE_RESUME = (
    "Resume:\nSkills: figma, wireframing, prototyping\n"
    "Resume: Designs mobile screens and runs usability sessions."
)
EXAMPLE_REPLY = (
    'Job title: UI/UX Designer\nEvidence: "wireframing"; "runs usability sessions"\n'
    "Why: The work is about designing and testing screens."
)
PREFILL = "Job title:"  # the reply is started for the model


def _normalise(text: str) -> str:
    return re.sub(r"\s+", " ", text.lower()).strip(" .,;:")


def quoted_in(quote: str, source: str) -> bool:
    """Whole words only: "git" is not found just because "digital" is there."""
    quote = _normalise(quote)
    return bool(quote) and re.search(rf"(?<![a-z0-9]){re.escape(quote)}(?![a-z0-9])", source) is not None


def first_sentence(text: str) -> str:
    """The first sentence of a reply, without a half-finished tail."""
    line = text.strip().split("\n")[0].strip()
    match = re.match(r"(.+?[.!?])(?:\s|$)", line)
    return match.group(1) if match else line


def parse_reply(reply: str, resume_text: str, labels: list[str]) -> dict:
    """Pull title, quotes and reason out of the model's free text."""
    by_lower = {label.lower(): label for label in labels}
    title_match = re.search(r"job title\s*:\s*(.+)", reply, re.IGNORECASE)
    written = title_match.group(1).strip().strip("\"'*. ") if title_match else ""
    evidence_match = re.search(r"evidence\s*:\s*(.+?)(?:\nwhy\s*:|$)", reply, re.IGNORECASE | re.DOTALL)
    quotes: dict[str, str] = {}  # keeps order, drops repeats
    for raw in re.findall(r'"([^"\n]{2,200})"', evidence_match.group(1)) if evidence_match else []:
        quote = raw.strip(" .,;:")
        if len(quote) > 1 and quote.lower() != written.lower():  # the title is not evidence for itself
            quotes.setdefault(quote.lower(), quote)
    why_match = re.search(r"why\s*:\s*(.+)", reply, re.IGNORECASE)
    source = _normalise(resume_text)
    return {
        "title": by_lower.get(written.lower(), written),
        "valid": written.lower() in by_lower,
        "evidence": [{"quote": q, "found": quoted_in(q, source)} for q in list(quotes.values())[:MAX_QUOTES]],
        "why": why_match.group(1).strip() if why_match else "",
    }


class Retriever:
    """The most similar TRAINING resumes; their titles become the candidates."""

    def __init__(self, rows: list[dict] | None = None):
        from sklearn.feature_extraction.text import TfidfVectorizer

        rows = rows if rows is not None else load_splits()[0]
        self.titles = [r["job_category"] for r in rows]
        self.texts = [reading_text(r) for r in rows]
        self.vectorizer = TfidfVectorizer(max_features=40000, sublinear_tf=True)
        self.matrix = self.vectorizer.fit_transform(self.texts)

    def similar(self, text: str, k: int = 5) -> list[tuple[str, str]]:
        scores = (self.matrix @ self.vectorizer.transform([text]).T).toarray().ravel()
        return [(self.texts[i], self.titles[i]) for i in scores.argsort()[::-1][:k]]


class LocalLLMReader:
    def __init__(self, source: str | None = None):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        source = source or (str(LOCAL_DIR) if (LOCAL_DIR / "model.safetensors").exists() else LLM_MODEL)
        self.name = LLM_MODEL
        self.tokenizer = AutoTokenizer.from_pretrained(source)
        self.model = AutoModelForCausalLM.from_pretrained(source, dtype=torch.float32)
        self.model.eval()

    def prompt(self, resume_text: str, labels: list[str], examples=()) -> str:
        """Zero-shot: choose from every title. With retrieved examples: from theirs only."""
        titles = list(dict.fromkeys(title for _, title in examples)) or labels
        messages = [
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": "Allowed job titles: " + "; ".join(titles) + "\n\n" + EXAMPLE_RESUME},
            {"role": "assistant", "content": EXAMPLE_REPLY},
            {"role": "user", "content": "Resume:\n" + resume_text[:MAX_RESUME_CHARS]},
        ]
        text = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        return text + PREFILL

    def _continue(self, prompt: str, max_new_tokens: int, repetition_penalty: float = 1.0) -> str:
        import torch

        inputs = self.tokenizer(prompt, return_tensors="pt")
        with torch.inference_mode():
            out = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                repetition_penalty=repetition_penalty,
                pad_token_id=self.tokenizer.eos_token_id,
            )
        return self.tokenizer.decode(out[0][inputs.input_ids.shape[1] :], skip_special_tokens=True)

    def read(self, resume_text: str, labels: list[str], examples=()) -> dict:
        """Two steps: title and quotes first, then the reason for them."""
        start = time.perf_counter()
        prompt = self.prompt(resume_text, labels, examples)
        # the penalty pushes it past the title to list different things
        reply = (PREFILL + self._continue(prompt, MAX_NEW_TOKENS, repetition_penalty=1.1)).split("\nWhy:")[0].strip()
        result = parse_reply(reply, resume_text, labels)

        quotes = "; ".join(f'"{q["quote"]}"' for q in result["evidence"])
        so_far = f"{prompt} {result['title']}\nEvidence: {quotes}\nWhy:"
        result["why"] = first_sentence(self._continue(so_far, MAX_WHY_TOKENS))
        result.update(raw=f"{reply}\nWhy: {result['why']}", seconds=round(time.perf_counter() - start, 2))
        return result
