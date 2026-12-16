"""
flan.py

FLAN-T5-small as a generative resume reader: it reads the resume and WRITES the
job title, token by token, instead of picking a class from a fixed output layer.

    # time a few steps before committing to a long run
    venv\\Scripts\\python -m resume.genai.flan --steps 50 --no-save
    # fine-tune
    venv\\Scripts\\python -m resume.genai.flan --per-class 40 --epochs 3

Two ways of reading:

* generate()  - free writing. The answer may not be a real job title at all;
                how often that happens is one of the things we measure.
* rank()      - constrained beam search: the model may only write titles from
                the list, which gives a valid top 3.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import time
from pathlib import Path

import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer, get_linear_schedule_with_warmup

from ..ml.train_model import DEFAULT_EVIDENCE_DIR, SEED
from .data import GENAI_DIR, fixed_sample, load_splits, reading_text, sample_per_class

BASE_MODEL = "google/flan-t5-small"
BASE_DIR = GENAI_DIR / "flan_t5_small_base"  # local copy, so no download is needed
TUNED_DIR = GENAI_DIR / "flan_t5_small"
PROMPT = "Which job title best fits this resume?\n\n{text}\n\nJob title:"
MAX_INPUT_TOKENS = 256
MAX_TITLE_TOKENS = 24


class FlanReader:
    def __init__(self, source: str | Path = TUNED_DIR):
        if str(source) == BASE_MODEL and (BASE_DIR / "model.safetensors").exists():
            source = BASE_DIR
        self.tokenizer = AutoTokenizer.from_pretrained(str(source))
        self.model = AutoModelForSeq2SeqLM.from_pretrained(str(source), dtype=torch.float32)
        self.model.eval()
        self._tries: dict[tuple, tuple[dict, dict]] = {}

    def encode(self, texts: list[str]):
        return self.tokenizer(
            [PROMPT.format(text=t) for t in texts],
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=MAX_INPUT_TOKENS,
        )

    @torch.inference_mode()
    def generate(self, texts: list[str], batch_size: int = 16) -> list[str]:
        out: list[str] = []
        for i in range(0, len(texts), batch_size):
            ids = self.model.generate(
                **self.encode(texts[i : i + batch_size]),
                max_new_tokens=MAX_TITLE_TOKENS,
                num_beams=1,
                do_sample=False,
            )
            out.extend(s.strip() for s in self.tokenizer.batch_decode(ids, skip_special_tokens=True))
        return out

    def _trie(self, labels: tuple[str, ...]) -> tuple[dict, dict]:
        """Token-id prefix tree of the allowed titles, and ids -> title."""
        if labels not in self._tries:
            trie: dict = {}
            by_ids: dict[tuple, str] = {}
            for label in labels:
                ids = self.tokenizer(label).input_ids  # ends with the end-of-text token
                node = trie
                for token in ids:
                    node = node.setdefault(token, {})
                by_ids[tuple(ids[:-1])] = label
            self._tries[labels] = (trie, by_ids)
        return self._tries[labels]

    @torch.inference_mode()
    def rank(self, texts: list[str], labels: list[str], k: int = 3, batch_size: int = 8) -> list[list[tuple[str, float]]]:
        """Top-k titles per resume as (title, share of the top-k probability)."""
        trie, by_ids = self._trie(tuple(sorted(labels)))
        eos, pad = self.tokenizer.eos_token_id, self.tokenizer.pad_token_id

        def allowed(_batch_id, input_ids):
            node = trie
            for token in input_ids.tolist()[1:]:  # [0] is the decoder start token
                node = node.get(token)
                if node is None:
                    return [eos]
            return list(node) or [eos]

        results: list[list[tuple[str, float]]] = []
        for i in range(0, len(texts), batch_size):
            batch = texts[i : i + batch_size]
            beams = max(5, k)
            out = self.model.generate(
                **self.encode(batch),
                max_new_tokens=MAX_TITLE_TOKENS,
                num_beams=beams,
                num_return_sequences=k,
                do_sample=False,
                prefix_allowed_tokens_fn=allowed,
                output_scores=True,
                return_dict_in_generate=True,
            )
            scores = out.sequences_scores.view(len(batch), k)
            sequences = out.sequences.view(len(batch), k, -1)
            for row_ids, row_scores in zip(sequences, scores):
                shares = torch.softmax(row_scores, dim=0).tolist()
                guesses = []
                for ids, share in zip(row_ids.tolist(), shares):
                    title = by_ids.get(tuple(t for t in ids if t not in (eos, pad)))
                    if title:
                        guesses.append((title, share))
                results.append(guesses)
        return results


def train(per_class: int, epochs: int, batch_size: int, lr: float, max_steps: int | None, save: bool,
          resume: bool = False) -> dict:
    random.seed(SEED)
    torch.manual_seed(SEED)

    train_rows, dev_rows, _ = load_splits()
    train_rows = sample_per_class(train_rows, per_class)
    dev_rows = fixed_sample(dev_rows, 200)
    labels = sorted({r["job_category"] for r in train_rows})
    dev_texts = [reading_text(r) for r in dev_rows]
    dev_gold = [r["job_category"] for r in dev_rows]
    print(f"train {len(train_rows)} rows ({len(labels)} titles), dev {len(dev_rows)}")

    reader = FlanReader(TUNED_DIR if resume else BASE_MODEL)  # resume: continue from the last saved pass
    tokenizer, model = reader.tokenizer, reader.model
    examples = [(reading_text(r), r["job_category"]) for r in train_rows]
    steps_per_epoch = (len(examples) + batch_size - 1) // batch_size
    total_steps = steps_per_epoch * epochs
    if max_steps:
        total_steps = min(total_steps, max_steps)
    optimiser = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    schedule = get_linear_schedule_with_warmup(optimiser, total_steps // 20, total_steps)

    history, best, step, start = [], -1.0, 0, time.perf_counter()
    for epoch in range(epochs):
        model.train()
        random.shuffle(examples)
        losses = []
        for i in range(0, len(examples), batch_size):
            if step >= total_steps:
                break
            texts, titles = zip(*examples[i : i + batch_size])
            inputs = reader.encode(list(texts))
            targets = tokenizer(text_target=list(titles), return_tensors="pt", padding=True).input_ids
            targets[targets == tokenizer.pad_token_id] = -100  # ignored by the loss
            loss = model(**inputs, labels=targets).loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimiser.step()
            schedule.step()
            optimiser.zero_grad()
            losses.append(loss.item())
            step += 1
            if step % 25 == 0:
                rate = (time.perf_counter() - start) / step
                print(f"  step {step}/{total_steps}  loss {sum(losses[-25:]) / len(losses[-25:]):.3f}"
                      f"  {rate:.2f}s/step  ~{rate * (total_steps - step) / 60:.0f} min left", flush=True)

        model.eval()
        if not save:
            break
        ranked = reader.rank(dev_texts, labels, k=3)
        top1 = sum(bool(g) and g[0][0] == gold for g, gold in zip(ranked, dev_gold)) / len(dev_gold)
        history.append({"epoch": epoch + 1, "loss": round(sum(losses) / max(len(losses), 1), 4),
                        "dev_top1": round(top1, 4), "minutes": round((time.perf_counter() - start) / 60, 1)})
        print(history[-1], flush=True)
        if top1 > best:
            best = top1
            TUNED_DIR.mkdir(parents=True, exist_ok=True)
            model.save_pretrained(TUNED_DIR)
            tokenizer.save_pretrained(TUNED_DIR)

    log = {
        "base_model": BASE_MODEL, "resumed_from_saved": resume, "seed": SEED, "per_class": per_class, "train_rows": len(train_rows),
        "dev_rows": len(dev_rows), "epochs": epochs, "batch_size": batch_size, "learning_rate": lr,
        "max_input_tokens": MAX_INPUT_TOKENS, "steps": step,
        "seconds_per_step": round((time.perf_counter() - start) / max(step, 1), 3), "history": history,
    }
    if save:
        DEFAULT_EVIDENCE_DIR.mkdir(parents=True, exist_ok=True)
        stamp = time.strftime("%Y-%m-%d_%H%M")
        for path in (TUNED_DIR / "training.json", DEFAULT_EVIDENCE_DIR / f"genai_flan_training_{stamp}.json"):
            path.write_text(json.dumps(log, indent=2), encoding="utf-8")
    print(f"done: {step} steps, {log['seconds_per_step']}s/step")
    return log


def main() -> None:
    parser = argparse.ArgumentParser(description="Fine-tune FLAN-T5-small to write job titles.")
    parser.add_argument("--per-class", type=int, default=40)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--steps", type=int, help="stop after this many steps (timing runs)")
    parser.add_argument("--no-save", action="store_true")
    parser.add_argument("--resume", action="store_true", help="continue from the saved model")
    args = parser.parse_args()
    train(args.per_class, args.epochs, args.batch_size, args.lr, args.steps, not args.no_save, args.resume)


if __name__ == "__main__":
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    main()
