"""
Build the submission zip.

    venv\\Scripts\\python scripts\\make_submission_zip.py                  # code + data + logs
    venv\\Scripts\\python scripts\\make_submission_zip.py --with-weights   # also the trained models
    venv\\Scripts\\python scripts\\make_submission_zip.py --transfer       # PRIVATE: move to your own laptop

Only files on the list below go in, so secrets, the database, uploaded or
real-person resumes and the virtual environment cannot slip through. The dataset
is copied without its e-mail and phone columns, and notebook outputs are
removed. The build stops if a final scan finds something that looks private.
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import re
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EVIDENCE = ROOT.parent / "docs" / "evidence" / "nlp"
TOP = "resume_parser"

FILES = [
    "manage.py", "Readme.Md", "requirements.txt", "requirements-genai.txt", ".env.example", ".gitignore",
    "static/home/resume/demo_resume.pdf", "static/home/resume/demo_resume_hybrid.pdf",
]
FOLDERS = {  # folder -> file types taken from it
    "core": {".py"},
    "resume": {".py"},
    "resume_parser": {".py"},
    "users": {".py"},
    "scripts": {".py"},
    "templates": {".html"},
    "static": {".css", ".js"},
    "docs/screenshots": {".png"},
}
WEIGHT_FOLDERS = ("media/models", "media/genai/flan_t5_small", "media/genai/smollm2_135m")
DATASET = "datasets/Ndataset_1.csv"
CONTACT_COLUMNS = ("email", "phone")

SUSPICIOUS = {
    "API key": re.compile(r"sk-ant-[A-Za-z0-9_-]{10,}|hf_[A-Za-z0-9]{30,}"),
    "personal e-mail": re.compile(r"[\w.+-]+@(?!example\.)[\w-]+\.(?:com|ac\.uk|edu|org|np)\b", re.IGNORECASE),
    "local user path": re.compile(r"[A-Z]:\\+Users\\+\w+"),
}


def listed_files() -> list[tuple[Path, str]]:
    found = [(ROOT / name, name) for name in FILES if (ROOT / name).is_file()]
    for folder, suffixes in FOLDERS.items():
        for path in sorted((ROOT / folder).rglob("*")):
            if path.is_file() and path.suffix in suffixes and "__pycache__" not in path.parts:
                found.append((path, path.relative_to(ROOT).as_posix()))
    return found


def dataset_without_contacts() -> bytes:
    csv.field_size_limit(10**9)
    out = io.StringIO()
    with open(ROOT / DATASET, encoding="utf-8", newline="") as source:
        reader = csv.DictReader(source)
        columns = [c for c in reader.fieldnames if c not in CONTACT_COLUMNS]
        writer = csv.DictWriter(out, fieldnames=columns, extrasaction="ignore", lineterminator="\n")
        writer.writeheader()
        writer.writerows(reader)
    return out.getvalue().encode("utf-8")


def notebook_without_outputs(path: Path) -> bytes:
    notebook = json.loads(path.read_text(encoding="utf-8"))
    for cell in notebook.get("cells", []):
        if cell.get("cell_type") == "code":
            cell["outputs"], cell["execution_count"] = [], None
        source = "".join(cell.get("source", []))
        cell["source"] = SUSPICIOUS["local user path"].sub("C:/path/to", source).splitlines(keepends=True)
    return json.dumps(notebook, indent=1).encode("utf-8")


def build_entries(with_weights: bool) -> dict[str, bytes]:
    entries = {name: path.read_bytes() for path, name in listed_files()}
    entries[DATASET] = dataset_without_contacts()
    for path in sorted((ROOT / "notebooks").glob("*.ipynb")):
        entries[f"notebooks/{path.name}"] = notebook_without_outputs(path)
    if EVIDENCE.is_dir():
        for path in sorted(EVIDENCE.iterdir()):
            if path.suffix in {".txt", ".json", ".log"}:
                entries[f"experiment_log/{path.name}"] = path.read_bytes()
    if with_weights:
        for folder in WEIGHT_FOLDERS:
            for path in sorted((ROOT / folder).glob("*")):
                if path.is_file():
                    entries[path.relative_to(ROOT).as_posix()] = path.read_bytes()
    return entries


def scan(entries: dict[str, bytes]) -> list[str]:
    problems = []
    for name, data in entries.items():
        if Path(name).suffix in {".png", ".pdf", ".joblib", ".pkl", ".safetensors", ".model"}:
            continue
        if name.startswith(("media/genai/flan_t5_small/", "media/genai/smollm2_135m/")):  # vocabularies
            continue
        text = data.decode("utf-8", errors="ignore")
        for label, pattern in SUSPICIOUS.items():
            match = pattern.search(text)
            if match:
                problems.append(f"{name}: {label}: {match.group()[:40]}")
    return problems


def build_transfer_zip(out: Path) -> None:
    """Everything needed to carry on working on another computer, except venv.

    Includes .env, the database, uploads (which may be real people's resumes)
    and the trained models. Never submit or share this one.
    """
    workspace = ROOT.parent
    wanted = [ROOT, workspace / "docs" / "evidence" / "nlp", workspace / "docs" / "portfolio" / "nlp",
              workspace / "docs" / "references-nlp.md", workspace / "CLAUDE.md"]
    skipped = {"venv", "__pycache__"}
    count = 0
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED, compresslevel=1) as archive:
        for item in wanted:
            paths = sorted(item.rglob("*")) if item.is_dir() else [item]
            for path in paths:
                if path.is_file() and not skipped & set(path.relative_to(workspace).parts):
                    archive.write(path, path.relative_to(workspace).as_posix())
                    count += 1
    print(f"{count} files, {out.stat().st_size / 1_048_576:.0f} MB -> {out}")
    print("PRIVATE: contains .env, the database and uploaded resumes. For your own laptop only.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Build the submission zip.")
    parser.add_argument("--with-weights", action="store_true", help="include the trained models")
    parser.add_argument("--transfer", action="store_true",
                        help="private copy for your own laptop: everything except venv, .env included")
    parser.add_argument("--out", help="where to write the zip")
    args = parser.parse_args()
    if args.transfer:
        build_transfer_zip(Path(args.out or ROOT.parent / "resume_parser_laptop_PRIVATE.zip"))
        return
    args.out = args.out or str(ROOT.parent / "resume_parser_submission.zip")

    entries = build_entries(args.with_weights)
    problems = scan(entries)
    if problems:
        sys.exit("Not built. Check these first:\n  " + "\n  ".join(problems))

    with zipfile.ZipFile(args.out, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as archive:
        for name, data in sorted(entries.items()):
            archive.writestr(f"{TOP}/{name}", data)
    size = Path(args.out).stat().st_size / 1_048_576
    print(f"{len(entries)} files, {size:.1f} MB -> {args.out}")


if __name__ == "__main__":
    main()
