"""
Render the home page (after a demo upload + what-if), the dashboard and the
login page to
standalone HTML files, then screenshot them with a headless Chromium browser
(Edge or Chrome). Used to visually check layout and to produce evidence
screenshots without touching the project database.

    venv\\Scripts\\python scripts\\render_pages.py --out ../docs/evidence/nlp/screenshots [--theme dark]
"""

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("DJANGO_SETTINGS_MODULE", "resume_parser.settings")
TMP = Path(tempfile.mkdtemp(prefix="render_"))

from django.conf import settings  # noqa: E402

settings.DATABASES["default"]["NAME"] = str(TMP / "render.sqlite3")
settings.MEDIA_ROOT = str(TMP / "media")
settings.ALLOWED_HOSTS = ["testserver", "localhost"]

import django  # noqa: E402

django.setup()

from django.core.management import call_command  # noqa: E402
from django.test import Client  # noqa: E402

BROWSERS = [
    r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
    r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
    r"C:\Program Files\Google\Chrome\Application\chrome.exe",
]


def localise(html: str, theme: str = "light") -> str:
    static_root = (ROOT / "static").as_uri()
    media_root = Path(settings.MEDIA_ROOT).as_uri()
    html = html.replace('"/static/', f'"{static_root}/').replace('"/media/', f'"{media_root}/')
    # Pre-seed the saved theme so theme.js picks it before first paint.
    seed = f"<script>localStorage.setItem('resumeai-theme', '{theme}');</script>"
    return html.replace("<head>", "<head>" + seed, 1)


def screenshot(browser: str, html_path: Path, png_path: Path, height: int) -> None:
    subprocess.run([
        browser, "--headless=new", "--disable-gpu", "--hide-scrollbars",
        "--allow-file-access-from-files", "--virtual-time-budget=6000",
        f"--window-size=1400,{height}", f"--screenshot={png_path}", html_path.as_uri(),
    ], check=True, capture_output=True, timeout=120)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True)
    parser.add_argument("--theme", choices=["light", "dark"], default="light",
                        help="Colour theme to screenshot (dark files get a _dark suffix).")
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    call_command("migrate", verbosity=0)
    client = Client()
    client.post("/users/register/", {"username": "demo_user", "email": "demo@example.com",
                                     "password": "demo-pass-12345", "fullname": "Riley Example (demo)"})
    for name in ("demo_resume.pdf", "demo_resume_hybrid.pdf"):
        with open(ROOT / "static" / "home" / "resume" / name, "rb") as fh:
            resume_id = client.post("/upload-resume/", {"resume": fh, "model": "logreg"}).json()["resume_id"]
    for skills in (["figma", "wireframing", "prototyping", "user research", "adobe xd"],
                   ["javascript", "react", "html", "css"]):
        client.post("/upload-resume/update-prediction/",
                    data=json.dumps({"resume_id": resume_id, "selected_skills": skills, "model": "logreg"}),
                    content_type="application/json")

    browser = next((b for b in BROWSERS if Path(b).exists()), None)
    pages = {"home": ("/", 1900), "dashboard": ("/dashboard/", 3300), "login": ("/users/login/", 700)}
    suffix = "" if args.theme == "light" else "_dark"
    guest = Client()
    for page, (url, height) in pages.items():
        name = page + suffix
        html = (guest if page == "login" else client).get(url).content.decode("utf-8")
        html_path = TMP / f"{name}.html"
        html_path.write_text(localise(html, args.theme), encoding="utf-8")
        shutil.copy(html_path, out / f"{name}.html")
        if browser:
            png = out / f"{name}.png"
            screenshot(browser, html_path, png, height)
            print("screenshot", png)
        else:
            print("no Chromium browser found; saved HTML only")


if __name__ == "__main__":
    main()
