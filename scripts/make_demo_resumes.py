"""
Generate fictional demo resumes (PDF) for testing, screenshots and the
portfolio, so no real person's resume is ever shown.

    venv\\Scripts\\python scripts\\make_demo_resumes.py

Writes:
  static/home/resume/demo_resume.pdf        (shown on the home page by default)
  static/home/resume/demo_resume_hybrid.pdf (a deliberately ambiguous story)
"""

from pathlib import Path

from fpdf import FPDF

OUT_DIR = Path(__file__).resolve().parents[1] / "static" / "home" / "resume"

DEMOS = {
    "demo_resume.pdf": {
        "name": "Jordan Sample",
        "headline": "FICTIONAL DEMO RESUME - generated for testing, not a real person",
        "contact": "jordan.sample@example.com | +44 7700 900123 | Location: Exampletown, UK",
        "sections": [
            ("Summary", [
                "Analytical graduate who enjoys turning messy data into clear decisions.",
                "Built dashboards and small prediction models for coursework and a placement.",
            ]),
            ("Skills", [
                "Python, Pandas, NumPy, SQL, Machine Learning, Scikit-learn, Data Analysis,",
                "Matplotlib, Tableau, Statistics, Git, Excel",
            ]),
            ("Experience", [
                "Data Analyst Intern - Example Retail Ltd (2025)",
                "- Cleaned sales data with Pandas and SQL; built a weekly Tableau dashboard.",
                "- Trained a scikit-learn regression model to forecast store demand.",
                "Research Assistant - Example University Lab (2024)",
                "- Ran statistical tests and wrote Python scripts for survey analysis.",
            ]),
            ("Education", [
                "BSc (Hons) Computer Science - Example University, 2025",
            ]),
            ("Projects", [
                "Movie recommender using collaborative filtering (Python, NumPy).",
                "Interactive COVID-19 data explorer (Pandas, Matplotlib).",
            ]),
        ],
    },
    "demo_resume_hybrid.pdf": {
        "name": "Riley Example",
        "headline": "FICTIONAL DEMO RESUME - generated for testing, not a real person",
        "contact": "riley.example@example.com | +44 7700 900456 | Location: Sampleville, UK",
        "sections": [
            ("Summary", [
                "Creative technologist who moves between design, front-end code and storytelling.",
            ]),
            ("Skills", [
                "Figma, Adobe XD, Wireframing, Prototyping, User Research, HTML, CSS, JavaScript,",
                "React, After Effects, Photoshop, Communication, Teamwork",
            ]),
            ("Experience", [
                "Junior Designer - Example Studio (2024-2025)",
                "- Designed app screens in Figma and ran usability testing sessions.",
                "- Built responsive landing pages with HTML, CSS and React.",
                "Freelance Motion Designer (2023)",
                "- Animated explainer videos in After Effects for local charities.",
            ]),
            ("Education", [
                "BA (Hons) Interaction Design - Example College of Arts, 2024",
            ]),
        ],
    },
}


def build(filename: str, spec: dict) -> Path:
    pdf = FPDF(format="A4")
    pdf.set_auto_page_break(auto=True, margin=15)
    pdf.add_page()
    pdf.set_title(f"{spec['name']} (fictional demo resume)")

    pdf.set_font("Helvetica", "B", 20)
    pdf.cell(0, 10, spec["name"], new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Helvetica", "I", 9)
    pdf.set_text_color(150, 60, 20)
    pdf.cell(0, 6, spec["headline"], new_x="LMARGIN", new_y="NEXT")
    pdf.set_text_color(0, 0, 0)
    pdf.set_font("Helvetica", "", 10)
    pdf.cell(0, 6, spec["contact"], new_x="LMARGIN", new_y="NEXT")
    pdf.ln(3)

    for title, lines in spec["sections"]:
        pdf.set_font("Helvetica", "B", 12)
        pdf.cell(0, 8, title, new_x="LMARGIN", new_y="NEXT")
        pdf.set_font("Helvetica", "", 10)
        for line in lines:
            pdf.multi_cell(0, 5.5, line, new_x="LMARGIN", new_y="NEXT")
        pdf.ln(2)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    path = OUT_DIR / filename
    pdf.output(str(path))
    return path


if __name__ == "__main__":
    for name, demo in DEMOS.items():
        print("Wrote", build(name, demo))
