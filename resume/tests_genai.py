"""Tests for the generative extension that run without downloading any model."""

import json
from unittest.mock import patch

from django.contrib.auth import get_user_model
from django.test import SimpleTestCase, TestCase
from django.urls import reverse

from .genai.data import fixed_sample, format_reading_text, reading_text, sample_per_class
from .genai.evaluate import score
from .genai.llm import parse_reply
from .models import Resume

LABELS = ["Data Analyst", "UI/UX Designer", "Web Developer"]


class ReadingTextTests(SimpleTestCase):
    row = {
        "job_category": "Web Developer",
        "resume_text": "Asha Rai - Web Developer based in Pokhara, Nepal. Motivated Web Developer who builds sites.",
        "skills": "css, php",
        "education": "Bachelor's in Computer Science",
        "experience": "2 years as Web Developer",
    }

    def test_title_name_and_place_never_reach_the_model(self):
        text = reading_text(self.row)
        for word in ("Web Developer", "Pokhara", "Nepal", "Asha"):
            self.assertNotIn(word, text)
        self.assertIn("Skills: css, php", text)

    def test_empty_fields_are_left_out(self):
        self.assertEqual(format_reading_text(skills="sql"), "Skills: sql")


class SamplingTests(SimpleTestCase):
    rows = [{"job_category": label, "n": i} for label in LABELS for i in range(10)]

    def test_per_class_sample_is_balanced_and_repeatable(self):
        first = sample_per_class(self.rows, 3)
        self.assertEqual(first, sample_per_class(self.rows, 3))
        for label in LABELS:
            self.assertEqual(sum(r["job_category"] == label for r in first), 3)

    def test_fixed_sample_does_not_exceed_the_rows(self):
        self.assertEqual(len(fixed_sample(self.rows, 999)), len(self.rows))


class ParseReplyTests(SimpleTestCase):
    resume = "Skills: SQL, Excel, Tableau\nResume: Builds weekly sales dashboards."

    def test_valid_title_and_invented_quote_are_told_apart(self):
        reply = ('Job title: data analyst\n'
                 'Evidence: "weekly sales dashboards"; "led a team of ten"\n'
                 'Why: Reporting work.')
        result = parse_reply(reply, self.resume, LABELS)
        self.assertEqual(result["title"], "Data Analyst")
        self.assertTrue(result["valid"])
        self.assertEqual([q["found"] for q in result["evidence"]], [True, False])
        self.assertEqual(result["why"], "Reporting work.")

    def test_title_outside_the_list_is_invalid(self):
        self.assertFalse(parse_reply("Job title: Wizard", self.resume, LABELS)["valid"])

    def test_quotes_are_tidied_and_matched_as_whole_words(self):
        reply = 'Job title: Data Analyst\nEvidence: "SQL,", "sql", "board", ' + ", ".join(f'"x{i}"' for i in range(20))
        evidence = parse_reply(reply, self.resume, LABELS)["evidence"]
        self.assertEqual(evidence[0], {"quote": "SQL", "found": True})
        self.assertEqual(evidence[1], {"quote": "board", "found": False})  # only inside "dashboards"
        self.assertEqual(len(evidence), 8)

    def test_unusable_reply_is_handled(self):
        result = parse_reply("I cannot tell.", self.resume, LABELS)
        self.assertEqual((result["title"], result["valid"], result["evidence"]), ("", False, []))


class GenerateViewTests(TestCase):
    def setUp(self):
        users = get_user_model()
        self.owner = users.objects.create_user(username="owner", password="x-Test-pass-1")
        self.other = users.objects.create_user(username="other", password="x-Test-pass-1")
        self.resume = Resume.objects.create(user=self.owner, filePath="resume_pdfs/t.pdf",
                                            fileType="pdf", rawText="Skills: SQL, Excel")

    def ask(self, user, **body):
        self.client.force_login(user)
        return self.client.post(reverse("generate_reading"),
                                data=json.dumps({"resume_id": self.resume.id, **body}),
                                content_type="application/json")

    def test_owner_gets_a_written_title(self):
        top = [{"job_category": "Data Analyst", "share": 0.7}]
        with patch("resume.views.generative.status", return_value={"writer": True, "explainer": False}), \
             patch("resume.views.generative.write_titles", return_value=top):
            response = self.ask(self.owner, mode="write")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["top"], top)

    def test_someone_elses_resume_is_refused(self):
        self.assertEqual(self.ask(self.other, mode="write").status_code, 403)

    def test_missing_model_is_reported_not_crashed(self):
        with patch("resume.views.generative.status", return_value={"writer": False, "explainer": False}):
            self.assertEqual(self.ask(self.owner, mode="explain").status_code, 503)

    def test_bad_requests(self):
        self.assertEqual(self.ask(self.owner, mode="poem").status_code, 400)
        self.assertEqual(self.ask(self.owner, resume_id="abc").status_code, 400)
        self.assertEqual(self.ask(self.owner, resume_id=999999).status_code, 404)

    def test_model_failure_gives_a_clean_error(self):
        with patch("resume.views.generative.status", return_value={"writer": True, "explainer": True}), \
             patch("resume.views.generative.explain", side_effect=RuntimeError("boom")), \
             self.assertLogs("resume.views", level="ERROR"):
            response = self.ask(self.owner, mode="explain")
        self.assertEqual(response.status_code, 500)
        self.assertNotIn("boom", response.json()["error"])


class ScoreTests(SimpleTestCase):
    def test_accuracy_top3_and_invalid_rate(self):
        records = [
            {"gold": "Data Analyst", "top": ["Data Analyst"], "valid": True, "seconds": 1.0},
            {"gold": "Web Developer", "top": ["Data Analyst", "Web Developer"], "valid": False, "seconds": 3.0},
        ]
        result = score(records)
        self.assertEqual(result["accuracy"], 0.5)
        self.assertEqual(result["top3_accuracy"], 1.0)
        self.assertEqual(result["invalid_rate"], 0.5)
        self.assertEqual(result["seconds_per_resume"], 2.0)
        self.assertLessEqual(result["accuracy_ci95"][0], result["accuracy_ci95"][1])
