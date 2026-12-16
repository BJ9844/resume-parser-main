"""
Tests for the "How AI reads you" features: leakage helpers, the model
registry interface, explanations, stored readings, access control and the
dashboard.

Tiny models are trained into a temporary folder, so these tests never touch
(or need) the real trained models in media/models/.
"""

import json
import shutil
import tempfile
from pathlib import Path
from unittest import mock

from django.contrib.auth import get_user_model
from django.core.files.uploadedfile import SimpleUploadedFile
from django.test import TestCase, override_settings
from django.urls import reverse

from resume.ml import registry
from resume.ml.predictor import JobPredictor
from resume.ml.preprocessing import contains_label, mask_label, scrub_identity, strip_identity_sentence
from resume.ml.train_model import _Trained, deduplicate, prepare_text, train_one
from resume.models import Prediction, Resume

# A small, clearly separable fake dataset: 3 job titles x 6 resumes.
FAKE_ROWS = []
_PROFILES = {
    "Data Scientist": "python pandas machine learning statistics model regression",
    "Frontend Developer": "javascript react css html responsive design typescript",
    "Network Engineer": "cisco routers tcp ip firewall configuration switches",
}
for _label, _words in _PROFILES.items():
    for i in range(6):
        FAKE_ROWS.append({
            "job_category": _label,
            "resume_text": f"Person {i} - {_label} based in Town, Country. Experienced {_label} using {_words} project {i}.",
            "skills": ", ".join(_words.split()[: 3 + (i % 3)]),
            "education": "Bachelor's in Computer Science",
            "experience": f"{i} years of professional experience",
        })

RESUME_TEXT = (
    "Alex Example\nalex@example.com\nSkills\nPython, pandas, machine learning, statistics\n"
    "Experience\nData Analyst Intern at Example Labs\nEducation\nBachelor of Science, Example University 2024\n"
)


class TinyModelsMixin:
    """Train every registry model on FAKE_ROWS into a temp dir and point the registry at it."""

    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls._tmp = Path(tempfile.mkdtemp(prefix="tiny_models_"))
        texts = [prepare_text(r, "masked") for r in FAKE_ROWS]
        labels = [r["job_category"] for r in FAKE_ROWS]
        metrics = {"models": {}, "default_model": "logreg", "dataset_stats": {
            "skills_by_category": {"Data Scientist": ["python", "pandas", "statistics", "sql"]},
            "category_counts": {k: 6 for k in _PROFILES},
        }, "split": {"train": 18, "test": 0}}
        for key in registry.MODEL_SPECS:
            trained, _ = train_one(key, texts, labels)
            trained.save(cls._tmp)
            metrics["models"][key] = {"accuracy": 1.0, "macro_f1": 1.0, "top3_accuracy": 1.0, "top_confusions": []}
        (cls._tmp / "metrics.json").write_text(json.dumps(metrics), encoding="utf-8")
        cls._patches = [
            mock.patch.object(registry, "MODELS_DIR", cls._tmp),
            mock.patch.object(registry, "METRICS_PATH", cls._tmp / "metrics.json"),
        ]
        for p in cls._patches:
            p.start()
        registry.clear_cache()

    @classmethod
    def tearDownClass(cls):
        for p in cls._patches:
            p.stop()
        registry.clear_cache()
        shutil.rmtree(cls._tmp, ignore_errors=True)
        super().tearDownClass()


# ---------------------------------------------------------------------------
# Leakage helpers and data preparation
# ---------------------------------------------------------------------------

class LeakageHelperTests(TestCase):
    def test_strip_identity_sentence_removes_template_opening(self):
        text = "Pamela Garcia - Technical Writer based in Dharan, Nepal. Dedicated writer with Markdown skills."
        self.assertEqual(strip_identity_sentence(text), "Dedicated writer with Markdown skills.")

    def test_strip_identity_sentence_leaves_normal_text(self):
        text = "Experienced engineer. Based in London."
        self.assertEqual(strip_identity_sentence(text), text)

    def test_mask_label_is_case_insensitive(self):
        self.assertEqual(mask_label("A great React Developer; react developer again", "React Developer"), "A great ; again")

    def test_contains_label(self):
        self.assertTrue(contains_label("Senior QA Engineer here", "QA Engineer"))
        self.assertFalse(contains_label("Senior tester here", "QA Engineer"))

    def test_masked_variant_hides_the_label(self):
        row = FAKE_ROWS[0]
        self.assertIn(row["job_category"], prepare_text(row, "raw"))
        self.assertNotIn(row["job_category"].lower(), prepare_text(row, "masked").lower())

    def test_deduplicate_ignores_case_and_spacing(self):
        rows = [{"resume_text": "Hello  World"}, {"resume_text": "hello world"}, {"resume_text": "other"}]
        unique, removed = deduplicate(rows)
        self.assertEqual(len(unique), 2)
        self.assertEqual(removed, 1)


# ---------------------------------------------------------------------------
# Registry interface (every model, same contract)
# ---------------------------------------------------------------------------

class IdentityScrubTests(TestCase):
    """Bias fix (03 Dec 2026): places, family names and contact details must
    not reach the model, but real skills must survive."""

    def test_identity_sentence_with_dotted_title_is_stripped(self):
        # Regression: titles containing "." (Vue.js, Node.js, .NET) used to
        # leave "Kathmandu, Nepal" in the masked text.
        for title in ("Vue.js Developer", "Node.js Developer", ".NET Developer"):
            text = f"Tracy Jones - {title} based in Kathmandu, Nepal. Builds web apps."
            self.assertEqual(strip_identity_sentence(text), "Builds web apps.")

    def test_scrub_removes_places_surnames_and_contacts(self):
        text = ("Ram Shrestha (cid:131) ram@example.com +977 9845410596 "
                "Tikathali, Lalitpur, Nepal. github.com/ramdev ramdev.com.np")
        scrubbed = scrub_identity(text).lower()
        for gone in ("shrestha", "cid", "@", "9845410596", "tikathali", "lalitpur", "nepal", "github", "com.np"):
            self.assertNotIn(gone, scrubbed)

    def test_scrub_keeps_skills_years_and_versions(self):
        text = "Python, Java, React, Node.js, C#, .NET, SQL, machine learning. 2019 - 2023. Python 3.10.12"
        self.assertEqual(scrub_identity(text), text)

    def test_scrub_matches_whole_words_only(self):
        # "dang" is a district; "danger" is not. "rai" is a surname; "training" is not.
        self.assertEqual(scrub_identity("danger training"), "danger training")

    def test_scrubbed_variant_has_no_location(self):
        row = dict(FAKE_ROWS[0], resume_text=FAKE_ROWS[0]["resume_text"] + " Lives in Pokhara, Nepal.")
        text = prepare_text(row, "scrubbed").lower()
        self.assertNotIn("nepal", text)
        self.assertNotIn("pokhara", text)
        self.assertNotIn(row["job_category"].lower(), text)

    def test_predictor_scrubs_input_only_when_models_were_trained_scrubbed(self):
        with mock.patch.object(registry, "load_metrics", return_value={"input_scrub": True}):
            self.assertNotIn("Kathmandu", JobPredictor.feature_text(resume_text="Python dev, Kathmandu"))
        with mock.patch.object(registry, "load_metrics", return_value={}):
            self.assertIn("Kathmandu", JobPredictor.feature_text(resume_text="Python dev, Kathmandu"))


class RegistryTests(TinyModelsMixin, TestCase):
    def test_all_models_available(self):
        keys = [m["key"] for m in registry.available_models()]
        self.assertEqual(keys, list(registry.MODEL_SPECS))

    def test_predict_top_contract(self):
        text = "python pandas machine learning statistics"
        for key in registry.MODEL_SPECS:
            with self.subTest(model=key):
                results = registry.get_model(key).predict_top(text, n=3)
                self.assertEqual(len(results), 3)
                scores = [r["score"] for r in results]
                self.assertEqual(scores, sorted(scores, reverse=True))
                self.assertLessEqual(sum(scores), 1.0 + 1e-6)
                self.assertTrue(all(0.0 <= r["display_score"] <= 1.0 for r in results))
                self.assertEqual(results[0]["label"], "Data Scientist")

    def test_explain_returns_positive_words_for_label(self):
        text = "python pandas machine learning statistics"
        for key in registry.MODEL_SPECS:
            with self.subTest(model=key):
                words = registry.get_model(key).explain(text, "Data Scientist", k=4)
                self.assertTrue(0 < len(words) <= 4)
                self.assertTrue(all(w["weight"] > 0 for w in words))
                weights = [w["weight"] for w in words]
                self.assertEqual(weights, sorted(weights, reverse=True))

    def test_explain_unknown_label_is_empty(self):
        for key in registry.MODEL_SPECS:
            self.assertEqual(registry.get_model(key).explain("python", "Astronaut", k=3), [])

    def test_unknown_model_key_raises(self):
        with self.assertRaises(KeyError):
            registry.get_model("not-a-model")

    def test_predictor_compare_all_covers_every_model(self):
        comparison = JobPredictor.compare_all(resume_text="react javascript css html", top_n=3)
        self.assertEqual({c["model_key"] for c in comparison}, set(registry.MODEL_SPECS))
        for c in comparison:
            self.assertEqual(c["top_predictions"][0]["job_category"], "Frontend Developer")
            self.assertLessEqual(c["top_predictions"][0]["confidence"], 0.99)

    def test_predictor_empty_text_is_uncertain(self):
        top = JobPredictor("logreg").predict_top_jobs(resume_text="", skills="")
        self.assertEqual(top[0]["job_category"], "Uncertain")

    def test_scratch_nb_matches_its_wrapped_classifier(self):
        model = registry.get_model("nb_scratch")
        self.assertIsInstance(model, registry.ScratchNBModel)
        raw = model.nb.predict(["cisco routers firewall"])[0]["label"]
        self.assertEqual(model.predict_top("cisco routers firewall", n=1)[0]["label"], raw)

    def test_trained_topk_contains_top1(self):
        texts = [prepare_text(r, "masked") for r in FAKE_ROWS]
        labels = [r["job_category"] for r in FAKE_ROWS]
        trained, _ = train_one("complement_nb", texts, labels)
        self.assertIsInstance(trained, _Trained)
        top1 = trained.predict(texts[:3])
        top3 = trained.predict_topk(texts[:3], k=3)
        for a, guesses in zip(top1, top3):
            self.assertEqual(a, guesses[0])


# ---------------------------------------------------------------------------
# Views: upload, what-if, access control, dashboard
# ---------------------------------------------------------------------------

_MEDIA = tempfile.mkdtemp(prefix="test_media_")


@override_settings(MEDIA_ROOT=_MEDIA)
class ViewTests(TinyModelsMixin, TestCase):
    @classmethod
    def tearDownClass(cls):
        super().tearDownClass()
        shutil.rmtree(_MEDIA, ignore_errors=True)

    def setUp(self):
        User = get_user_model()
        self.alice = User.objects.create_user(username="alice", email="alice@example.com", password="pw-12345-abc")
        self.bob = User.objects.create_user(username="bob", email="bob@example.com", password="pw-12345-abc")

    def _upload(self, client=None, model="logreg"):
        client = client or self.client
        pdf = SimpleUploadedFile("cv.pdf", b"%PDF-1.4 fake", content_type="application/pdf")
        with mock.patch("resume.views.extract_text_from_pdf", return_value=RESUME_TEXT):
            return client.post(reverse("upload_resume"), {"resume": pdf, "model": model})

    def test_upload_stores_one_reading_per_model(self):
        response = self._upload()
        self.assertEqual(response.status_code, 200)
        data = response.json()
        resume = Resume.objects.get(id=data["resume_id"])
        self.assertEqual(resume.predictions.count(), len(registry.MODEL_SPECS))
        self.assertEqual(len({p.run for p in resume.predictions.all()}), 1)
        self.assertEqual(data["prediction"]["model_key"], "logreg")
        self.assertEqual(len(data["comparison"]), len(registry.MODEL_SPECS))
        self.assertIn("explanation", data)
        self.assertEqual(data["agreement"]["total"], len(registry.MODEL_SPECS))

    def test_upload_rejects_non_pdf(self):
        txt = SimpleUploadedFile("cv.txt", b"hello", content_type="text/plain")
        response = self.client.post(reverse("upload_resume"), {"resume": txt})
        self.assertEqual(response.status_code, 400)

    def test_what_if_adds_a_new_run_without_overwriting(self):
        resume_id = self._upload().json()["resume_id"]
        response = self.client.post(
            reverse("update_prediction"),
            data=json.dumps({"resume_id": resume_id, "selected_skills": ["react", "css"], "model": "complement_nb"}),
            content_type="application/json",
        )
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["prediction"]["model_key"], "complement_nb")
        resume = Resume.objects.get(id=resume_id)
        self.assertEqual(resume.predictions.filter(kind=Prediction.KIND_UPLOAD).count(), len(registry.MODEL_SPECS))
        self.assertEqual(resume.predictions.filter(kind=Prediction.KIND_WHAT_IF).count(), len(registry.MODEL_SPECS))
        self.assertEqual(len({p.run for p in resume.predictions.all()}), 2)

    def test_what_if_on_someone_elses_resume_is_forbidden(self):
        self.client.force_login(self.alice)
        resume_id = self._upload().json()["resume_id"]

        intruder = self.client_class()
        intruder.force_login(self.bob)
        response = intruder.post(
            reverse("update_prediction"),
            data=json.dumps({"resume_id": resume_id, "selected_skills": ["python"]}),
            content_type="application/json",
        )
        self.assertEqual(response.status_code, 403)

        guest = self.client_class()
        response = guest.post(
            reverse("update_prediction"),
            data=json.dumps({"resume_id": resume_id, "selected_skills": ["python"]}),
            content_type="application/json",
        )
        self.assertEqual(response.status_code, 403)

    def test_compare_endpoint_respects_access(self):
        resume_id = self._upload().json()["resume_id"]
        ok = self.client.get(reverse("compare_models"), {"resume_id": resume_id})
        self.assertEqual(ok.status_code, 200)
        self.assertEqual(len(ok.json()["comparison"]), len(registry.MODEL_SPECS))
        other = self.client_class().get(reverse("compare_models"), {"resume_id": resume_id})
        self.assertEqual(other.status_code, 403)

    def test_dashboard_requires_login(self):
        response = self.client.get(reverse("dashboard"))
        self.assertEqual(response.status_code, 302)
        self.assertIn(reverse("login"), response["Location"])

    def test_dashboard_data_shape(self):
        self.client.force_login(self.alice)
        self._upload()
        response = self.client.get(reverse("dashboard_data"))
        self.assertEqual(response.status_code, 200)
        data = response.json()
        for key in ("user", "models", "runs", "latest", "dataset", "default_model"):
            self.assertIn(key, data)
        self.assertEqual(data["user"]["resume_count"], 1)
        self.assertEqual(len(data["runs"]), 1)
        self.assertEqual(data["runs"][0]["total"], len(registry.MODEL_SPECS))
        self.assertEqual(data["latest"]["label"], "Data Scientist")
        self.assertIsNotNone(data["latest"]["alignment"])

    def test_dashboard_page_renders(self):
        self.client.force_login(self.alice)
        response = self.client.get(reverse("dashboard"))
        self.assertEqual(response.status_code, 200)
        self.assertContains(response, "dashboardPayload")

    def test_login_redirects_to_dashboard(self):
        response = self.client.post(reverse("login"), {"username": "alice", "password": "pw-12345-abc"})
        self.assertRedirects(response, reverse("dashboard"), fetch_redirect_response=False)

    def test_home_page_lists_models(self):
        response = self.client.get(reverse("home"))
        self.assertEqual(response.status_code, 200)
        self.assertContains(response, "nb_scratch")
