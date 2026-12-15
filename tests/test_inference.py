"""Offline checks for model selection, corrupted downloads and optional real weights."""

import io
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from app import app
from feedback.inference import CHECKPOINTS, available_models
from install_models import ARCHIVES, install


class DashboardInferenceTests(unittest.TestCase):
    def setUp(self):
        self.client = app.test_client()

    def test_explicit_baseline(self):
        response = self.client.post(
            "/analyze", data={"model": "svm", "review": "Wonderful service"}
        )
        self.assertEqual(response.json["model"], "svm")

    def test_unknown_and_uninstalled_backends_never_substitute_predictions(self):
        with patch("app.available_models", return_value=["svm"]):
            for name, code in [("../model", 400), ("deberta", 503)]:
                response = self.client.post(
                    "/analyze", data={"model": name, "review": "Nice"}
                )
                self.assertEqual(response.status_code, code)
                self.assertNotIn("rows", response.json)
            self.assertEqual(
                self.client.post("/analyze", data={"review": "Nice"}).json["model"],
                "svm",
            )

    def test_missing_files_hide_optional_models(self):
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.dict(CHECKPOINTS, {k: Path(tmp) for k in CHECKPOINTS}),
        ):
            self.assertEqual(available_models(), ["svm"])

    def test_corrupt_download_leaves_no_checkpoint(self):
        with tempfile.TemporaryDirectory() as tmp:
            key = "distilroberta"
            target = Path(tmp) / "checkpoint"
            (Path(tmp) / ARCHIVES[key][0]).write_bytes(b"invalid")
            with patch.dict(CHECKPOINTS, {key: target}):
                with self.assertRaisesRegex(ValueError, "Checksum"):
                    install(key, tmp)
                self.assertFalse(target.exists())

    def test_installed_encoders(self):
        installed = [key for key in available_models() if key != "svm"]
        if not installed:
            self.skipTest("Install a published checkpoint to exercise local inference")
        for key in installed:
            with self.subTest(model=key):
                text = "I love this dress. Beautiful fit and so comfortable!"
                data = (
                    "review\n"
                    + text
                    + "\n5 stars\nCustomer service was rude and unhelpful.\n"
                    + text
                    + "\n"
                ).encode()
                response = self.client.post(
                    "/analyze",
                    data={"model": key, "file": (io.BytesIO(data), "sample.csv")},
                )
                self.assertEqual(response.status_code, 200)
                self.assertEqual(response.json["model"], key)
                rows = response.json["rows"]
                self.assertEqual(
                    [r["sentiment"] for r in rows],
                    ["Positive", "Unscored", "Negative", "Positive"],
                )
                self.assertTrue(rows[1]["needs_review"])
                self.assertIsNone(rows[1]["score"])
                self.assertEqual(rows[0], rows[-1])
                single = self.client.post(
                    "/analyze", data={"model": key, "review": text}
                ).json["rows"][0]
                self.assertEqual(single["sentiment"], rows[0]["sentiment"])
                self.assertAlmostEqual(single["score"], rows[0]["score"], places=3)
