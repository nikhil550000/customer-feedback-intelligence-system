import io
import unittest

from app import app
from feedback.categories import categorize
from feedback.inputs import MAX_CHARS, MAX_ROWS
from feedback.sentiment import Sentiment


class RoutingTests(unittest.TestCase):
    def test_business_topics(self):
        for text, expected in [
            (
                "The product is good, but delivery took two weeks longer than expected.",
                "Delivery and logistics",
            ),
            ("Stitching came loose after a wash", "Product quality"),
            ("This is very overpriced", "Pricing"),
            ("The help desk never replied", "Customer service"),
            ("Still waiting for my money back", "Returns and refunds"),
            ("An unexpected surprise", "Other"),
            ("PACKAGE arrived late", "Delivery and logistics"),
            ("I enjoy painting landscapes", "Other"),
        ]:
            with self.subTest(text=text):
                self.assertEqual(categorize(text)[0], expected)

    def test_model(self):
        sample = [
            "Shipping was terrible. I never received my package.",
            "It is okay, nothing special.",
            "Love this soft dress!",
            "⚙ 123",
        ]
        results = list(Sentiment().predict(sample))
        self.assertEqual(
            [x[0] for x in results], ["Negative", "Neutral", "Positive", "Unscored"]
        )
        self.assertIsNone(results[-1][1])
        for _, score in results[:-1]:
            self.assertTrue(0.333 <= score <= 1)


class WebTests(unittest.TestCase):
    def setUp(self):
        self.client = app.test_client()

    def upload(self, data):
        return self.client.post(
            "/analyze", data={"file": (io.BytesIO(data), "reviews.csv")}
        )

    def test_load(self):
        self.assertEqual(self.client.get("/").status_code, 200)

    def test_individual(self):
        response = self.client.post("/analyze", data={"review": "I love this fabric!"})
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json["rows"][0]["cues"], ["fabric"])
        self.assertTrue(response.cache_control.no_store)

    def test_invalid_text(self):
        for text in [" ", "", "a" * (MAX_CHARS + 1), "foo\x00"]:
            self.assertEqual(
                self.client.post("/analyze", data={"review": text}).status_code, 400
            )

    def test_review_queue_and_multiple_topics(self):
        text = "The product is good, but delivery took two weeks longer than expected."
        item = self.client.post("/analyze", data={"review": text}).json["rows"][0]
        self.assertTrue(item["needs_review"])
        self.assertIn("longer than expected", item["review_reason"])
        self.assertEqual(item["sentiment"], "Neutral")
        item = self.client.post(
            "/analyze", data={"review": "Shipping was slow and the zipper broke."}
        ).json["rows"][0]
        self.assertEqual(
            set(item["topics"]), {"Delivery and logistics", "Product quality"}
        )

    def test_csv_bom_quoted_fields_extra_columns_and_blanks(self):
        result = self.upload(
            b'\xef\xbb\xbfReview Text,id\r\n"Nice, but\nshort",42\r\n,7\r\n'
        )
        self.assertEqual(result.json["skipped"], 1)
        (row,) = result.json["rows"]
        self.assertEqual(row["text"], "Nice, but\nshort")
        self.assertNotIn("id", row)

    def test_same_input_same_result(self):
        single = self.client.post("/analyze", data={"review": "My favorite sweater!"})
        bulk = self.upload(
            b"text,rating\nMy favorite sweater!,1\nMy favorite sweater!,5"
        )
        self.assertEqual(bulk.json["rows"], single.json["rows"] * 2)

    def test_invalid_files(self):
        for data in [
            b"",
            b"review\n\n",
            b"title\nok",
            b"text,feedback\na,b",
            b"review\n\xff",
            b'review\n"not closed',
            b"text\nbad,row",
            b"review\n" + b"x\n" * (MAX_ROWS + 1),
            b"review\n" + b"a" * (MAX_CHARS + 1),
        ]:
            with self.subTest(size=len(data)):
                response = self.upload(data)
                self.assertEqual(response.status_code, 400)
                self.assertIn("error", response.json)

    def test_request_limit(self):
        response = self.client.post(
            "/analyze",
            data=b"x" * (5 * 1024 * 1024 + 1),
            content_type="application/x-www-form-urlencoded",
        )
        self.assertEqual(response.status_code, 413)
