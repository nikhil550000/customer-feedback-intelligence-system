"""Local web application. Submitted reviews are processed in memory."""

from functools import lru_cache

from flask import Flask, jsonify, render_template, request

from feedback.categories import CATEGORIES, categorize
from feedback.inputs import MAX_CHARS, parse_csv
from feedback.sentiment import Sentiment

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 5 * 1024 * 1024


@lru_cache(maxsize=1)
def model():
    return Sentiment()


@app.get("/")
def index():
    return render_template("index.html", categories=CATEGORIES, model=model().name)


@app.errorhandler(413)
def too_large(_):
    return jsonify(error="The request exceeds 5 MB. Upload a smaller CSV."), 413


@app.post("/analyze")
def analyze():
    skipped = 0
    if "file" in request.files:
        try:
            texts, skipped = parse_csv(request.files["file"].stream)
        except ValueError as exc:
            return jsonify(error=str(exc)), 400
    else:
        text = request.form.get("review", "").strip()
        if not text or len(text) > MAX_CHARS or "\x00" in text:
            return jsonify(error=f"Enter a review of 1 to {MAX_CHARS} characters."), 400
        texts = [text]

    rows = []
    for text, (label, score) in zip(texts, model().predict(texts)):
        category, cues = categorize(text)
        rows.append(
            {
                "text": text,
                "sentiment": label,
                "score": score,
                "category": category,
                "cues": cues,
            }
        )
    response = jsonify(rows=rows, skipped=skipped)
    response.cache_control.no_store = True
    return response


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000)
