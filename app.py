"""Local web application. Submitted reviews are processed in memory."""

import json

from flask import Flask, jsonify, render_template, request

from feedback.categories import CATEGORIES, review_reason, topics
from feedback.inference import NAMES, available_models, predict
from feedback.inputs import MAX_CHARS, parse_csv
from feedback.sentiment import ROOT

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 5 * 1024 * 1024


@app.get("/")
def index():
    report = json.loads((ROOT / "results/evaluation.json").read_text(encoding="utf-8"))
    for key in ("distilroberta", "deberta"):
        run = json.loads((ROOT / f"results/{key}.json").read_text())
        report["test"][NAMES[key]] = run["transformer"]
    available = available_models()
    return render_template(
        "index.html",
        categories=CATEGORIES,
        names=NAMES,
        available=available,
        report=report,
    )


@app.errorhandler(413)
def too_large(_):
    return jsonify(error="The request exceeds 5 MB. Upload a smaller CSV."), 413


@app.post("/analyze")
def analyze():
    available = available_models()
    key = request.form.get("model", available[0])
    if key not in NAMES:
        return jsonify(error="Unknown sentiment model."), 400
    if key not in available:
        return jsonify(
            error=f"{NAMES[key]} is unavailable. Check the local installation."
        ), 503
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

    try:
        predictions = predict(key, texts)
    except (ImportError, OSError, ValueError, RuntimeError, KeyError, TypeError):
        app.logger.exception("Model inference failed for %s", key)
        return jsonify(
            error=f"Could not run {NAMES[key]}. Check the installation or choose another model."
        ), 503
    rows = []
    for text, (label, score) in zip(texts, predictions, strict=True):
        matches = topics(text)
        category, cues = next(iter(matches.items()))
        reason = review_reason(text, label, score)
        rows.append(
            {
                "text": text,
                "sentiment": label,
                "score": score,
                "category": category,
                "cues": cues,
                "topics": list(matches),
                "needs_review": bool(reason),
                "review_reason": reason,
            }
        )
    response = jsonify(rows=rows, skipped=skipped, model=key)
    response.cache_control.no_store = True
    return response


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000)
