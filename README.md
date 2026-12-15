# Customer Feedback Intelligence System

**Review desk** is a local Python dashboard for finding recurring complaints in English retail reviews. Analyze one review or import a CSV, inspect the sentiment and primary business topic, and export the reviews that need follow-up.

[Watch or download the narrated demo](https://github.com/nikhil550000/customer-feedback-intelligence-system/raw/refs/heads/main/docs/demo.mp4) · [Technical report (PDF)](docs/technical-report.pdf) · [Report in Markdown](docs/technical-report.md) · [Evaluation results](results/evaluation.json) · [Transcript](docs/demo-script.md)

![Dashboard with 24 illustrative reviews](docs/dashboard.png)

## Run locally

Use **Python 3.13** (tested on Windows). The trained model is included. No account, API key or dataset download is required to run the app.

```bash
git clone https://github.com/nikhil550000/customer-feedback-intelligence-system.git
cd customer-feedback-intelligence-system
python -m venv .venv
```

Activate the environment with `.venv\Scripts\Activate.ps1` in PowerShell or `source .venv/bin/activate` on macOS/Linux. Then run

```bash
python -m pip install -r requirements.txt
python app.py
```

Open [127.0.0.1:5000](http://127.0.0.1:5000). If PowerShell blocks activation, use `.venv\Scripts\python.exe` in place of `python` for each command. Stop the server with Ctrl+C.

## Try the dashboard

1. Select **Analyze review** and enter “The product is good, but delivery took two weeks longer than expected.” Expect **Negative**, **Delivery and logistics** and a **42.7%** model score. The score is low enough to warrant manual review. [View prediction](docs/prediction.png).
2. Select **Import CSV** and choose [sample.csv](static/sample.csv). The 24 illustrative comments produce 9 positive, 5 neutral and 10 negative predictions. They are separate from training and evaluation.
3. Select the delivery bar to inspect 4 of the 10 predicted complaints. Search for `package`, open a review to see matching phrases, or export the filtered rows. [View filtered table](docs/filtered.png).

### Input format

Use comma-separated UTF-8 text with one review column named `review`, `reviews`, `review_text`, `Review Text`, `text`, `feedback` or `comment`. Additional fields are ignored. Quote text containing commas or newlines.

```csv
review
"The fabric was soft, but it tore after one wash."
"I love the fit and color."
```

Up to 5,000 data rows and 4,000 characters per review are supported, with a 5 MiB request limit including multipart overhead. Blank rows are skipped. Repeated comments count separately in uploaded batches. Import replaces the batch and refreshing restores the example. The app stores no history. Use non-sensitive data on localhost.

## What the model learned

The public [Women's E-Commerce Clothing Reviews dataset](https://www.kaggle.com/datasets/nicapotato/womens-ecommerce-clothing-reviews) contains 23,486 reviews and ratings. Removing 845 missing texts and eight repeated entries left 22,633. One or two stars map to negative, three to neutral, four or five to positive. Only review text becomes features.

The pipeline fits word unigram and bigram TF-IDF on 14,484 training reviews. Validation macro F1 on 3,622 reviews determines selection. The remaining 4,527 reviews are reserved for final evaluation.

| Model | Validation macro F1 | Test accuracy | Test macro F1 |
| --- | ---: | ---: | ---: |
| Majority baseline | — | 77.05% | 0.290 |
| **Complement Naive Bayes** | **0.6375** | **81.16%** | **0.625** |
| Logistic regression | 0.6096 | 82.55% | 0.591 |
| Balanced logistic regression | 0.6254 | 80.69% | 0.616 |

The selected model found 278 of 474 negative reviews. Ordinary logistic regression found 207. Neutral sentiment was hardest, with F1 of 0.415. Scores are uncalibrated and unfamiliar text can be unscored. Results apply to this apparel dataset. Other retailers, product lines and languages need independent evaluation.

**Category routing** uses weighted keyword rules for product quality, delivery and logistics, pricing, customer service, returns and refunds, and other. The rules agreed with 17 of 22 reference topics in a small illustrative audit. Multi-topic reviews can be misrouted. See [category decisions](results/categories.csv), [training analysis](results/training.png) and [confusion matrices](results/confusion.png).

## Reproduce the work

Run from the repository root with the environment activated.

```bash
python -m unittest discover -s tests -v
python train.py
python category_check.py
```

- The tests run offline against the supplied model. Training fetches the [public ZIP](https://www.kaggle.com/api/v1/datasets/download/nicapotato/womens-ecommerce-clothing-reviews) into `data/reviews.zip` when absent. If Kaggle presents a challenge, download the original archive from the dataset page and place it there. The uncompressed CSV SHA-256 must be `bd93cc515747ad1f87b8bc863c9e40da758509e6db6506a96d06976e61e36ee0`.
- Training uses seed 42 and rewrites `model/sentiment.npz`, the evaluation JSON and both figures. Restart Flask to load new weights. The export check compares test predictions to the fitted classifier. Full error rows stay local in `data/errors.csv`. The report analyzes six mistakes by zero-based source row.
- The category check compares rule outputs with [reference topics](tests/category_labels.csv). The dataset has no official topic labels. Reference topics were assigned with AI assistance for a deliberately selected sample.
- `app.py` handles HTTP requests, `feedback/` contains validation, features, inference, routing and charts, and `templates/` and `static/` provide the interface. The app uses Flask and browser-native charts. No hosted services are required.

## References and disclosure

This project follows Vidhya's Assignment 2 brief, including its mixed delivery example. The original reviews belong to the linked public dataset and are excluded from this repository. The [technical report](docs/technical-report.md) lists the libraries, design decisions and limitations. No third-party project template was reused.

An AI coding assistant produced the code, tests, analysis, documentation and demonstration workflow. The demo uses synthetic narration. Reported sentiment metrics come from actual runs of the included pipeline. The sample CSV is illustrative.
