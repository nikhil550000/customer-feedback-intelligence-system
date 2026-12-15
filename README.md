# Customer Feedback Intelligence System

**Review desk** helps a retail team decide which customer complaints to investigate. It combines local sentiment classification, six explainable business categories and a review queue for uncertain or mixed feedback.

[Captioned silent demo · 3:41](https://github.com/nikhil550000/customer-feedback-intelligence-system/raw/refs/heads/main/docs/demo.mp4) · [Speaking guide](docs/demo-script.md) · [Technical report (PDF)](docs/technical-report.pdf) · [Report in Markdown](docs/technical-report.md) · [Evaluation JSON](results/evaluation.json)

![Dashboard with illustrative feedback, complaint breakdown and review queue](docs/dashboard.png)

## Which model catches more complaints?

We scored the same 8,764 reviews from 127 unseen companies. Both transformers trained on the same 29,409 retail reviews.

| Model | Accuracy | Macro F1 | Negative reviews found | Neutral reviews found |
| --- | ---: | ---: | ---: | ---: |
| Dashboard SVM | 73.94% | 0.6843 | 2,119 | 793 |
| [DistilRoBERTa](results/distilroberta.json) | **79.88%** | 0.7405 | **2,316** | 838 |
| [DeBERTa-v3-small](results/deberta.json) | 79.85% | **0.7483** | 2,198 | **962** |

Only three correct predictions separate the transformers. DistilRoBERTa found 118 more negative reviews. DeBERTa made 91 fewer false complaint alerts and identified 124 more three-star reviews. The [paired evaluation](results/paired.json) shows uncertainty around both overall differences. The dashboard uses **DistilRoBERTa** by default when installed. Choose DeBERTa or the bundled SVM in the header to rescore the same batch locally.

[Comparison and confusion matrices](docs/transformer-comparison.md) · [GPU notebook](https://colab.research.google.com/github/nikhil550000/customer-feedback-intelligence-system/blob/main/retail_finetuning.ipynb) · [Replay both checkpoints](compare_encoders.py)

## How well does the SVM baseline transfer?

The original apparel classifier achieved 81.16% accuracy on clothing reviews, but its vocabulary transferred poorly to service and delivery complaints. The revised evaluation holds out entire companies. **Both versions scored the same reviews** in each comparison.

| Evaluation | Reviews | Original accuracy | New accuracy | Original macro F1 | New macro F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Retail test · 127 unseen companies | 8,764 | 56.95% | **73.94%** | 0.492 | **0.684** |
| [Separate Amazon collection](results/transfer.json) · US and GB | 10,533 | 70.01% | **86.82%** | 0.525 | **0.697** |

Both collections come from Trustpilot. The Amazon sample has fewer three-star reviews and is a separate transfer check. Its neutral F1 is only 0.267. The primary result is the first row.

Among classical models, the multi-sector linear support vector machine won on validation macro F1. Retail logistic regression achieved higher overall test accuracy (75.71%), but identified only 400 of 1,487 three-star reviews. The selected model identified 793. See [model comparison](docs/performance.png), [confusion matrices](results/confusion.png) and [training data analysis](results/training.png).

## Run locally

Use Python 3.13, tested on Windows. The app runs on the CPU and needs no API key or cloud account. If you already extracted the submission ZIP, start with the virtual environment command inside the project folder. The full package includes both checkpoints in `runs/`, so skip both `install_models.py` commands there.

```bash
git clone https://github.com/nikhil550000/customer-feedback-intelligence-system.git
cd customer-feedback-intelligence-system
python -m venv .venv
```

Activate with `.venv\Scripts\Activate.ps1` in PowerShell or `source .venv/bin/activate` on macOS/Linux. If PowerShell restricts activation, substitute `.venv\Scripts\python.exe` for `python` below.

```bash
python -m pip install -r requirements-transformer.txt
python install_models.py
python install_models.py deberta
python app.py
```

The first installer downloads the 307 MB DistilRoBERTa archive. The second adds the optional 452 MB DeBERTa archive. Both [release files](https://github.com/nikhil550000/customer-feedback-intelligence-system/releases/tag/retail-v1) include upstream notices. The installer verifies the SHA-256 digest before unpacking into `runs/` and refuses to replace an existing checkpoint. To use release ZIPs downloaded separately, add `--from-dir PATH_TO_FOLDER` to each installer command.

**Lightweight setup.** For the bundled SVM only, install `requirements.txt` and run `python app.py`. This path needs no checkpoint download. With the transformer dependencies installed, the app prefers DistilRoBERTa, then DeBERTa, then the SVM. The model selector shows the active model. Switching reruns the batch and keeps the current filters. The first request loads weights into memory and large CSVs take longer. Transformer predictions use up to 192 tokens per review.

Open [127.0.0.1:5000](http://127.0.0.1:5000). Stop with Ctrl+C. Restart the server after retraining.

## Try it

1. Select **Analyze review**. Enter “The product is good, but delivery took two weeks longer than expected.” The model predicts neutral and the rules identify delivery. The warning highlights a possible missed complaint. [View the prediction](docs/prediction.png).
2. Open **Needs review** to see uncertain predictions, unrecognized text and potential complaints inside non-negative reviews. A flag never changes the sentiment label.
3. Select **Import CSV** and choose [sample.csv](static/sample.csv). DistilRoBERTa labels the 30 illustrative comments as 14 positive, 5 neutral and 11 negative. None are used to measure performance.
4. Click the delivery bar to inspect five negative reviews with DistilRoBERTa. Search for `package` and export the matching rows. [View the filtered table](docs/filtered.png).

Use one comma-separated UTF-8 column named `review`, `reviews`, `review_text`, `Review Text`, `text`, `feedback` or `comment`. Other fields are ignored. Quote commas and newlines.

```csv
review
"The support team resolved my issue quickly."
"The package arrived late, and the screen was cracked."
```

Limits are 5,000 rows, 4,000 characters per review and 5 MiB per request including multipart overhead. Blank comments are skipped. Repeated input rows count separately. Imports replace the batch. Reload restores the sample. Use non-sensitive data on localhost.

## Reproduce the results

```bash
python -m unittest discover -s tests -v
python train.py
python category_check.py
python transfer_check.py
```

The tests run offline. The other commands fetch public archives on demand, verify the CSV hashes and write results under `results/`. If Kaggle requires an interactive download, save the original ZIP using the path below.

| Source | Local archive | How it is used |
| --- | --- | --- |
| [Trustpilot Reviews 123k](https://www.kaggle.com/datasets/jerassy/trustpilot-reviews-123k) | `data/market.zip` | Eight retail-related sectors for the benchmark. Other sectors supply additional training examples. |
| [Amazon reviews and ratings](https://www.kaggle.com/datasets/nguyentuongquang/review-and-rating-for-amazon) | `data/shop.zip` | Separate frozen-model comparison only |
| [Clothing reviews](https://www.kaggle.com/datasets/nicapotato/womens-ecommerce-clothing-reviews) | No download required | [Original training code](https://github.com/nikhil550000/customer-feedback-intelligence-system/tree/2ee3947) and frozen apparel baseline |

Only review text enters the classifier. Ratings supply proxy labels. Scores of one or two mean negative, three neutral, and four or five positive. Deduplication and company grouping precede training. The data audit, validation grid and per-class scores are in [evaluation.json](results/evaluation.json). Full error rows stay local in `data/errors.csv`.

| Component | Responsibility |
| --- | --- |
| [Dataset preparation](feedback/dataset.py) | Validate source, clean text, remove repeats, separate companies |
| [Training](train.py) and [inference](feedback/sentiment.py) | TF-IDF, model comparison, score scaling, portable NumPy weights |
| [Fine-tuning](finetune.py) and [model selection](feedback/inference.py) | Locally loaded checkpoints, validation settings and CPU batch scoring |
| [Routing](feedback/categories.py) | Product quality, delivery and logistics, pricing, customer service, returns and refunds, other |
| [CSV handling](feedback/inputs.py) and [Flask app](app.py) | Validate input and return predictions with matched phrases |
| [Browser interface](static/app.js) | Aggregate, filter and export the current batch |

Topic rules matched the primary reference topic on 27 of 36 short reviews in a [small illustrative audit](results/categories.csv). This is a development check with AI-assisted references. It cannot establish category accuracy in production.

## Development disclosure

The project follows Vidhya Assignment 2, including the mixed delivery example. The student selected the project, requested a broader dataset, directed the transformer comparison, and chose a self-narrated presentation format. AI assistance was used for architecture, implementation, data analysis, testing, documentation and preparation of the silent recording. Metrics come from executed experiments. The report lists the open-source libraries and data references.
