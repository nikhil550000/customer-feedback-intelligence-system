# Customer Feedback Intelligence System

**Technical report · Vidhya 2026–2027 · Assignment 2**

## From customer reviews to an investigation queue

An e-commerce team needs to find recurring complaints among thousands of comments. A single average rating hides what went wrong. Review desk assigns each review a sentiment, a primary topic and a score. A team member can select a complaint category, inspect the underlying comments and export a filtered list for follow-up.

![Running dashboard with illustrative feedback](dashboard.png)

**Example decision.** In the illustrative batch, 4 of 10 predicted complaints concern delivery. The team could compare promised and actual arrival dates for those orders. The denominator is ten negative predictions, not all 24 reviews. These examples demonstrate the interface and do not estimate a retailer's complaint rate.

### Architecture

1. **Training** · Kaggle archive → checksum and cleaning → stratified partitions → training-only TF-IDF → model comparison → validation selection → held-out evaluation and compressed model.
2. **Inference** · Browser form or CSV → Flask validation → shared text normalization → sentiment model and independent category rules → JSON with predictions, scores and matching phrases.
3. **Investigation** · Browser aggregates the current batch, ranks complaint categories and supports search, filtering, pagination and CSV export. Chart totals stay fixed while filters change the table.

The local app requires no hosted inference or API key. It loads a compressed vocabulary, inverse document frequencies and linear weights without deserializing executable Python objects. The selected model reached **81.16% accuracy and 0.625 macro F1** on 4,527 test reviews.

## Dataset and exploratory analysis

The public [Women's E-Commerce Clothing Reviews](https://www.kaggle.com/datasets/nicapotato/womens-ecommerce-clothing-reviews) dataset contains 23,486 rows. The rating supplies a proxy label. One or two stars mean negative, three neutral and four or five positive. A three-star review can describe mixed feelings. The labels measure agreement with ratings, not independently annotated emotion.

**Audit.** There were 845 blank review texts, 3,810 missing titles and 14 missing values in each of three merchandise hierarchy fields. The title and hierarchy are unused. No ratings were missing or outside 1–5. There were no exact duplicate full rows. Unicode normalization, case folding, whitespace cleanup and punctuation-insensitive text keys exposed eight extra copies. No key had contradictory ratings. The pipeline drops an entire conflicting group if encountered and otherwise keeps one row per key. This left **22,633 reviews**.

| Partition | Negative | Neutral | Positive | Total |
| --- | ---: | ---: | ---: | ---: |
| Train | 1,516 | 1,806 | 11,162 | 14,484 |
| Validation | 379 | 452 | 2,791 | 3,622 |
| Test | 474 | 565 | 3,488 | 4,527 |
| All | 2,369 | 2,823 | 17,441 | 22,633 |

![Training partition frequencies and lengths](../results/training.png)

Training reviews average **59.3 words**, with a median of 58 and an interquartile range of 35–87. Only 236 contain ten or fewer words. Treat brief messages cautiously. Frequent words count occurrences after removing English stop words and tokens shorter than three letters for these charts only. “Dress” dominates both lists. “Fabric” occurs 440 times and “fit” 433 times in negative reviews. These suggest topics to inspect. Word counts alone cannot establish why customers were unhappy.

## Feature engineering and model selection

**Leakage prevention.** After deduplication, a stratified split reserves 20% for testing. A second stratified split reserves 20% of the remainder for validation, both with seed 42. Only review text enters the model. Ratings, recommendations, IDs, age, title and feedback votes never enter the vocabulary. Related items or paraphrases may still appear across partitions. The test measures new review text from the same source.

**Representation.** Word unigrams capture terms such as “itchy”. Adjacent bigrams preserve phrases such as “not good”. The tokenizer retains internal apostrophes and does not remove negation. Sublinear term frequency reduces repetition effects. Inverse document frequency downweights ubiquitous terms, and L2 normalization limits length effects. Retaining features present in at least five and at most 98% of training documents yielded 24,737 features. All candidates share this training-only vocabulary and weighting.

**Comparison.** Complement Naive Bayes estimates word weights from the other classes, which helps when positives dominate. Smoothing uses α = 0.3. Logistic regression learns discriminative weights with C = 5. A second fit uses inverse-frequency class weights to counter majority bias. The constant baseline always predicts the most common training label.

| Model | Validation macro F1 | Test accuracy | Macro precision | Macro recall | Macro F1 | Weighted F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Majority | — | .7705 | .2568 | .3333 | .2901 | .6706 |
| Complement NB | .6375 | .8116 | .6095 | .6441 | .6246 | .8200 |
| Logistic regression | .6096 | .8255 | .6402 | .5620 | .5907 | .8067 |
| Balanced logistic | .6254 | .8069 | .6054 | .6282 | .6156 | .8138 |

**Selection.** Macro F1 averages the three class F1 scores equally. This makes missing a minority class expensive even when 77% of reviews are positive. Complement NB won on validation macro F1 and was frozen before testing. No candidate was refit on validation or test data. Ordinary logistic regression had the highest test accuracy but found only 207 of 474 negatives, versus 278 with Complement NB.

### Selected model on the held-out test set

| Class | Precision | Recall | F1 | Support |
| --- | ---: | ---: | ---: | ---: |
| Negative | .4903 | .5865 | .5341 | 474 |
| Neutral | .3898 | .4442 | .4152 | 565 |
| Positive | .9484 | .9017 | .9245 | 3,488 |

Among 567 predicted negatives, only 278 had one or two stars. Manual inspection matters before acting on alerts. The app applies softmax to the class scores and displays the maximum. Scores below 50% receive a visual flag. This threshold is a review aid, with no claim of calibration. Inputs with no recognized features receive “Unscored”. All test rows were scoreable and the exported model reproduced the classifier's test decisions.

## Confusion matrices and error analysis

Cells show review counts. Darker shading indicates a larger share of the actual class in each row. The selected model missed **314 of 565 neutral reviews**. Of these, 180 went to negative and 134 to positive.

![Test confusion matrices for all four approaches](../results/confusion.png)

### Six individual mistakes

These are paraphrases of held-out errors, identified by zero-based source row in the verified CSV. Explanations are plausible interpretations of the wording. They are not causal attributions.

| Row | Stars → prediction | Interpretation |
| --- | --- | --- |
| 9792 | 4 → Neutral | Softness earned praise, but the customer returned the sweater over fit. Opposing cues can cancel each other. |
| 5737 | 2 → Neutral | The reviewer liked the design but disliked the oversized shape. The opening praise dilutes the later complaint. |
| 22459 | 3 → Negative | A lightweight garment fell short of expectations for a coat. Strong disappointment outweighs a compliment about fit. |
| 22114 | 3 → Positive | The writer loved the jeans but advised sizing up. The enthusiastic opening obscures the sizing caveat. |
| 18417 | 5 → Negative | A damaged sleeve was repaired successfully. Defect words remain prominent even after the problem is resolved. |
| 14001 | 2 → Positive | Praise for design, comfort and drape precedes one decisive complaint about transparency. Local phrases miss the final veto. |

A useful next experiment would label mixed sentiment explicitly and compare clause-level predictions on a new validation set. Keeping the original test set out of tuning is essential.

## Category routing and operational limits

The dataset lacks labels for the six business topics. Transparent keyword rules allow inspection without pretending that star ratings supervise routing. Text is normalized before matching whole words and phrases. A specific phrase outranks a general mention. Among tied topics the largest number of distinct matching cues wins, then the order below. The interface exposes up to three cues. No match routes to Other.

| Priority | Topic | Representative signals |
| --- | --- | --- |
| 1 | Returns and refunds | Exchange, refund, return label |
| 2 | Delivery and logistics | Courier, delivery, missing package |
| 3 | Customer service | Help desk, customer support, staff |
| 4 | Pricing | Overpriced, discount, bargain |
| 5 | Product quality | Torn, poor quality, sizing, fabric |
| 6 | Other | No matched cue |

**Category check.** A separate, AI-assisted review of 22 source rows assigned one reference topic per row before comparing the rules. Keyword searches deliberately included short examples and multi-topic cases. The rules agreed on **17 of 22**. This small, purposive check has no independent human adjudication and cannot estimate population accuracy. The reference and predicted labels are available in [categories.csv](../results/categories.csv).

Two sizing complaints also mentioned shipping costs (10460 and 21436). Shipping won both. A size exchange went to quality (12230). A successful service recovery went to quality (18391), while a repeated defect went to service (2579). A stronger evaluation would use independent reviewers and allow multiple categories before estimating category precision and recall.

### Verification and limits

- The test suite covers normalization, duplicate conflicts, split integrity, feature isolation, exported metadata, all topics, unknown words, CSV quoting and upload limits. Browser checks exercised prediction, import, complaint filtering, pagination and CSV download.
- The model is English and apparel specific. The routing rules handle shipping and support, but sentiment quality on those topics has no separate benchmark. Short reviews, sarcasm and changing vocabulary require manual checks.
- Imported rows are counted as supplied, including repeated feedback. Blank rows are skipped. The app has no persistent customer database or authentication. It is intended for local use with non-sensitive input.
- Further work should measure performance on independently labeled reviews from another retailer, calibrate class scores on fresh validation data and compare multi-label topic routing.

### References and development disclosure

The assignment brief defines the task and supplies the mixed delivery example. The source dataset is linked on the data page. The implementation uses [scikit-learn](https://scikit-learn.org/stable/), [pandas](https://pandas.pydata.org/), [NumPy](https://numpy.org/), [Matplotlib](https://matplotlib.org/) and [Flask](https://flask.palletsprojects.com/). No third-party project template was copied. An AI coding assistant produced the implementation, tests, analysis, documentation and demo workflow. The recording uses synthetic narration. Model metrics were computed by running the training pipeline.
