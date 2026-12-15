# Customer Feedback Intelligence System

**Vidhya 2026–2027 · Assignment 2 · Technical report**

## Finding complaints across unfamiliar retailers

A retailer needs to find recurring problems among thousands of reviews. A star average cannot identify whether the team should investigate shipping, product defects or support. Review desk predicts sentiment, assigns business topics and flags uncertain cases for inspection. The primary benchmark asks how well the system works for companies unseen during training.

![Working application with 30 illustrative reviews](dashboard.png)

**From an alert to a decision.** In this example, 4 of 10 predicted negatives concern delivery. A team member can inspect the four rows, search for package problems and export matching comments. The next check would compare arrival dates against delivery commitments. These comments demonstrate the workflow and do not estimate complaint prevalence.

### Architecture

1. **Offline training** · Verified archive → normalized text and proxy labels → company split → training-only TF-IDF → validation selection → compressed model and evaluation files.
2. **Local inference** · A Flask endpoint validates one review or a CSV. A linear classifier scores the text. A separate rules module finds topics and decides which reviews need inspection.
3. **Browser analysis** · JavaScript groups results by sentiment and primary topic. Filters affect the table and CSV export. The main charts retain the batch totals.

**Main finding.** The original clothing model reached 81.16% accuracy on a clothing test set. On this new benchmark it reached only 56.95%. The revised model reached **73.94% accuracy and 0.684 macro F1** on those same 8,764 reviews. The benchmark change is essential to interpreting the improvement.

## Data selection, cleaning and exploration

The [original apparel data](https://www.kaggle.com/datasets/nicapotato/womens-ecommerce-clothing-reviews) contained 22,641 nonblank comments. Only 75 mentioned delivery, shipping or a courier. Just 22 mentioned customer service, customer support or customer care. These are case-insensitive keyword checks, not annotations. The revised retail training partition contains 8,072 and 3,373 such mentions respectively.

The [UK Trustpilot collection](https://www.kaggle.com/datasets/jerassy/trustpilot-reviews-123k) contains 123,181 reviews. Eight sectors contributed 45,528 records covering shopping, beauty, home, electronics, pets, food, sports and hobbies. These sectors also contain services. The dataset does not represent a single retailer's natural rating distribution.

**Audit.** The four required fields had no missing values or invalid ratings. Unicode normalization, case folding and whitespace cleanup found two repeated text instances. After masking obvious star expressions, numbers, URLs and email patterns, two reviews lacked usable tokens. Deduplication by token sequence removed 239 rows in conflicting-rating groups and four further copies. This left 45,283 reviews across 631 normalized company domains. The program uses review bodies only. Ratings of 1–2 mean negative, 3 neutral and 4–5 positive.

| Retail partition | Companies | Negative | Neutral | Positive | Total |
| --- | ---: | ---: | ---: | ---: | ---: |
| Train | 403 | 10,375 | 5,109 | 13,925 | 29,409 |
| Validation | 101 | 2,375 | 1,286 | 3,449 | 7,110 |
| Test | 127 | 2,956 | 1,487 | 4,321 | 8,764 |

![Retail training data only](../results/training.png)

Training reviews have a median of 49 words and a mean of 60.5. Negatives average 75.6 words versus 48.2 for positives. After stop-word filtering for the charts only, “order” occurs 3,851 times and “delivery” 3,538 times in negative reviews. These counts suggest topics to investigate, not causes.

## Feature engineering and model selection

**Leakage controls.** Two grouped splits with seed 42 reserve 20% of domains for testing and 20% of remaining domains for validation. No company domain or normalized text key crosses partitions. The expanded training set adds 77,285 examples from the other 14 sectors after excluding retail companies and matching text. It contains 106,694 reviews from 1,452 domains. Titles, company labels, dates, sectors and ratings never enter the classifier. Paraphrases or related brands can still cross boundaries.

**Features.** Word unigrams encode terms like “broken” and adjacent bigrams capture phrases such as “never arrived”. The tokenizer retains internal apostrophes and negation. Log-scaled term frequencies reduce repetition effects. IDF downweights common terms and L2 normalization controls document length. Training-only vocabulary limits of five documents minimum and 98% maximum retained 54,011 retail features and 161,446 multi-sector features.

**Candidates.** Complement Naive Bayes uses smoothing α = 0.3. Logistic regression uses C = 5. Linear support vector machines use C = 0.5 and inverse-frequency class weights. The SVMs test a neutral margin adjustment from 0 to 0.4 in steps of 0.1. Both selected +0.3 on validation. Adding this value to the neutral decision score makes the classifier more willing to recognize the smallest class. A single temperature chosen by validation log loss (0.75) rescales the winning model's scores before softmax without changing their order.

| Model | Validation macro F1 | Test accuracy | Macro precision | Macro recall | Macro F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Majority | — | .4930 | .1643 | .3333 | .2202 |
| Frozen apparel model | — | .5695 | .5054 | .5016 | .4916 |
| Retail Complement NB | .6181 | .7545 | .6619 | .6372 | .6215 |
| Retail logistic regression | .6606 | .7571 | .6649 | .6570 | .6551 |
| Retail SVM | .6845 | .7340 | .6760 | .6792 | .6740 |
| Multi-sector SVM | .6975 | .7394 | .6882 | .6920 | .6843 |

**Selection.** Macro F1 gives each class equal weight. The multi-sector SVM won on validation before test scoring. Logistic regression achieved higher test accuracy but recognized only 400 of 1,487 neutral reviews versus 793. The expanded SVM gained 0.010 macro F1 over the retail SVM. The bigger improvement came from moving beyond apparel.

### Selected model on unseen companies

| Class | Precision | Recall | F1 | Support |
| --- | ---: | ---: | ---: | ---: |
| Negative | .7898 | .7168 | .7516 | 2,956 |
| Neutral | .3737 | .5333 | .4395 | 1,487 |
| Positive | .9012 | .8257 | .8618 | 4,321 |

Negative precision improved from 49.5% to 79.0%, but the new model caught one fewer negative than the original (2,119 versus 2,120). If missing complaints matters most, retail Complement NB merits consideration. It found 2,607 negatives but recognized only 233 neutral cases.

## Confusion matrices and error analysis

Rows are actual star-derived classes. Columns are predictions. Darker cells indicate larger fractions of the row. The original model abstained on five positive examples. Those count as errors and appear separately in the evaluation JSON. The selected model scored all test rows.

![Six comparisons on the same test set](../results/confusion.png)

### Six mistakes from the held-out set

These examples paraphrase actual errors by zero-based source CSV row. Explanations are hypotheses based on wording.

| Row | Stars → prediction | Interpretation |
| --- | --- | --- |
| 65 | 5 → Neutral | A customer appreciates avoiding a shop visit. Indirect praise is harder to recognize than a direct compliment. |
| 78 | 4 → Negative | The text describes a delayed refund despite four stars. The rating itself may be a poor proxy here. |
| 98 | 3 → Positive | A customer struggles to contact the seller. Unusual spelling and indirect wording obscure the complaint. |
| 120 | 2 → Positive | Initial praise precedes a decline in service. A short phrase model can miss the reversal in time. |
| 283 | 3 → Negative | Repeated login failures dominate the wording even though the customer ultimately regained access. |
| 294 | 2 → Neutral | Slow delivery and failed tracking appear as a factual account without strongly emotional language. |

### Transfer check on a separate collection

The [Amazon Trustpilot archive](https://www.kaggle.com/datasets/nguyentuongquang/review-and-rating-for-amazon) contains 12,948 reviews. The US and GB filter retained 10,562 rows. Removing eight conflicting rows, 13 duplicate copies and eight overlapping keys left 10,533. The frozen apparel model reached 70.01% accuracy and 0.525 macro F1. The revised model reached **86.82% and 0.697**. Only 470 reviews were neutral and neutral F1 was 0.267. This test uses the same review platform and a different class mix. It cannot establish performance on unrelated sources.

## Business routing and practical limits

No official labels exist for the requested business topics. Whole-word and phrase rules make routing inspectable. Specific cues outrank general mentions. More distinct cues break ties, then the order below. The first topic contributes to chart totals. Additional matches remain visible in review details and exported data.

| Topic | Representative signals |
| --- | --- |
| Returns and refunds | Refund, exchange, money back |
| Delivery and logistics | Courier, tracking, missing package |
| Customer service | Help desk, agent, customer care |
| Pricing | Discount, expensive, value for money |
| Product quality | Broken, faulty, sizing, stitching |
| Other | No matched cue |

**Category check.** A fixed sample of 36 retail reviews of 55–145 characters (seed 314) received AI-assisted primary topic labels. The rules matched 27 primary topics and included the expected topic among all matches for 28. The [row-level results](../results/categories.csv) are a development audit. The rules were developed with visibility into examples. The small sample lacks a primary pricing label and independent adjudication. It cannot establish general category accuracy.

**Review queue.** Unknown vocabulary, a score below 70% or a complaint phrase in a non-negative review triggers inspection. This catches the mixed delivery example even though the model predicts neutral. The queue flagged **4,467 of 8,764** test reviews. Among the remaining 4,297 reviews, 3,943 matched the rating. The 91.76% agreement in this subset comes at the cost of reviewing half the batch. The score is a model estimate, not a guarantee.

### Verification and next steps

- The offline tests cover data isolation, duplicate conflicts, score handling, topic routing, review flags, CSV validation and file limits. Browser checks cover the evidence table, prediction, queue, upload, filters, pagination and download.
- Local inference avoids sending feedback to external APIs. The app is intended for non-sensitive reviews on localhost. Matching and masking do not guarantee anonymization.
- English word features can miss sarcasm, misspellings and changes of opinion. Geographic filters do not guarantee English. Further work should label mixed sentiment and multiple topics independently and estimate review workload on another retailer's data before deployment.

### References and development disclosure

The assignment brief defines the task and supplies the delivery example. Source datasets are linked above. Libraries include [scikit-learn](https://scikit-learn.org/stable/), [SciPy](https://scipy.org/), [pandas](https://pandas.pydata.org/), [NumPy](https://numpy.org/), [Matplotlib](https://matplotlib.org/) and [Flask](https://flask.palletsprojects.com/). The student selected the project and directed the reevaluation of data and performance. AI assistance supported architecture, implementation, experiments, documentation and preparation of the silent demo. The student chose to record the explanation personally.
