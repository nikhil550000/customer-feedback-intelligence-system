# Customer Feedback Intelligence System

**Vidhya 2026–2027 · Assignment 2 · Technical report**

## Finding complaints across unfamiliar retailers

A retailer needs to find recurring problems among thousands of reviews. A star average cannot identify whether the team should investigate shipping, product defects or support. Review desk predicts sentiment, assigns business topics and flags uncertain cases for inspection. The primary benchmark asks how well the system works for companies unseen during training.

![Working application with 30 illustrative reviews](dashboard.png)

**From an alert to a decision.** DistilRoBERTa flags 11 negative reviews in the sample. Five concern delivery. A team member can filter those five rows, search for package problems and export the matching comments to compare against delivery commitments. These illustrative comments cannot estimate real complaint prevalence.

### Architecture

1. **Training** · Group companies into separate splits. Train classical classifiers and fine-tune two encoders. Use validation to choose settings, then evaluate on held-out companies.
2. **Local inference** · Flask validates the input. The selected model scores sentiment on the CPU. Separate rules identify topics and mark reviews for inspection.
3. **Browser analysis** · JavaScript groups results by sentiment and primary topic. Filters affect the table and CSV export. The main charts retain the batch totals.

**Main finding.** DistilRoBERTa reached **79.88% accuracy** and found 197 more negative reviews than the multi-sector SVM. DeBERTa-v3-small scored the highest macro F1 at **0.7483**. The dashboard prioritizes finding complaints and defaults to DistilRoBERTa when installed.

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

## Classical models and feature engineering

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

### Multi-sector SVM on unseen companies

| Class | Precision | Recall | F1 | Support |
| --- | ---: | ---: | ---: | ---: |
| Negative | .7898 | .7168 | .7516 | 2,956 |
| Neutral | .3737 | .5333 | .4395 | 1,487 |
| Positive | .9012 | .8257 | .8618 | 4,321 |

Negative precision improved from 49.5% to 79.0%, but the new model caught one fewer negative than the original (2,119 versus 2,120). If missing complaints matters most, retail Complement NB merits consideration. It found 2,607 negatives but recognized only 233 neutral cases.

## SVM error analysis and transfer

Rows are actual star-derived classes. Columns are predictions. Darker cells indicate larger fractions of the row. The original model abstained on five positive examples. Those count as errors and appear separately in the evaluation JSON. The selected model scored all test rows.

![Six comparisons on the same test set](../results/confusion.png)

### Six SVM mistakes from the held-out set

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

The [Amazon Trustpilot archive](https://www.kaggle.com/datasets/nguyentuongquang/review-and-rating-for-amazon) contains 12,948 reviews. The US and GB filter retained 10,562 rows. Removing eight conflicting rows, 13 duplicate copies and eight overlapping keys left 10,533. The frozen apparel model reached 70.01% accuracy and 0.525 macro F1. The multi-sector SVM reached **86.82% and 0.697**. Only 470 reviews were neutral and neutral F1 was 0.267. This test uses the same review platform and a different class mix. It cannot establish performance on unrelated sources.

## Fine-tuning and model choice

Both encoders trained on 29,409 retail reviews from 403 companies. We used 7,110 reviews from 101 other companies for validation and tested on 8,764 reviews from 127 further companies. The multi-sector SVM also used training data from other sectors.

**Training.** We updated all encoder layers and a three-class classification head for three epochs on a Colab T4. Both runs used AdamW, a peak learning rate of 0.00002, batch size 32, a 192-token limit, mixed precision and seed 42. Each encoder used its own tokenizer. Review text went through the same masking and normalization as the classical models.

| Held-out metric | Multi-sector SVM | DistilRoBERTa | DeBERTa-v3-small |
| --- | ---: | ---: | ---: |
| Correct reviews | 6,480 | 7,001 | 6,998 |
| Accuracy | 73.94% | 79.88% | 79.85% |
| Macro F1 | 0.6843 | 0.7405 | 0.7483 |
| Negative recall | 71.68% | 78.35% | 74.36% |
| Neutral F1 | 0.4395 | 0.5035 | 0.5340 |
| Negative reviews found | 2,119 | 2,316 | 2,198 |
| False complaint alerts | 564 | 424 | 333 |

### How we selected the checkpoints

Validation macro F1 selected epoch 2 for DistilRoBERTa (0.7365) and epoch 3 for DeBERTa (0.7445). We added 0.75 and 0.90 respectively to their neutral scores before softmax. Validation log loss selected temperatures of 1.2 and 1.5. The dashboard applies these settings before displaying a score.

### Which model should a retailer use?

DistilRoBERTa found 118 more complaints. DeBERTa issued 91 fewer false alerts and correctly classified 124 more three-star reviews. A team with limited review capacity may prefer DeBERTa. The selector reruns the current batch locally and preserves its filters. The bundled SVM works without transformer dependencies.

**Uncertainty.** We reloaded both checkpoints and reproduced the test matrices. Only DistilRoBERTa was correct on 405 reviews and only DeBERTa was correct on 402. Across 5,000 paired resamples of the 127 test companies, the 95% interval for the accuracy difference spanned −0.74 to +0.63 percentage points and the macro F1 interval spanned −0.0005 to +0.0158 (DeBERTa minus DistilRoBERTa). Neither comparison establishes an overall winner.

**Scope.** These measurements cover one training seed and a single review platform. Text after 192 tokens may be lost. The Amazon transfer results on the preceding page apply only to the classical models.

Base checkpoints and implementation sources include [DistilRoBERTa](https://huggingface.co/distilbert/distilroberta-base), [DeBERTa-v3-small](https://huggingface.co/microsoft/deberta-v3-small), [PyTorch](https://pytorch.org/) and [Transformers](https://huggingface.co/docs/transformers). The [paired analysis](https://github.com/nikhil550000/customer-feedback-intelligence-system/blob/main/docs/transformer-comparison.md) includes the confusion matrices.

## Where the dashboard model fails

We ran the installed DistilRoBERTa checkpoint on the first 120 held-out reviews between 52 and 145 characters, ordered by original CSV row. Twenty predictions disagreed with the rating. The subset is for diagnosis only. It cannot estimate test accuracy.

| Source row | Stars | Prediction | Score | Possible explanation |
| --- | ---: | --- | ---: | --- |
| 78 | 4 | Negative | 85.5% | A customer describes waiting six weeks for a refund. The wording is much less favorable than the rating. |
| 120 | 2 | Neutral | 48.6% | Earlier praise and a later decline in service compete within one sentence. |
| 154 | 1 | Neutral | 54.4% | The writer contrasts quick payment collection with late orders and unanswered messages. The contrast may obscure the complaint. |
| 283 | 3 | Negative | 75.3% | Repeated login failures dominate the text even though a password reset eventually helped. |
| 286 | 3 | Positive | 97.9% | The body praises the interface and products without describing a drawback. Even a high score can disagree with the rating. |
| 294 | 2 | Neutral | 69.1% | A factual account of slow delivery and failed tracking conveys dissatisfaction indirectly. |

### What the examples change

The default model gained 521 correct predictions over the multi-sector SVM across the full test set, but both models missed rows 78, 120, 283 and 294. Row 120 changed from positive to neutral and remained wrong against its two-star label. A different architecture cannot resolve every disagreement between the review body and the rating.

**Review policy.** The 70% threshold catches rows 120, 154 and 294. Row 286 passes it with a 97.9% score. A confidence threshold alone cannot identify every labeling disagreement. Human checks should include some high-scoring cases.

**Next evaluation.** Ask two reviewers to label sentiment from text without seeing stars or predictions. Record disagreements, separate mixed sentiment from indifference, and assess how often each model routes actionable complaints correctly at a fixed review budget.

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

**Review queue.** Unknown vocabulary, a score below 70% or a complaint phrase in a non-negative review triggers inspection. This catches the mixed delivery example even though the model predicts neutral. In the SVM evaluation, the queue flagged **4,467 of 8,764** test reviews. Among the remaining 4,297 reviews, 3,943 matched the rating. The 91.76% agreement in this subset comes at the cost of reviewing half the batch. The same 70% threshold needs separate validation for each transformer.

### Verification and next steps

- The offline tests cover data isolation, duplicate conflicts, score handling, topic routing, review flags, CSV validation and file limits. Browser checks cover the evidence table, prediction, queue, upload, filters, pagination and download.
- Local inference avoids sending feedback to external APIs. The app is intended for non-sensitive reviews on localhost. Matching and masking do not guarantee anonymization.
- English word features can miss sarcasm, misspellings and changes of opinion. Geographic filters do not guarantee English. Further work should label mixed sentiment and multiple topics independently and estimate review workload on another retailer's data before deployment.

### References and development disclosure

The assignment brief defines the task and supplies the delivery example. Source datasets are linked above. Libraries include [scikit-learn](https://scikit-learn.org/stable/), [SciPy](https://scipy.org/), [pandas](https://pandas.pydata.org/), [NumPy](https://numpy.org/), [Matplotlib](https://matplotlib.org/) and [Flask](https://flask.palletsprojects.com/). The student selected the project, requested stronger data and evaluation, and directed the comparison of DistilRoBERTa and DeBERTa. AI assistance supported architecture, implementation, experiments, documentation and preparation of the silent demo. The student chose to record the explanation personally.
