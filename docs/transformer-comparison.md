# DistilRoBERTa vs the dashboard SVM

DistilRoBERTa classified **7,001 of 8,764** held-out reviews correctly. The SVM classified 6,480 correctly. That is 521 additional correct predictions, **5.94 percentage points** higher accuracy and **22.8% fewer errors** on the same test set.

[Recorded metrics](../results/distilroberta.json) · [Training script](../finetune.py) · [Run in Colab](https://colab.research.google.com/github/nikhil550000/customer-feedback-intelligence-system/blob/main/retail_finetuning.ipynb)

## Results on 127 unseen companies

| Metric | Multi-sector SVM | DistilRoBERTa |
| --- | ---: | ---: |
| Accuracy | 73.94% | **79.88%** |
| Macro F1 | 0.6843 | **0.7405** |
| Negative F1 | 0.7516 | **0.8132** |
| Neutral F1 | 0.4395 | **0.5035** |
| Positive F1 | 0.8618 | **0.9049** |
| Negative precision | 78.98% | **84.53%** |
| Negative recall | 71.68% | **78.35%** |

**Business impact.** Among 2,956 one- and two-star reviews, DistilRoBERTa identified 2,316, compared with 2,119 for the SVM. It also reduced false negative-sentiment alerts from 564 to 424. Of the 1,487 three-star reviews, it identified 838 and missed 649. Mixed feedback still needs human review.

**Where they disagree.** DistilRoBERTa was correct on 1,065 reviews that the SVM missed. The SVM was correct on 544 that DistilRoBERTa missed. Both were right on 5,936 and both missed 1,219.

## Confusion matrices

Each cell gives the number of reviews. The rows use the star-derived reference label. The columns show the model prediction.

| Model | Reference | Negative | Neutral | Positive |
| --- | --- | ---: | ---: | ---: |
| SVM | Negative | 2,119 | 720 | 117 |
| SVM | Neutral | 420 | 793 | 274 |
| SVM | Positive | 144 | 609 | 3,568 |
| DistilRoBERTa | Negative | 2,316 | 578 | 62 |
| DistilRoBERTa | Neutral | 376 | 838 | 273 |
| DistilRoBERTa | Positive | 48 | 426 | 3,847 |

## How the experiment worked

The Colab run used a T4 GPU, the [DistilRoBERTa base checkpoint](https://huggingface.co/distilbert/distilroberta-base/tree/fb53ab8802853c8e4fbdbcd0529f21fc6f459b2b) and [training code at a991f66](https://github.com/nikhil550000/customer-feedback-intelligence-system/blob/a991f66/finetune.py). All encoder layers and the classification head were trained. Settings were batch size 32, a maximum of 192 tokens, AdamW with a peak learning rate of 0.00002, linear warmup and decay, mixed precision and seed 42.

The [Trustpilot UK retail split](technical-report.md) supplied 29,409 training reviews from 403 companies and 7,110 validation reviews from 101 other companies. The dashboard SVM had 106,694 training reviews including additional sectors. The two systems share the test set, but differ in training data as well as model architecture. The retail-only SVM trained on the same 29,409 reviews scored 73.40% accuracy and 0.6740 macro F1.

| Epoch | Validation accuracy | Validation macro F1 | Neutral logit adjustment |
| --- | ---: | ---: | ---: |
| 1 | 78.44% | 0.7251 | +0.30 |
| **2** | **79.18%** | **0.7365** | **+0.75** |
| 3 | 79.14% | 0.7350 | +0.45 |

Validation macro F1 selected epoch 2. The neutral offset was selected on validation, then a temperature of 1.2 minimized validation log loss over the candidate temperatures. The training script checks all split fingerprints and confirms the frozen SVM confusion matrix matches its [published evaluation](../results/evaluation.json). It scores the selected checkpoint on the retail test only after model selection.

## Reproducing and interpreting the run

Run all cells in the linked notebook with a GPU. It downloads the public dataset and base weights, trains the model, and exports the comparison JSON and a checkpoint ZIP. To run the same experiment from a local Python environment with GPU-enabled PyTorch, install `requirements-transformer.txt` and run `python finetune.py --mode retail --batch-size 32`. Outputs go to `runs/retail/`. The large checkpoint is excluded from Git. GPU results can vary between runs.

**Scope.** These results measure agreement with ratings on the existing retail benchmark. The separate Amazon numbers in the original report apply to the earlier models only. Topic routing and the dashboard's review flags were not part of this experiment. The dashboard continues to use the bundled SVM for offline inference. DistilRoBERTa is the stronger candidate for sentiment quality. Measure CPU latency and revisit the flag threshold before switching the application.
