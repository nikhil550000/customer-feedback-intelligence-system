# Choosing a retail sentiment classifier

DistilRoBERTa classified **7,001 of 8,764** reviews correctly. DeBERTa-v3-small classified **6,998** correctly. Both improved on the dashboard SVM's 6,480. The practical difference is which reviews reach the complaint queue.

| Held-out metric | Dashboard SVM | DistilRoBERTa | DeBERTa-v3-small |
| --- | ---: | ---: | ---: |
| Accuracy | 73.94% | **79.88%** | 79.85% |
| Macro F1 | 0.6843 | 0.7405 | **0.7483** |
| Negative F1 | 0.7516 | **0.8132** | 0.8012 |
| Neutral F1 | 0.4395 | 0.5035 | **0.5340** |
| Positive F1 | 0.8618 | 0.9049 | **0.9097** |
| Negative precision | 78.98% | 84.53% | **86.84%** |
| Negative recall | 71.68% | **78.35%** | 74.36% |

**If missing complaints is costly**, DistilRoBERTa found 2,316 of 2,956 one- and two-star reviews. It caught 197 more than the dashboard SVM and 118 more than DeBERTa.

**If staff time is scarce**, DeBERTa sent 333 false complaint alerts, compared with 424 for DistilRoBERTa and 564 for the SVM. DeBERTa also recognized 962 of the 1,487 three-star reviews. Its neutral precision was only 45.46%, so reviewers should inspect the text before acting. The rating is a proxy for sentiment and can hide mixed feedback.

## How close were the models?

We reloaded both transformer checkpoints and reproduced their confusion matrices on the same reviews. The models agreed on 7,903 predictions and disagreed on 861.

| Outcome on a review | Count |
| --- | ---: |
| Both correct | 6,596 |
| Only DistilRoBERTa correct | 405 |
| Only DeBERTa correct | 402 |
| Both wrong | 1,361 |

The [paired analysis](../compare_encoders.py) resampled 127 test companies with replacement 5,000 times, keeping each company's reviews together and using the same draw for both models. The table reports DeBERTa minus DistilRoBERTa and the 2.5th and 97.5th percentiles.

| Difference | Observed | 95% bootstrap interval |
| --- | ---: | ---: |
| Accuracy in percentage points | −0.034 | −0.737 to +0.633 |
| Macro F1 | +0.0078 | −0.0005 to +0.0158 |

Both intervals include zero. This test provides no clear overall winner. It covers variation across companies for one training seed. Training randomness and changes of platform remain unmeasured.

[DistilRoBERTa results](../results/distilroberta.json) · [DeBERTa results](../results/deberta.json) · [Paired results](../results/paired.json)

## Confusion matrices

Rows give the star-derived reference label. Columns give the prediction.

| Model | Reference | Negative | Neutral | Positive |
| --- | --- | ---: | ---: | ---: |
| SVM | Negative | 2,119 | 720 | 117 |
| SVM | Neutral | 420 | 793 | 274 |
| SVM | Positive | 144 | 609 | 3,568 |
| DistilRoBERTa | Negative | 2,316 | 578 | 62 |
| DistilRoBERTa | Neutral | 376 | 838 | 273 |
| DistilRoBERTa | Positive | 48 | 426 | 3,847 |
| DeBERTa | Negative | 2,198 | 704 | 54 |
| DeBERTa | Neutral | 300 | 962 | 225 |
| DeBERTa | Positive | 33 | 450 | 3,838 |

## Controlled experiment

Both runs used the [Trustpilot UK retail split](technical-report.md) with 29,409 training reviews from 403 companies, 7,110 validation reviews from 101 other companies and 8,764 test reviews from 127 further companies. The training script checks split fingerprints and reproduces the [frozen SVM matrix](../results/evaluation.json). The dashboard SVM had 106,694 training reviews across multiple sectors. A retail-only SVM trained on the same 29,409 reviews reached 73.40% accuracy and 0.6740 macro F1.

We fine-tuned all layers and the classification head on a Colab T4. Both runs used batch size 32, a 192-token limit, AdamW with a peak learning rate of 0.00002, linear warmup and decay, mixed precision and seed 42. Each model used its own tokenizer, so the same token limit can cover different amounts of text.

| Model | Epoch | Validation accuracy | Validation macro F1 | Neutral logit offset |
| --- | ---: | ---: | ---: | ---: |
| DistilRoBERTa | 1 | 78.44% | 0.7251 | +0.30 |
| DistilRoBERTa | **2** | **79.18%** | **0.7365** | +0.75 |
| DistilRoBERTa | 3 | 79.14% | 0.7350 | +0.45 |
| DeBERTa | 1 | 79.28% | 0.7382 | +0.60 |
| DeBERTa | 2 | 78.90% | 0.7405 | +0.90 |
| DeBERTa | **3** | **79.02%** | **0.7445** | +0.90 |

Validation macro F1 selected the epoch and neutral adjustment. Validation log loss selected the temperature, 1.2 for DistilRoBERTa and 1.5 for DeBERTa. The script evaluated the chosen checkpoint on the test split after selection. The recorded training times were 238 and 436 seconds respectively. These times do not measure inference speed.

## Reproduce the comparison

Open the [Colab notebook](https://colab.research.google.com/github/nikhil550000/customer-feedback-intelligence-system/blob/main/retail_finetuning.ipynb) on a GPU. Run all cells with `distilroberta`, then choose `deberta` and run all cells again in the same runtime. Keep the exported archives before disconnecting. Large weights are excluded from Git.

Alternatively, in a Python environment with GPU-enabled PyTorch and the dependencies in `requirements-transformer.txt`, run the following commands from the project root.

```sh
python finetune.py --model distilroberta --mode retail --batch-size 32
python finetune.py --model deberta --mode retail --batch-size 32
python compare_encoders.py
```

The runs live in `runs/retail/` and `runs/deberta-retail/`. Replay checks the saved settings and matrices before writing `runs/deberta-retail/paired.json`. GPU and library differences can change predictions. The recorded runs used [DistilRoBERTa weights](https://huggingface.co/distilbert/distilroberta-base/tree/fb53ab8802853c8e4fbdbcd0529f21fc6f459b2b) with [training code a991f66](https://github.com/nikhil550000/customer-feedback-intelligence-system/blob/a991f66/finetune.py) and [DeBERTa weights](https://huggingface.co/microsoft/deberta-v3-small/tree/a36c739020e01763fe789b4b85e2df55d6180012) with [training code 0741f5d](https://github.com/nikhil550000/customer-feedback-intelligence-system/blob/0741f5d/finetune.py).

The dashboard uses DistilRoBERTa when installed. It also supports DeBERTa and the bundled offline SVM. This comparison measures sentiment only. The Amazon evaluation, topic routing and review flags in the original report do not establish transformer performance on those tasks. Validate the review threshold on a fresh sample before operational use.
