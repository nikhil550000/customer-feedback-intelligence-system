# Review desk · Demo transcript

This recording uses synthetic narration and illustrative input. The performance figures come from the held-out test split.

## Overview

Review desk turns customer feedback into a list of issues that a retail team can investigate. The dashboard opens with twenty four example reviews, analyzed by the same local model that handles uploads. The ring shows the sentiment mix. On the right, the bars count only negative reviews, grouped by their main topic.

## Individual prediction

Let's start with a single review. The product is good, but delivery took two weeks longer than expected. This is a useful test because it mixes praise with a complaint. The application sends just the review text to a local Python service. It doesn't need a star rating or an external API.

## Score and category

The predicted sentiment is negative. A separate rule picks delivery and logistics, and shows the word that triggered the match. The winning model score is only about forty three percent. That flag is a reason to check the review manually. The score is a relative preference across three classes, not a guarantee of correctness.

## Bulk import

For a larger batch, choose Import CSV. A downloadable example shows the expected format. Only one review column is needed. Other fields are ignored. Empty reviews are counted and skipped, and malformed files get an error. Here, importing the sample replaces the current batch and recomputes the charts.

## Investigating complaints

Ten reviews are predicted negative. Four of those concern delivery and logistics. Clicking the leading issue filters the table to those four examples. The records mention delays, a lost order and a damaged box. A useful next step would be to compare the shipping dates with the promised arrival dates before changing operations.

## Search and export

Search narrows this list further. Let's look for package. Export saves just the matching rows, with the predicted sentiment, category, score and matching phrases. Clearing filters brings the whole batch back. These examples demonstrate the workflow. They are separate from the data used to measure accuracy.

## Training data

The training source is a public clothing review dataset. After dropping missing text and repeated reviews, twenty two thousand six hundred and thirty three records remain. One and two stars are negative, three is neutral, and four or five are positive. Positive reviews dominate. Fabric and fit are frequent topics in negative reviews.

## Model comparison

The classifier uses individual words and pairs of adjacent words. The vocabulary and term weights are learned only from training data. Complement Naive Bayes beat both versions of logistic regression on validation macro F one. That metric gives each class equal weight. Here, rows are actual labels, and columns are predictions.

## Limitations

The selected model reached about eighty one percent test accuracy. Look at the middle row. Only two hundred and fifty one of five hundred and sixty five three star reviews were classified as neutral. Three stars can combine praise and frustration, which makes a single label imperfect.

## Practical use

The best use is to prioritize reviews for a person to inspect. The rules choose one category, so a second issue can be missed. Short texts and unfamiliar products also need caution. Before deploying this in another store, measure both sentiment and category quality on examples from that store.
