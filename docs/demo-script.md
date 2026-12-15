# Speaking guide for the silent demo

[Open the screen recording](https://github.com/nikhil550000/customer-feedback-intelligence-system/raw/refs/heads/main/docs/demo.mp4). The recording lasts about 3 minutes 41 seconds. Use these prompts to practice, then explain the work in your own words. The timing leaves room for pauses. Explain your actual contribution and the assistance you used.

| Time | What appears | Points to cover |
| --- | --- | --- |
| 0:00–0:16 | Dashboard | Review desk uses DistilRoBERTa here. The sample has 30 reviews. The ring shows sentiment and each bar counts one primary issue per negative review. |
| 0:16–0:43 | Analyze review | Read the example aloud. The customer likes the product, but delivery took too long. The model predicts neutral because it sees mixed language. The topic rule finds delivery. The phrase “longer than expected” triggers a warning even with a score above 70%. This is a useful example of a missed complaint. |
| 0:43–1:00 | Needs review | Show the five flagged comments. The queue collects low scores, unscored text and possible complaints inside neutral or positive reviews. A reviewer can check the actual text. The flag never rewrites the model's verdict. |
| 1:00–1:22 | Import CSV | Point out the downloadable sample and the review column. The app ignores extra columns and skips blanks. Processing is local. Import replaces the batch, so export the current results first if you want to keep them. |
| 1:22–1:50 | Filter and export | Five of eleven negative reviews concern delivery. Select that group, search for “package” and export the matches. The export includes the model name. A retailer can compare these complaints against promised delivery dates. |
| 1:50–2:10 | Training analysis | The first model was trained only on clothing. The replacement uses a UK Trustpilot collection. The charts show the retail training subset. The numbers one and two mean negative, three means neutral, and four and five mean positive. Only the review body enters the model. |
| 2:10–2:31 | Change the model | I compared two transformers and a simpler SVM. Switching to DeBERTa recalculates the same batch. It finds twelve negative reviews. Switching back to DistilRoBERTa gives eleven. These counts illustrate disagreement. They do not measure accuracy. |
| 2:31–2:58 | Held-out performance | Companies are separated across training, validation and testing. We tested on 8,764 reviews from 127 unseen companies. Accuracy rose from 73.94% for the SVM to 79.88% for DistilRoBERTa. DeBERTa had the best macro F1, which weights all three classes equally. DistilRoBERTa caught 118 more complaints, so it is the preferred default. |
| 2:58–3:18 | Earlier baselines | The separate Amazon test compared only the original apparel model and the multi-sector SVM. The SVM reached 86.82% accuracy on a different class mix. Both collections came from Trustpilot. We cannot infer transformer accuracy here. |
| 3:18–3:41 | Return to dashboard | The system helps prioritize reviews. A star rating can conflict with the text. Next steps include independent human labels for mixed complaints and testing on a store's own feedback. Briefly explain which project choices you directed and where AI assisted. |

## Recording your own explanation

1. Play the MP4 through once. Practice explaining the figures without reading the table verbatim.
2. Record your microphone while playing the silent video full-screen, or add a voiceover track in a local video editor. Start speaking when the dashboard appears.
3. If you add narration, export an MP4 and check the beginning, ending and sound. The included demo has explanatory captions and no audio track.

## Likely interview follow-ups

- **Why separate companies?** A random review split can put the same retailer's phrases in training and testing. Grouping asks a harder question about unseen companies.
- **Why does a 71.1% score still need review?** The phrase check detects a possible complaint even when the classifier prefers neutral.
- **Why no model API?** The assignment asks for a reproducible comparison of classifiers. Local inference runs without keys or recurring fees. An API could be compared later on a separate labeled sample with permission to send the reviews.
- **Why is neutral F1 lower?** Three stars can express indifference, mixed feedback or a serious problem that was resolved. DistilRoBERTa scored 0.5035 and DeBERTa scored 0.5340 for neutral reviews.
