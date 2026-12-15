# Speaking guide for the silent demo

[Open the screen recording](https://github.com/nikhil550000/customer-feedback-intelligence-system/raw/refs/heads/main/docs/demo.mp4). The recording lasts about 3 minutes 35 seconds. Use these prompts to practice, then explain the work in your own words. The timing leaves room for pauses. Explain your actual contribution and the assistance you used.

| Time | What appears | Points to cover |
| --- | --- | --- |
| 0:00–0:16 | Dashboard | A retailer needs to decide which customer problems to investigate first. These 30 illustrative reviews go through the same pipeline as uploaded data. The ring shows sentiment. The bars count the main topic of each negative review once. |
| 0:16–0:43 | Analyze review | Read the example aloud. The customer likes the product, but delivery took too long. The model predicts neutral because it sees mixed language. The topic rule finds delivery. The phrase “longer than expected” triggers a warning even with a score above 70%. This is a useful example of a missed complaint. |
| 0:43–1:00 | Needs review | Show the five flagged comments. The queue collects low scores, unknown words and possible complaints inside neutral or positive reviews. A reviewer can check the actual text. The flag never rewrites the model's verdict. |
| 1:00–1:22 | Import CSV | Point out the downloadable sample and the review column. The app ignores extra columns and skips blanks. Processing is local. Import replaces the batch, so export the current results first if you want to keep them. |
| 1:22–1:50 | Filter and export | Four of the ten negative predictions are delivery complaints. The denominator is ten, not thirty. Clicking the insight shows those rows. Searching for “package” narrows the list. Export saves the matching comments and review reasons. A retailer could compare these cases with promised arrival dates. |
| 1:50–2:10 | Training analysis | The first model was trained only on clothing. The replacement uses a UK Trustpilot collection. The charts show the retail training subset. The numbers one and two mean negative, three means neutral, and four and five mean positive. Only the review body enters the model. |
| 2:10–2:31 | Confusion matrices | TF-IDF represents individual words and pairs such as “never arrived”. Training, validation and testing use different companies. Rows show actual ratings grouped into sentiment and columns show predictions. A strong diagonal means more correct predictions. |
| 2:31–2:58 | Model performance | The selection metric is macro F1, which weights all three classes equally. The multi-sector support vector machine won on validation. On 127 unseen companies it reached 73.94% accuracy versus 56.95% for the old model. Logistic regression was more accurate overall, but the selected model recognized more three-star reviews. |
| 2:58–3:18 | Second evaluation | A separately collected file about Amazon gave 86.82% accuracy against 70.01% for the original. Both files come from Trustpilot. This sample contains proportionally fewer neutral reviews. Present this result separately from the main test. |
| 3:18–3:35 | Return to dashboard | The system helps prioritize reviews. A star rating can conflict with the text. Next steps include independent human labels for mixed complaints and testing on a store's own feedback. Briefly explain which project choices you directed and where AI assisted. |

## Recording your own explanation

1. Play the MP4 through once. Practice explaining the figures without reading the table verbatim.
2. Record your microphone while playing the silent video full-screen, or add a voiceover track in a local video editor. Start speaking when the dashboard appears.
3. Export an MP4, replay the opening and ending, and confirm the sound is clear and the duration stays within three to five minutes. The repository's silent copy is a recording aid until your narration is added.

## Likely interview follow-ups

- **Why separate companies?** A random review split can put the same retailer's phrases in training and testing. Grouping asks a harder question about unseen companies.
- **Why would a 78% score still need review?** A model can strongly prefer a class and still be wrong. The phrase check looks for a possible operational problem separately.
- **Why no model API?** The assignment asks for a reproducible comparison of classifiers. Local inference runs without keys or recurring fees. An API could be compared later on a separate labeled sample with permission to send the reviews.
- **Why is the neutral F1 only 0.439?** Three stars can express indifference, mixed praise and criticism, or a serious problem that was later resolved. A single score cannot disambiguate all of those cases.
