"""Explainable topic routing for English retail feedback."""

import re

from .sentiment import clean

# Order breaks ties when two equally specific phrases match.
RULES = {
    "Returns and refunds": (
        r"refund(?:s|ed|ing)?|exchange(?:s|d)?|return (?:policy|window|label|process|fee)|money back",
        r"return(?:ed|ing|s)?|(?:send|sent|sending|take|took) (?:\w+ ){0,3}back",
    ),
    "Delivery and logistics": (
        (
            r"deliv(?:ery|eries|ered|er|ering)|ship(?:ping|ped|ment|s)?|courier|tracking|"
            r"never (?:arrived|received|came)|(?:arrived?|came) (?:\w+ ){0,3}(?:early|late)|"
            r"(?:wrong|missing|lost|delayed|incomplete) (?:item|order|package|parcel)|transit|"
            r"royal mail|dpd|dhl|fedex|evri|delays?|late arrival|still waiting for my order"
        ),
        r"packag(?:e|ing|ed)|parcel|arriv(?:al|ed|es|e)|postage|dispatch(?:ed)?",
    ),
    "Customer service": (
        (
            r"customer (?:care|support|service)|help ?desk|(?:support|sales) (?:agent|team|rep)|"
            r"rude|staff|salesperson|representative|store associate|no (?:reply|response)"
        ),
        r"chat|agent|support|emails?|service|cashier|replied|helpline|communication|helpful|polite|friendly",
    ),
    "Pricing": (
        (
            r"overpriced|expensive|pricey|too much money|(?:not )?worth (?:it|the \w+)|"
            r"overcharged|discount|coupon|affordable|costly|bargain|value for money"
        ),
        r"price(?:s|d)?|pricing|sale|cost|value|deals?|money|dollars?",
    ),
    "Product quality": (
        (
            r"broke|broken|defect(?:ive)?|damaged|ripp?ed|torn|fell apart|poor quality|"
            r"shr[aiu]nk|faded|itchy|flimsy|stitching|see through|too (?:small|big|tight|large)|"
            r"faulty|stopped working|doesn't work|does not work|leaking|expired|cracked|malfunction"
        ),
        (
            r"quality|fit(?:s|ting)?|siz(?:e|ing|es)|material|fabric|soft|comfortable|"
            r"thin|thick|durable|color|colour|design|zipper|seams?|sleeves?|wash(?:ed)?|"
            r"tight|loose|short|long|length|scratchy|well made|cheap|battery|screen"
        ),
    ),
}
PATTERNS = [
    (topic, re.compile(r"\b(?:" + rule + r")\b"), weight)
    for weight, index in [(2, 0), (1, 1)]
    for topic, pair in RULES.items()
    for rule in [pair[index]]
]
CATEGORIES = [*RULES, "Other"]


def topics(text):
    text = clean(text).replace("-", " ")
    # Prefer the more specific cue. Use the number of different cues to break
    # ties before falling back to the business routing order.
    matches = {}
    for topic, pattern, weight in PATTERNS:
        hits = list(dict.fromkeys(pattern.findall(text)))
        if hits:
            _, cues = matches.setdefault(topic, (weight, []))
            cues.extend(hits)
    if not matches:
        return {"Other": []}
    ranked = sorted(
        matches, key=lambda k: (matches[k][0], len(matches[k][1])), reverse=True
    )
    return {k: matches[k][1][:3] for k in ranked}


def categorize(text):
    return next(iter(topics(text).items()))


COMPLAINT = re.compile(
    r"\b(?:late|longer than expected|still waiting|never arrived|missing|"
    r"damaged|broken|refund overdue|faulty|stopped working|no response|"
    r"overcharged|wrong item|not received|lost my (?:order|parcel))\b"
)


def review_reason(text, sentiment, score):
    """Surface risks without replacing the classifier's decision."""
    if score is None:
        return "No known words. Try a longer English review."
    cue = COMPLAINT.search(clean(text))
    if sentiment != "Negative" and cue:
        return f"Check the phrase “{cue[0]}”. The review may contain a complaint."
    if score < 0.70:
        return "The score is below 70%. Check the wording manually."
    return ""
