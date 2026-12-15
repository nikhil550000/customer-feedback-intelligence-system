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
            r"(?:wrong|missing|lost|delayed) (?:item|order|package)|transit"
        ),
        r"packag(?:e|ing)|parcel|arriv(?:al|ed|es)|postage|dispatch(?:ed)?",
    ),
    "Customer service": (
        (
            r"customer (?:care|support|service)|help ?desk|(?:support|sales) (?:agent|team|rep)|"
            r"rude|staff|salesperson|representative|store associate|no (?:reply|response)"
        ),
        r"chat|agent|support|emails?|service|cashier|replied|helpline",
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
            r"shr[aiu]nk|faded|itchy|flimsy|stitching|see through|too (?:small|big|tight|large)"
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


def categorize(text):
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
        return "Other", []
    best = max(matches, key=lambda key: (matches[key][0], len(matches[key][1])))
    return best, matches[best][1][:3]
