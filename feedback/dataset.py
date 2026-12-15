"""Verified UK feedback and company-disjoint partitions."""

import hashlib
import io
import re
from urllib.request import urlretrieve
from zipfile import ZipFile

import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

from .sentiment import ROOT, clean, mask

URL = "https://www.kaggle.com/api/v1/datasets/download/jerassy/trustpilot-reviews-123k"
SHA256 = "3348b1e12b3a9cdeadcd35515e92a7493ee01b33f27daff061609149bbb50119"
SECTORS = (
    "Shopping & Fashion",
    "Beauty & Well-being",
    "Home & Garden",
    "Electronics & Technology",
    "Animals & Pets",
    "Food, Beverages & Tobacco",
    "Sports",
    "Hobbies & Crafts",
)
SEED = 42


def source():
    path = ROOT / "data" / "market.zip"
    path.parent.mkdir(exist_ok=True)
    if not path.exists():
        urlretrieve(URL, path)
    with ZipFile(path) as z:
        raw = z.read("trustpilot_reviews_2005.csv")
    if hashlib.sha256(raw).hexdigest() != SHA256:
        raise ValueError("Unexpected source CSV. See README for the verified version.")
    return pd.read_csv(
        io.BytesIO(raw), usecols=["review", "stars", "company", "category"]
    )


def company_id(name):
    return re.sub(r"^(?:https?://)?(?:www\.)?", "", clean(name)).rstrip("/")


def prepare(frame, sectors=SECTORS):
    subset = frame[frame.category.isin(sectors)].copy()
    text = subset.review.fillna("").map(clean)
    body = text.map(mask)
    # Key is the same sequence of tokens the classifier can actually see.
    key = body.str.findall(r"\b[a-z]+(?:'[a-z]+)?\b").str.join(" ")
    rating = pd.to_numeric(subset.stars, errors="coerce")
    valid = rating.isin([1, 2, 3, 4, 5])
    company = subset.company.fillna("").map(company_id)
    df = pd.DataFrame(
        {
            "text": text,
            "key": key,
            "company": company,
            "sector": subset.category,
            "rating": rating,
        }
    )
    df = df[valid & company.ne("") & key.ne("")].copy()
    conflicts = df.groupby("key").rating.transform("nunique") > 1
    kept = df[~conflicts].drop_duplicates("key").copy()
    kept["label"] = kept.rating.map(
        {1: "Negative", 2: "Negative", 3: "Neutral", 4: "Positive", 5: "Positive"}
    )
    audit = {
        "raw": len(frame),
        "sectors": subset.category.value_counts().to_dict(),
        "in_scope": len(subset),
        "missing": subset.isna().sum().to_dict(),
        "blank": int(text.eq("").sum()),
        "invalid_rating": int((~valid).sum()),
        "missing_company": int(company.eq("").sum()),
        "empty_key": int(key.eq("").sum()),
        "masked_texts": int(body.ne(text).sum()),
        "duplicates_before_mask": int(text.duplicated().sum()),
        "conflicting_rows_removed": int(conflicts.sum()),
        "same_rating_copies_removed": int((~conflicts).sum()) - len(kept),
        "retained": len(kept),
        "ratings": kept.rating.value_counts().to_dict(),
        "companies": int(kept.company.nunique()),
    }
    return kept, audit


def training_pool(frame, retail, train):
    """Add out-of-sector examples only to training, without any retail overlap."""
    extra, _ = prepare(frame, set(frame.category) - set(SECTORS))
    extra = extra[~extra.company.isin(retail.company) & ~extra.key.isin(retail.key)]
    return pd.concat([train, extra])


def split(df):
    def holdout(rows, fraction):
        splitter = GroupShuffleSplit(n_splits=1, test_size=fraction, random_state=SEED)
        left, right = next(splitter.split(rows, groups=rows.company))
        return rows.iloc[left], rows.iloc[right]

    dev, test = holdout(df, 0.2)
    train, val = holdout(dev, 0.2)
    assert sum(p.company.nunique() for p in (train, val, test)) == df.company.nunique()
    assert pd.concat([train, val, test]).key.is_unique
    return train, val, test
