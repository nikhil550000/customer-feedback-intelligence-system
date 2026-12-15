"""Bounded CSV parsing. Keep only the review column."""

import csv
import io
import re

MAX_ROWS = 5000
MAX_CHARS = 4000
HEADERS = {"review", "review text", "text", "feedback", "comment", "reviews"}


def parse_csv(stream):
    records = []
    skipped = 0
    try:
        reader = csv.reader(
            io.TextIOWrapper(stream, encoding="utf-8-sig", newline=""), strict=True
        )
        header = next(reader, [])
        fields = [
            i
            for i, h in enumerate(header)
            if re.sub(r"[\s_-]+", " ", h.strip().lower()) in HEADERS
        ]
        if len(fields) != 1:
            raise ValueError("Provide exactly one review column. Try the sample CSV.")
        for number, row in enumerate(reader, 1):
            if number > MAX_ROWS:
                raise ValueError(
                    f"Split your CSV into files of at most {MAX_ROWS} rows."
                )
            if row and len(row) != len(header):
                raise ValueError(
                    f"Check column count in record {number}. Quote text containing commas."
                )
            text = row[fields[0]].strip() if row else ""
            if not text:
                skipped += 1
            elif len(text) > MAX_CHARS or "\x00" in text:
                raise ValueError(
                    f"Check record {number} for invalid text or over {MAX_CHARS} characters."
                )
            else:
                records.append(text)
    except (csv.Error, UnicodeDecodeError) as exc:
        raise ValueError("Use a valid comma-separated CSV saved as UTF-8.") from exc
    if not records:
        raise ValueError("No non-empty reviews found.")
    return records, skipped
