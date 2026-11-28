"""Stage 1 - preprocess: clean the raw listings."""

import pandas as pd
from .base import Stage

# Every spelling (after normalize_text) -> one official value
ROOM_MAP = {
    "entire home/apt": "Entire home/apt",
    "entire home": "Entire home/apt",
    "private room": "Private room",
    "shared room": "Shared room",
    "hotel room": "Hotel room",
}


def normalize_text(s: pd.Series) -> pd.Series:
    """'  ENTIRE   Home/apt ' -> 'entire home/apt'. Missing stays missing."""
    return (
        s.astype("string")
        .str.strip()
        .str.lower()
        .str.replace(r"\s+", " ", regex=True)
        .replace("", pd.NA)
    )
# (lowest valid value, highest valid value). Outside -> missing.
VALID_RANGES = {
    "guests": (1, 16),
    "bedrooms": (0, 50),
    "beds": (0, 50),
    "min_nights": (1, 1125),
    "rating": (0, 5),
}


def remove_impossible(df: pd.DataFrame) -> pd.DataFrame:
    """Impossible values -> missing (NaN). Never removes a row."""
    df = df.copy()
    for col, (low, high) in VALID_RANGES.items():
        values = pd.to_numeric(df[col], errors="coerce")
        bad = (values < low) | (values > high)
        df[col] = values.mask(bad)
    return df

BOOL_MAP = {"t": 1.0, "f": 0.0, "1.0": 1.0, "0.0": 0.0}
BOOL_COLS = ["host_superhost", "instant_book"]


def encode_booleans(df: pd.DataFrame) -> pd.DataFrame:
    """'t' -> 1.0, 'f' -> 0.0, missing stays missing."""
    df = df.copy()
    for col in BOOL_COLS:
        df[col] = normalize_text(df[col]).map(BOOL_MAP).astype(float)
    return df

DATE_COLS = ["host_start", "first_review", "last_review"]
DATE_FORMAT = "%d/%m/%Y"


def parse_dates(df: pd.DataFrame) -> pd.DataFrame:
    """'16/11/2013' (text) -> a real date. Bad or missing -> NaT."""
    df = df.copy()
    for col in DATE_COLS:
        df[col] = pd.to_datetime(df[col], format=DATE_FORMAT, errors="coerce")
    return df

TEXT_COLS = ["property", "host_response", "bath_desc", "area_code"]


def clean_rows(df: pd.DataFrame) -> pd.DataFrame:
    """All value fixes. Keeps every row: used for training AND scoring."""
    df = df.copy()
    df["room"] = normalize_text(df["room"]).replace(ROOM_MAP)
    for col in TEXT_COLS:
        df[col] = normalize_text(df[col])
    df = remove_impossible(df)
    df = encode_booleans(df)
    df = parse_dates(df)
    return df

class PreprocessStage(Stage):
    """Training only: clean a raw file, drop bad rows, write a clean CSV."""

    name = "preprocess"

    def __init__(self, input_path: str, output_path: str):
        self.input_path = input_path
        self.output_path = output_path

    def run(self) -> dict:
        raw = pd.read_csv(self.input_path)

        # A. duplicates: same row twice (row_id is always different, so ignore it)
        df = raw.drop_duplicates(subset=[c for c in raw.columns if c != "row_id"])
        # same listing twice in one file: keep the first one
        df = df.drop_duplicates(subset=["listing_key"])

        df = clean_rows(df)

        # the target must be a real price
        df["nightly_price"] = pd.to_numeric(df["nightly_price"], errors="coerce")
        df = df[df["nightly_price"] > 0]

        # write dates back as dd/mm/yyyy, so the file can be cleaned again
        out = df.copy()
        for col in DATE_COLS:
            out[col] = out[col].dt.strftime(DATE_FORMAT)
        out.to_csv(self.output_path, index=False)

        summary = {"rows_in": len(raw), "rows_out": len(df)}
        self.log(f"{summary} -> {self.output_path}")
        return summary