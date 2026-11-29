import pandas as pd

from rental_pricing.preprocess import PreprocessStage, clean_rows

SAMPLE = "tests/data/sample.csv"


def test_clean_rows_keeps_every_row():
    raw = pd.read_csv(SAMPLE)
    assert len(clean_rows(raw)) == len(raw)


def test_clean_rows_is_idempotent():
    once = clean_rows(pd.read_csv(SAMPLE))
    assert once.equals(clean_rows(once))


def test_room_spellings_are_unified():
    rooms = set(clean_rows(pd.read_csv(SAMPLE))["room"].dropna())
    assert rooms <= {"Entire home/apt", "Private room", "Shared room", "Hotel room"}


def test_preprocess_stage_drops_duplicates(tmp_path):
    out = tmp_path / "clean.csv"
    PreprocessStage(SAMPLE, str(out)).run()
    clean = pd.read_csv(out)
    assert clean["listing_key"].is_unique