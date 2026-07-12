import pandas as pd

from src.config import FEATURE_COLUMNS, TARGET_COLUMN
from src.data import build_preprocessor, clean_data, split_features_target


def test_clean_data_converts_target_to_binary():
    raw = pd.DataFrame(
        [
            [63, 1, 3, 145, 233, 1, 0, 150, 0, 2.3, 0, 0, 1, 0],
            [67, 1, 0, 160, 286, 0, 0, 108, 1, 1.5, 1, "?", 2, 2],
        ],
        columns=FEATURE_COLUMNS + [TARGET_COLUMN],
    )

    cleaned = clean_data(raw)

    assert cleaned[TARGET_COLUMN].tolist() == [0, 1]
    assert cleaned[TARGET_COLUMN].isin([0, 1]).all()


def test_preprocessor_transforms_expected_rows():
    df = pd.DataFrame(
        [
            [63, 1, 3, 145, 233, 1, 0, 150, 0, 2.3, 0, 0, 1, 0],
            [37, 1, 2, 130, 250, 0, 1, 187, 0, 3.5, 0, 0, 2, 1],
        ],
        columns=FEATURE_COLUMNS + [TARGET_COLUMN],
    )
    x, _ = split_features_target(clean_data(df))
    transformed = build_preprocessor().fit_transform(x)

    assert transformed.shape[0] == 2
    assert transformed.shape[1] >= len(FEATURE_COLUMNS)
