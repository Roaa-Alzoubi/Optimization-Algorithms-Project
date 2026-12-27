import numpy as np
import pandas as pd
import pytest

from src.data.preprocessing import (
    FEATURE_COLUMNS,
    validate_data,
    fit_transform_features,
    create_scaler,
)


def make_dataset(values):
    data = pd.DataFrame(
        values,
        columns=FEATURE_COLUMNS,
    )
    data.insert(0, "label", [1] * len(data))
    data.insert(0, "batch", [1] * len(data))
    return data


def test_validate_data_accepts_valid_dataset():
    data = make_dataset([
        [float(i) for i in range(128)],
        [float(i + 1) for i in range(128)],
    ])

    validate_data(data)


def test_validate_data_rejects_missing_values():
    data = make_dataset([
        [float(i) for i in range(128)],
        [float(i + 1) for i in range(128)],
    ])

    data.loc[0, "feature_1"] = np.nan

    with pytest.raises(ValueError, match="Missing values"):
        validate_data(data)


def test_validate_data_rejects_invalid_labels():
    data = make_dataset([
        [float(i) for i in range(128)],
        [float(i + 1) for i in range(128)],
    ])

    data.loc[0, "label"] = 9

    with pytest.raises(ValueError, match="class labels"):
        validate_data(data)


def test_standard_scaler_fits_training_data_only():
    train = make_dataset([
        [0.0] * 128,
        [2.0] * 128,
    ])

    other = make_dataset([
        [100.0] * 128,
    ])

    train_scaled, other_scaled, scaler = fit_transform_features(
        train, other, method="standard"
    )

    assert np.allclose(scaler.mean_, 1.0)
    assert np.allclose(train_scaled.mean(), 0.0)
    assert np.allclose(other_scaled.iloc[0].values, 99.0)


def test_robust_scaler_fits_training_data_only():
    train = make_dataset([
        [0.0] * 128,
        [2.0] * 128,
        [4.0] * 128,
    ])

    other = make_dataset([
        [100.0] * 128,
    ])

    train_scaled, other_scaled, scaler = fit_transform_features(
        train, other, method="robust"
    )

    assert np.allclose(scaler.center_, 2.0)
    assert np.allclose(train_scaled.median(), 0.0)
    assert np.allclose(other_scaled.iloc[0].values, 49.0)


def test_invalid_scaler_method_is_rejected():
    with pytest.raises(ValueError, match="method must be"):
        create_scaler("invalid")
