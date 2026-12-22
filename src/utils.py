import numpy as np
import pandas as pd


def prepare_features(data, numeric_columns, categorical_columns):
    """Normalize training data and future input to the same feature schema."""
    if isinstance(data, dict):
        data = pd.DataFrame([data])
    if not isinstance(data, pd.DataFrame):
        raise TypeError("Input must be a pandas DataFrame or a dictionary")

    feature_columns = numeric_columns + categorical_columns
    data = data.reindex(columns=feature_columns).copy()

    for column in numeric_columns:
        values = data[column].replace(["?", ""], np.nan)
        data[column] = pd.to_numeric(values, errors="raise").astype("float64")

    for column in categorical_columns:
        values = data[column].astype("string").str.strip()
        values = values.replace(["?", ""], pd.NA)

        if column in ("admission_type_id", "discharge_disposition_id", "admission_source_id"):
            values = pd.to_numeric(values, errors="raise").astype("Int64").astype("string")

        data[column] = values.astype(object).where(values.notna(), np.nan)

    return data
