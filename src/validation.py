import logging
import pandas as pd
import pycountry
from uuid import UUID

logger = logging.getLogger(__name__)

def validate_dtype(series: pd.Series, expected_dtype: str) -> pd.Series:
    """
    Check whether the column has the expected dtype.
    """
    dtype_map = {
        "string": pd.api.types.is_string_dtype,
        "integer": pd.api.types.is_integer_dtype,
        "float": pd.api.types.is_float_dtype,
        "boolean": pd.api.types.is_bool_dtype,
        "date": pd.api.types.is_datetime64_any_dtype,
        "datetime": pd.api.types.is_datetime64_any_dtype,
    }

    if expected_dtype not in dtype_map:
        logging.warning(f"Unknown expected dtype: {expected_dtype} for {series.name}")
        return pd.Series([False] * len(series))  # Nothing flagged

    valid_func = dtype_map[expected_dtype]
    if not valid_func(series):
        logging.warning(
            f"Dtype mismatch for column {series.name}: expected {expected_dtype}, actual {series.dtype}"
        )
        return pd.Series([True] * len(series))
    else:
        return pd.Series([False] * len(series))


def validate_uuid(series: pd.Series) -> pd.Series:
    """Check whether all non-null values are valid UUIDs."""

    def is_uuid(val):
        try:
            UUID(str(val))
            return True
        except ValueError:
            return False

    mask = ~series.dropna().apply(is_uuid)
    if mask.sum() > 0:
        logging.warning(f"Invalid UUIDs in {series.name}: {mask.sum()}")
    return mask


def validate_allowed_values(
    series: pd.Series, allowed_values: list, case_insensitive=True
) -> pd.Series:
    """Return a boolean mask where values are not in the allowed set. Case-insensitive by default."""
    if case_insensitive:
        allowed_lower = [str(v).lower() for v in allowed_values]
        series_lower = series.astype(str).str.lower()
        mask = ~series_lower.isin(allowed_lower) & series.notna()
    else:
        mask = ~series.isin(allowed_values) & series.notna()
    if mask.sum() > 0:
        logging.warning(f"Values outside allowed set in {series.name}: {mask.sum()}")
    return mask


def validate_uniqueness(series: pd.Series) -> pd.Series:
    """Return a boolean mask where values are not unique."""
    mask = series.duplicated(keep=False)
    if mask.sum() > 0:
        logging.warning(f"Duplicated values in {series.name}: {mask.sum()}")
    return mask


def validate_non_negative(series: pd.Series) -> pd.Series:
    """Return a boolean mask where negative values exist."""
    mask = (series < 0) & series.notna()
    if mask.sum() > 0:
        logging.warning(f"Negative values in {series.name}: {mask.sum()}")
    return mask


def validate_not_empty_string(series: pd.Series) -> pd.Series:
    """Return a boolean mask where strings are empty."""
    mask = (series.astype(str).str.strip() == "") & series.notna()
    if mask.sum() > 0:
        logging.warning(f"Empty strings in {series.name}")
    return mask


def validate_country_codes(series: pd.Series) -> pd.Series:
    """Return a boolean mask of invalid ISO-2 country codes."""
    valid_countries = {c.alpha_2 for c in pycountry.countries}
    mask = ~series.isin(valid_countries) & series.notna()
    if mask.sum() > 0:
        logging.warning(f"Invalid country codes in {series.name}: {mask.sum()}")
    return mask


def validate_not_null(series: pd.Series) -> pd.Series:
    """Return a boolean mask where values are null."""
    mask = series.isnull()
    if mask.sum() > 0:
        logging.warning(f"Null values in {series.name}: {mask.sum()}")
    return mask


def run_validations(df: pd.DataFrame, config: dict) -> dict:
    """Run all validations defined in the config file."""
    validation_functions = {
        "uuid_format": validate_uuid,
        "allowed_values_check": validate_allowed_values,
        "uniqueness": validate_uniqueness,
        "non_negative": validate_non_negative,
        "not_empty_string": validate_not_empty_string,
        "country_code_format": validate_country_codes,
        "not_null": validate_not_null,
    }

    validation_results = {}
    for col, props in config["schema"]["columns"].items():
        if col not in df.columns:
            logger.warning(f"Missing column: {col}")
            continue
        if "dtype" in props:
            validation_results[f"{col}_dtype_check"] = validate_dtype(df[col], props["dtype"])
        if "tests" in props:
            for test in props["tests"]:
                if test in validation_functions:
                    if test == "allowed_values_check":
                        if "allowed_values" in props:
                            allowed = props["allowed_values"]
                        else:
                            logger.warning(f"Missing allowed values for column: {col}")
                            continue
                        validation_results[f"{col}_{test}"] = validation_functions[
                            test
                        ](df[col], allowed_values=allowed)
                    else:
                        validation_results[f"{col}_{test}"] = validation_functions[
                            test
                        ](df[col])
                else:
                    logger.warning(f"Unknown validation test: {test}")

    return validation_results
