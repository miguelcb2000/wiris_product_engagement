import logging
import pandas as pd

logger = logging.getLogger(__name__)


def deduplicate_rows(df: pd.DataFrame) -> pd.DataFrame:
    """Remove fully duplicated rows."""
    n_dupes = df.duplicated().sum()
    if n_dupes > 0:
        df = df.drop_duplicates()
        logger.info(f"Removed {n_dupes} fully duplicated rows")
    return df


def resolve_duplicate_ids(df: pd.DataFrame, id_col="id") -> pd.DataFrame:
    """For duplicate IDs, keep the latest non-null date_purchased row, or trial_start_date in case of ties."""
    sort_cols = ["date_purchased", "trial_start_date"]
    sort_cols = [c for c in sort_cols if c in df.columns]

    if id_col in df.columns:
        df_sorted = df.sort_values(
            by=[id_col] + sort_cols, ascending=[True] + [False] * len(sort_cols)
        )
        n_dupes = df_sorted.duplicated(subset=[id_col], keep="first").sum()
        df_dedup = df_sorted.drop_duplicates(subset=[id_col], keep="first")
        logger.info(f"Resolved {n_dupes} duplicate IDs using latest lifecycle dates")
        return df_dedup
    else:
        logger.warning(f"{id_col} not found in dataframe. No deduplication applied.")
        return df


def standardize_dates(df: pd.DataFrame, date_columns: list) -> pd.DataFrame:
    """Remove timezone from date columns."""
    for col in date_columns:
        if col in df.columns:
            try:
                df[col] = df[col].dt.tz_localize(None)
                logger.info(f"Removed timezone from {col}")
            except Exception as e:
                logger.warning(f"Failed to remove timezone from {col}: {e}")
    return df


def normalize_categorical(df: pd.DataFrame, columns: list) -> pd.DataFrame:
    """Uppercase all categorical columns for consistency and strip whitespace."""
    for col in columns:
        if col in df.columns:
            df[col] = df[col].astype(str).str.strip().str.upper()
            logger.info(f"Uppercased categorical column '{col}'")
    return df


def harmonize_business_area_with_country(df: pd.DataFrame) -> pd.DataFrame:
    """Map country codes to business areas where applicable."""
    mapping = {
        "US": "NAM",
    }

    mask = df["country"].isin(mapping.keys())
    n_updates = mask.sum()

    df.loc[mask, "business_area"] = df.loc[mask, "country"].map(mapping)

    if n_updates > 0:
        logger.info(f"Mapped {n_updates} countries to business areas")

    return df


def fill_missing_categorical(
    df: pd.DataFrame, columns: list, fill_value="UNKNOWN"
) -> pd.DataFrame:
    """Fill missing values in categorical columns."""
    for col in columns:
        if col in df.columns:
            n_missing = df[col].isna().sum()
            if n_missing > 0:
                df[col] = df[col].fillna(fill_value)
                logger.info(
                    f"Filled {n_missing} missing values in {col} with '{fill_value}'"
                )
    return df


def fill_missing_booleans(
    df: pd.DataFrame, columns: list, fill_value=False
) -> pd.DataFrame:
    """Fill missing boolean values."""
    for col in columns:
        if col in df.columns:
            n_missing = df[col].isna().sum()
            if n_missing > 0:
                df[col] = df[col].fillna(fill_value)
                logger.info(
                    f"Filled {n_missing} missing boolean values in {col} with {fill_value}"
                )
    return df


def fill_missing_numeric(df: pd.DataFrame, columns: list, fill_value=0) -> pd.DataFrame:
    """Fill missing numeric values."""
    for col in columns:
        if col in df.columns:
            n_missing = df[col].isna().sum()
            if n_missing > 0:
                df[col] = df[col].fillna(fill_value)
                logger.info(
                    f"Filled {n_missing} missing numeric values in {col} with {fill_value}"
                )
    return df


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """Cleaning pipeline.  Applies deduplication, standardization, and missing value handling."""
    # Remove fully duplicated rows
    df = deduplicate_rows(df)

    # Resolve duplicate event IDs
    df = resolve_duplicate_ids(df, id_col="id")

    # Standardize date columns
    date_cols = [
        "creation_date",
        "trial_start_date",
        "activation_date",
        "date_purchased",
    ]
    df = standardize_dates(df, date_cols)

    # Normalize categorical columns
    categorical_cols = [
        "country",
        "type",
        "license_status",
        "os",
        "business_area",
        "industry_group",
        "industry",
        "title",
    ]
    df = normalize_categorical(df, categorical_cols)

    # Harmonize business area with country
    df = harmonize_business_area_with_country(df)

    # Fill missing categorical values
    df = fill_missing_categorical(df, categorical_cols)

    # Fill missing boolean values
    boolean_cols = ["email_optout", "favorite", "academic"]
    df = fill_missing_booleans(df, boolean_cols)

    # Fill missing numeric values
    numeric_cols = ["contact_community_opps"]
    df = fill_missing_numeric(df, numeric_cols)

    return df
