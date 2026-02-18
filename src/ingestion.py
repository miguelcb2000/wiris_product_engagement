import pandas as pd
import logging

logger = logging.getLogger(__name__)


def ingest_data(config: dict) -> pd.DataFrame:
    """
    Load raw CSV and enforce basic dtypes based on YAML schema.
    """
    df = pd.read_csv(config["paths"]["raw_data"])

    schema = config["schema"]["columns"]

    for col, props in schema.items():
        dtype = props.get("dtype", None)
        if dtype is None or col not in df.columns:
            logger.warning(f"Missing column: {col} or dtype not specified in schema.")
            continue

        # Handle date columns
        if dtype == "date" or dtype == "datetime":
            try:
                df[col] = pd.to_datetime(
                    df[col], errors="coerce", format="mixed", utc=True
                )
            except Exception as e:
                logger.warning(f"Failed to parse date column {col}: {e}")
        # Handle boolean
        elif dtype == "boolean":
            df[col] = df[col].astype("boolean")
        # Handle category
        elif dtype == "category":
            df[col] = df[col].astype("category")
        # Handle numeric
        elif "int" in dtype or "float" in dtype:
            df[col] = pd.to_numeric(df[col], errors="coerce")
        # Keep string as object
        elif dtype == "string":
            df[col] = df[col].astype("string")

    return df
