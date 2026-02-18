import logging
import pandas as pd
import sys
from yaml import safe_load

logger = logging.getLogger(__name__)


def load_config(path: str) -> dict:
    """Load and return configuration from a YAML file."""

    with open(path, "r") as f:
        config = safe_load(f)
    return config


def load_cleaned_data(config: dict) -> pd.DataFrame:
    """Load and return cleaned data from a Parquet file."""
    try:
        df_clean = pd.read_parquet(config["paths"]["processed_data"])
        logger.info(
            f"Using cached processed data: {df_clean.shape[0]} rows, {df_clean.shape[1]} columns."
        )
    except Exception as e:
        logger.error(f"Failed to load cached processed data: {e}")
        sys.exit(1)
    return df_clean
