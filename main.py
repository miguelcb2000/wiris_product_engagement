import logging
import sys
from src.ingestion import ingest_data
from src.utils import load_config, load_cleaned_data
from src.validation import run_validations
from src.cleaning import clean_data
from src.analytics import run_analytics_pipeline
from pathlib import Path

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
    handlers=[logging.StreamHandler(), logging.FileHandler("pipeline.log", mode="w")],
)

logger = logging.getLogger(__name__)

CONFIG_PATH = Path("./config/config.yaml")


def main(use_cached_df: bool = False) -> None:
    # Load configuration
    config = load_config(CONFIG_PATH)
    logger.info("Loaded configuration from YAML.")

    if use_cached_df:
        df_clean = load_cleaned_data(config)
    else:
        # Ingest data
        logger.info("Starting data ingestion...")
        df_raw = ingest_data(config)
        logger.info(
            f"Raw data loaded: {df_raw.shape[0]} rows, {df_raw.shape[1]} columns."
        )

        # Validate
        logger.info("Validating raw data...")
        _ = run_validations(df_raw, config)
        logger.info(f"Completed raw data validations.")

        # Clean data
        logger.info("Cleaning raw data...")
        df_clean = clean_data(df_raw)
        logger.info(f"Completed raw data cleaning.")

        # Save clean data
        logger.info("Saving clean data...")
        df_clean.to_parquet(
            config["paths"]["processed_data"] + "events_clean.parquet", index=False
        )
        logger.info(
            f"Clean data saved: {df_clean.shape[0]} rows, {df_clean.shape[1]} columns."
        )

    # Analytics pipeline
    logger.info("Building analytics outputs...")
    analytics_out = run_analytics_pipeline(df_clean)

    save_analytics_outputs = True
    if save_analytics_outputs:
        analytics_path = Path(config["paths"]["curated_data"])
        for key, value in analytics_out.items():
            value.to_parquet(analytics_path / f"{key}.parquet", index=False)
        logger.info("Analytics outputs saved successfully.")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else False)
