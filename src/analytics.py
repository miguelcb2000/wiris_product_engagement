import logging
import pandas as pd

logger = logging.getLogger(__name__)


def consolidate_low_frequency_categories(
    df: pd.DataFrame, columns: list, threshold: int = 0.01
) -> pd.DataFrame:
    """
    Consolidate low-frequency values in specified categorical columns into 'Other'.
    """
    df = df.copy()

    for col in columns:
        if col not in df.columns:
            continue

        value_counts = df[col].value_counts(dropna=False, normalize=True)
        low_freq = value_counts[value_counts < threshold].index
        df[col] = df[col].replace(low_freq, "Other")

        logger.info(
            f"Consolidated {len(low_freq)} low-frequency values in '{col}' into 'Other'"
        )

    return df


# Objective 1: Product growth trend
def compute_active_users(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Compute Monthly Active Users (MAU) and Yearly Average MAU.
    A user is considered active if they generate >= 1 event in the period.
    """
    df = df.copy()

    # MAU
    df["year_month"] = df["creation_datetime"].dt.tz_localize(None).dt.to_period("M")
    mau = (
        df.groupby("year_month")["sender_id"].nunique().reset_index(name="active_users")
    )
    mau["year_month"] = mau["year_month"].astype(str)

    # Yearly Average MAU
    mau["year"] = pd.to_datetime(mau["year_month"]).dt.year

    yearly_avg_mau = (
        mau.groupby("year")["active_users"]
        .mean()
        .reset_index(name="avg_monthly_active_users")
    )

    return mau.drop(columns="year"), yearly_avg_mau


# Objective 2: Engagement intensity over time
def compute_monthly_user_events(df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute monthly engagement per active user.
    Returns avg events per active user per month.
    """
    df = df.copy()
    df["year_month"] = df["creation_datetime"].dt.tz_localize(None).dt.to_period("M")
    monthly_user_events = (
        df.groupby(["year_month", "sender_id"])["id"].count().reset_index(name="events")
    )

    avg_events_per_user = (
        monthly_user_events.groupby("year_month")["events"]
        .mean()
        .reset_index(name="avg_events_per_active_user")
    )
    avg_events_per_user["year_month"] = avg_events_per_user["year_month"].astype(str)

    return avg_events_per_user


# Objective 3: Engagement concentration risk
def compute_engagement_concentration(df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute cumulative distribution of events per user.
    Returns dataframe with cumulative % of users vs cumulative % of events.
    """
    user_events = (
        df.groupby("sender_id")["id"]
        .count()
        .sort_values(ascending=False)
        .reset_index(drop=True)
    )

    cum_events = user_events.cumsum()
    total_events = user_events.sum()

    cum_pct_events = cum_events / total_events
    cum_pct_users = pd.Series(range(1, len(user_events) + 1)) / len(user_events)

    concentration_df = pd.DataFrame(
        {"cum_pct_users": cum_pct_users, "cum_pct_events": cum_pct_events}
    )

    return concentration_df


# Objective 4: Activation impact
def compute_license_engagement(df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute events per active user by license_status.
    Accounts for per-event license status, not just last status.
    """
    df = df.copy()
    # Events per license status per user
    license_user_counts = (
        df.groupby(["license_status", "sender_id"])["id"]
        .count()
        .reset_index(name="events")
    )
    # Average events per user by license status
    license_avg_events = (
        license_user_counts.groupby("license_status")["events"]
        .mean()
        .reset_index(name="avg_events_per_user")
    )
    # Share of total events by license status
    total_events = df.shape[0]
    license_event_share = (
        df.groupby("license_status")["id"]
        .count()
        .reset_index(name="share_total_events")
    )
    license_event_share["share_total_events"] /= total_events

    # Total number of users per license status
    share_total_users = (
        license_user_counts.groupby("license_status")["sender_id"]
        .nunique()
        .reset_index(name="share_total_users")
    )
    total_users = share_total_users["share_total_users"].sum()
    share_total_users["share_total_users"] /= total_users

    license_metrics = license_avg_events.merge(
        license_event_share, on="license_status"
    ).merge(share_total_users, on="license_status")

    return license_metrics


# Objective 5: Retention depth
def compute_retention_depth(df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute % single-day, multi-day, multi-month users.
    """
    df = df.copy()
    df["year_month"] = df["creation_datetime"].dt.tz_localize(None).dt.to_period("M")
    # Active days per user
    active_days = (
        df.groupby("sender_id")["creation_date"]
        .nunique()
        .reset_index(name="active_days")
    )
    # Active months per user
    active_months = (
        df.groupby("sender_id")["year_month"]
        .nunique()
        .reset_index(name="active_months")
    )
    retention = active_days.merge(active_months, on="sender_id")
    # Single-day users
    retention["single_day"] = (retention["active_days"] == 1).astype(int)
    # Multi-day users
    retention["multi_day"] = (retention["active_days"] > 1).astype(int)
    # Multi-month users
    retention["multi_month"] = (retention["active_months"] > 1).astype(int)
    # Aggregate
    retention_summary = pd.DataFrame(
        {
            "single_day_pct": [retention["single_day"].mean()],
            "multi_day_pct": [retention["multi_day"].mean()],
            "multi_month_pct": [retention["multi_month"].mean()],
        }
    )
    return retention_summary


# Objective 6: Segment Value
def compute_segment_metrics(df: pd.DataFrame, segment: str) -> dict:
    """
    Compute segment-level engagement metrics.
    Returns a dataframe including number of users, average events per user, and activation rate.
    """
    # User-level events and activation
    user_metrics = (
        df.groupby("sender_id")
        .agg(
            total_events=("id", "count"),
            activation_status=(
                "license_status",
                lambda x: (x.astype(str).str.upper() == "ACTIVE").any(),
            ),
        )
        .reset_index()
    )

    seg_df = (
        df.merge(user_metrics, on="sender_id")
        .groupby(segment)
        .agg(
            total_users=("sender_id", "nunique"),
            avg_events_per_user=("total_events", "mean"),
            activation_rate=("activation_status", "mean"),
        )
        .reset_index()
    )
    return seg_df


def country_to_business_area(df: pd.DataFrame) -> pd.DataFrame:
    """
    Map countries to business areas.
    """
    df = df.copy()
    cb_df = (
        df.groupby("country")["business_area"]
        .agg(lambda x: x.mode()[0] if not x.mode().empty else None)
        .reset_index()
    )
    return cb_df


# Full analytics pipeline
def run_analytics_pipeline(df: pd.DataFrame) -> dict:
    """
    Run full analytics pipeline for the business objectives.

    Returns:
        dict: A dictionary containing the results of the analytics pipeline. Includes:
        - monthly_active_users: Monthly Active Users
        - yearly_avg_mau: Yearly Average MAU
        - monthly_user_engagement: Monthly Events per Active User
        - concentration_curve: Engagement Concentration Curve
        - license_engagement: License-based Engagement Metrics
        - retention_summary: Retention Depth Metrics
        - <segment>_engagement: Segment-level Engagement Metrics for each segment
        - country_to_business_area: Country to Business Area Mapping
    """
    logger.info("Starting analytics pipeline...")

    # Consolidate low-frequency categories
    high_freq_cols = ["country", "title"]
    df = consolidate_low_frequency_categories(df, columns=high_freq_cols)

    outputs = {}

    # Objective 1
    outputs["monthly_active_users"], outputs["yearly_avg_mau"] = compute_active_users(
        df
    )
    logger.info("Computed MAU and Yearly Average MAU.")

    # Objective 2
    outputs["monthly_user_engagement"] = compute_monthly_user_events(df)
    logger.info("Computed monthly events per active user.")

    # Objective 3
    outputs["concentration_curve"] = compute_engagement_concentration(df)
    logger.info("Computed engagement concentration curve.")

    # Objective 4
    outputs["license_engagement"] = compute_license_engagement(df)
    logger.info("Computed license-based engagement metrics.")

    # Objective 5
    outputs["retention_summary"] = compute_retention_depth(df)
    logger.info("Computed retention depth metrics.")

    # Objective 6
    segments = ["country"]
    for seg in segments:
        outputs[f"{seg}_engagement"] = compute_segment_metrics(df, seg)
    logger.info("Computed segment-level metrics for: " + ", ".join(segments) + ".")

    # Others
    outputs["country_to_business_area"] = country_to_business_area(df)
    logger.info("Mapped countries to business areas.")

    logger.info("Analytics pipeline completed.")

    return outputs
