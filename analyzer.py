"""
Retail Sales & Customer Insights Analyzer
-----------------------------------------
End-to-end retail data cleaning, statistical profiling, and business reporting
pipeline built with Python, Pandas, and NumPy.
"""

from pathlib import Path
import numpy as np
import pandas as pd


BASE_DIR = Path(__file__).resolve().parent
RAW_DATA_PATH = BASE_DIR / "data" / "retail_sales_raw.csv"
OUTPUT_DIR = BASE_DIR / "output"
CLEANED_DATA_PATH = OUTPUT_DIR / "cleaned_retail_sales.csv"
SUMMARY_REPORT_PATH = OUTPUT_DIR / "executive_summary.md"


def load_and_clean_data(csv_path: Path) -> tuple[pd.DataFrame, dict]:
    """Load raw CSV orders, deduplicate records, impute missing fields, and engineer metrics."""
    df = pd.read_csv(csv_path)
    audit = {"raw_rows": int(len(df))}

    # 1. Remove exact duplicate orders
    df = df.drop_duplicates(subset=["order_id"], keep="first").copy()
    audit["duplicates_removed"] = audit["raw_rows"] - int(len(df))

    # 2. Standardize text formatting
    df["city"] = df["city"].astype(str).str.strip().str.title()
    df["category"] = df["category"].astype(str).str.strip()
    df["payment_method"] = df["payment_method"].astype(str).str.strip()

    # 3. Parse timestamps and extract calendar features
    df["order_timestamp"] = pd.to_datetime(df["order_timestamp"], errors="coerce")
    df = df.dropna(subset=["order_timestamp"]).copy()
    df["order_month"] = df["order_timestamp"].dt.to_period("M").astype(str)
    df["order_hour"] = df["order_timestamp"].dt.hour
    df["day_of_week"] = df["order_timestamp"].dt.day_name()

    # 4. Impute missing numeric values using category medians
    missing_qty = int(df["quantity"].isna().sum())
    missing_price = int(df["unit_price"].isna().sum())
    audit["missing_values_imputed"] = missing_qty + missing_price

    df["quantity"] = df["quantity"].fillna(df["quantity"].median()).astype(int)
    category_medians = df.groupby("category")["unit_price"].transform("median")
    df["unit_price"] = df["unit_price"].fillna(category_medians).round(2)
    df["discount_pct"] = df["discount_pct"].fillna(0.0)

    # 5. Vectorized financial calculations using NumPy
    gross_amount = df["quantity"].to_numpy() * df["unit_price"].to_numpy()
    discount_factor = 1.0 - (df["discount_pct"].to_numpy() / 100.0)
    df["gross_revenue"] = np.round(gross_amount, 2)
    df["net_revenue"] = np.round(gross_amount * discount_factor, 2)

    # 6. Flag high-value outlier orders via Z-score (|z| > 2.5)
    rev = df["net_revenue"].to_numpy()
    mean_rev = float(np.mean(rev))
    std_rev = float(np.std(rev, ddof=1)) if len(rev) > 1 else 1.0
    z_scores = (rev - mean_rev) / std_rev
    df["is_high_value_outlier"] = np.abs(z_scores) > 2.5

    audit["clean_rows"] = int(len(df))
    audit["outlier_orders"] = int(df["is_high_value_outlier"].sum())
    return df, audit


def compute_analytics(df: pd.DataFrame) -> dict:
    """Compute KPIs, monthly growth, category rankings, peak hours, and customer insights."""
    net_rev = df["net_revenue"].to_numpy()

    kpis = {
        "total_orders": int(len(df)),
        "unique_customers": int(df["customer_id"].nunique()),
        "total_net_revenue": float(np.sum(net_rev)),
        "average_order_value": float(np.mean(net_rev)),
        "median_order_value": float(np.median(net_rev)),
        "p90_order_value": float(np.percentile(net_rev, 90)),
        "avg_discount_pct": float(np.mean(df["discount_pct"].to_numpy())),
    }

    # Monthly trend & Month-over-Month (MoM) growth
    monthly = (
        df.groupby("order_month", as_index=False)
        .agg(
            orders=("order_id", "count"),
            customers=("customer_id", "nunique"),
            revenue=("net_revenue", "sum"),
        )
        .sort_values("order_month")
    )
    monthly["mom_growth_pct"] = (monthly["revenue"].pct_change() * 100).round(2)

    # Category performance
    category_summary = (
        df.groupby("category", as_index=False)
        .agg(
            orders=("order_id", "count"),
            units_sold=("quantity", "sum"),
            revenue=("net_revenue", "sum"),
            avg_order_value=("net_revenue", "mean"),
        )
        .sort_values("revenue", ascending=False)
    )
    category_summary["revenue_share_pct"] = (
        category_summary["revenue"] / kpis["total_net_revenue"] * 100
    ).round(2)

    # City breakdown
    city_summary = (
        df.groupby("city", as_index=False)
        .agg(
            orders=("order_id", "count"),
            revenue=("net_revenue", "sum"),
        )
        .sort_values("revenue", ascending=False)
    )

    # Peak shopping hours
    hourly_summary = (
        df.groupby("order_hour", as_index=False)
        .agg(orders=("order_id", "count"), revenue=("net_revenue", "sum"))
        .sort_values("orders", ascending=False)
    )

    # Customer retention & segmentation
    customer_orders = df.groupby("customer_id").agg(
        order_count=("order_id", "count"),
        total_spend=("net_revenue", "sum"),
    )
    repeat_customers = int((customer_orders["order_count"] > 1).sum())
    repeat_rate_pct = round(repeat_customers / len(customer_orders) * 100, 2)

    segment_summary = (
        df.groupby("customer_segment", as_index=False)
        .agg(
            customers=("customer_id", "nunique"),
            orders=("order_id", "count"),
            revenue=("net_revenue", "sum"),
        )
        .sort_values("revenue", ascending=False)
    )

    return {
        "kpis": kpis,
        "monthly": monthly,
        "category": category_summary,
        "city": city_summary,
        "hourly": hourly_summary,
        "repeat_customers": repeat_customers,
        "repeat_rate_pct": repeat_rate_pct,
        "segment": segment_summary,
    }


def export_markdown_report(audit: dict, stats: dict, report_path: Path) -> None:
    """Write a clean executive summary report in Markdown format."""
    kpis = stats["kpis"]
    top_cat = stats["category"].iloc[0]
    top_city = stats["city"].iloc[0]
    peak_hour = int(stats["hourly"].iloc[0]["order_hour"])

    lines = [
        "# Retail Sales & Customer Insights — Executive Report",
        "",
        "## 1. Data Cleaning & Quality Audit",
        f"- **Raw Records Loaded:** {audit['raw_rows']}",
        f"- **Duplicate Orders Removed:** {audit['duplicates_removed']}",
        f"- **Missing Values Imputed (Category Median):** {audit['missing_values_imputed']}",
        f"- **Clean Validated Records:** {audit['clean_rows']}",
        f"- **High-Value Outlier Orders Flagged (|Z| > 2.5):** {audit['outlier_orders']}",
        "",
        "## 2. Core Business KPIs",
        f"- **Total Net Revenue:** ₹{kpis['total_net_revenue']:,.2f}",
        f"- **Total Orders:** {kpis['total_orders']} across {kpis['unique_customers']} unique customers",
        f"- **Average Order Value (AOV):** ₹{kpis['average_order_value']:,.2f}",
        f"- **Median Order Value:** ₹{kpis['median_order_value']:,.2f} (90th Percentile: ₹{kpis['p90_order_value']:,.2f})",
        f"- **Repeat Customer Rate:** {stats['repeat_rate_pct']}% ({stats['repeat_customers']} repeat buyers)",
        f"- **Top Category:** {top_cat['category']} (₹{top_cat['revenue']:,.2f} | {top_cat['revenue_share_pct']}% share)",
        f"- **Top Performing City:** {top_city['city']} (₹{top_city['revenue']:,.2f})",
        f"- **Peak Order Hour:** {peak_hour:02d}:00 – {peak_hour + 1:02d}:00",
        "",
        "## 3. Monthly Revenue & MoM Growth",
        "| Month | Orders | Unique Customers | Net Revenue (₹) | MoM Growth (%) |",
        "| :--- | ---: | ---: | ---: | ---: |",
    ]

    for _, row in stats["monthly"].iterrows():
        growth = "—" if pd.isna(row["mom_growth_pct"]) else f"{row['mom_growth_pct']:+.2f}%"
        lines.append(
            f"| {row['order_month']} | {int(row['orders'])} | {int(row['customers'])} | ₹{row['revenue']:,.2f} | {growth} |"
        )

    lines.extend([
        "",
        "## 4. Category Performance Breakdown",
        "| Category | Orders | Units Sold | Net Revenue (₹) | Revenue Share | Avg Order Value (₹) |",
        "| :--- | ---: | ---: | ---: | ---: | ---: |",
    ])

    for _, row in stats["category"].iterrows():
        lines.append(
            f"| {row['category']} | {int(row['orders'])} | {int(row['units_sold'])} | "
            f"₹{row['revenue']:,.2f} | {row['revenue_share_pct']:.2f}% | ₹{row['avg_order_value']:,.2f} |"
        )

    lines.extend([
        "",
        "## 5. Regional Revenue Breakdown",
        "| City | Orders | Net Revenue (₹) |",
        "| :--- | ---: | ---: |",
    ])

    for _, row in stats["city"].iterrows():
        lines.append(f"| {row['city']} | {int(row['orders'])} | ₹{row['revenue']:,.2f} |")

    report_path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    cleaned_df, audit = load_and_clean_data(RAW_DATA_PATH)
    stats = compute_analytics(cleaned_df)

    cleaned_df.to_csv(CLEANED_DATA_PATH, index=False)
    export_markdown_report(audit, stats, SUMMARY_REPORT_PATH)

    kpis = stats["kpis"]
    print("=" * 60)
    print("RETAIL SALES & CUSTOMER INSIGHTS ANALYZER")
    print("=" * 60)
    print(f"Cleaned Records   : {audit['clean_rows']} (removed {audit['duplicates_removed']} duplicates, imputed {audit['missing_values_imputed']} nulls)")
    print(f"Total Net Revenue : ₹{kpis['total_net_revenue']:,.2f}")
    print(f"Average Order Val : ₹{kpis['average_order_value']:,.2f} | Median: ₹{kpis['median_order_value']:,.2f}")
    print(f"Repeat Buyer Rate : {stats['repeat_rate_pct']}%")
    print(f"Top Category      : {stats['category'].iloc[0]['category']}")
    print(f"Top City          : {stats['city'].iloc[0]['city']}")
    print("-" * 60)
    print(f"Saved cleaned CSV : {CLEANED_DATA_PATH}")
    print(f"Saved summary MD  : {SUMMARY_REPORT_PATH}")


if __name__ == "__main__":
    main()
