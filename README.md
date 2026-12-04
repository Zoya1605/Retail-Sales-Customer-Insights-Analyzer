# Retail Sales & Customer Insights Analyzer

An end-to-end retail data analytics pipeline built with **Python, Pandas, and NumPy** to clean raw e-commerce/retail transaction logs, compute revenue and customer retention metrics, detect high-value order outliers, and export structured summary reports.

## Key Features

- **Automated Data Cleaning Pipeline:** Removes duplicate `order_id` entries, standardizes city/category text casing, parses timestamps, and imputes missing quantities and unit prices using category-level medians.
- **Vectorized Financial & Statistical Calculations:** Uses NumPy arrays to compute gross/net revenue after discounts, mean/median/90th-percentile order values, and Z-score outlier flags (`|z| > 2.5`).
- **Multi-Dimensional Business Insights:**
  - Monthly revenue trends and Month-over-Month (`MoM %`) growth rates
  - Category-level revenue share, unit volume, and average order value (AOV)
  - City-wise revenue distribution and peak shopping hour analysis
  - Repeat buyer rate and customer segment performance
- **Automated Report Export:** Outputs a clean analysis-ready CSV (`output/cleaned_retail_sales.csv`) alongside an executive Markdown report (`output/executive_summary.md`).

## Tech Stack

- **Language:** Python 3.10+
- **Libraries:** Pandas, NumPy

## Project Structure

```text
Retail-Sales-Customer-Insights-Analyzer/
├── analyzer.py                 # Main data cleaning, NumPy stats & reporting pipeline
├── requirements.txt            # Python dependencies (pandas, numpy)
├── data/
│   └── retail_sales_raw.csv    # Raw transaction dataset (462 rows with duplicates & nulls)
├── output/
│   ├── cleaned_retail_sales.csv # Deduplicated & enriched dataset
│   └── executive_summary.md     # Generated KPI & category insights report
└── README.md                   # Project documentation
```

## How to Run

1. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

2. **Execute the analytics pipeline:**
   ```bash
   python analyzer.py
   ```
