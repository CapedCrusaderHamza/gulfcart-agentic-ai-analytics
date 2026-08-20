"""Price and volume variance engine for GulfCart P&L lines."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from agent.narrator import write_commentary
from data.generate_data import DATA_PATH

ROOT = Path(__file__).resolve().parents[1]
OUTPUTS = ROOT / "outputs"
VARIANCE_CSV = OUTPUTS / "variance_table.csv"
SUMMARY_JSON = OUTPUTS / "variance_summary.json"

RECON_TOLERANCE_AED = 0.01


def load_pnl(path: Path | None = None) -> pd.DataFrame:
    pnl_path = path or DATA_PATH
    if not pnl_path.exists():
        raise FileNotFoundError(
            f"P&L file not found: {pnl_path}. Run python data/generate_data.py first."
        )
    return pd.read_csv(pnl_path)


def compute_variances(df: pd.DataFrame) -> pd.DataFrame:
    """Decompose sales variance into price and volume. Mix is embedded in volume."""
    out = df.copy()
    out["budget_sales_aed"] = out["budget_qty"] * out["budget_unit_price_aed"]
    out["actual_sales_aed"] = out["actual_qty"] * out["actual_unit_price_aed"]
    out["price_variance_aed"] = (
        out["actual_unit_price_aed"] - out["budget_unit_price_aed"]
    ) * out["actual_qty"]
    out["volume_variance_aed"] = (
        out["actual_qty"] - out["budget_qty"]
    ) * out["budget_unit_price_aed"]
    out["total_sales_variance_aed"] = out["actual_sales_aed"] - out["budget_sales_aed"]
    out["recon_gap_aed"] = (
        out["price_variance_aed"]
        + out["volume_variance_aed"]
        - out["total_sales_variance_aed"]
    )
    return out


def summarize(df: pd.DataFrame) -> dict:
    def _sum(col: str) -> float:
        return round(float(df[col].sum()), 2)

    by_city = (
        df.groupby("city", as_index=True)["total_sales_variance_aed"]
        .sum()
        .round(2)
        .to_dict()
    )
    by_category = (
        df.groupby("category", as_index=True)["total_sales_variance_aed"]
        .sum()
        .round(2)
        .to_dict()
    )
    return {
        "line_count": int(len(df)),
        "budget_sales_aed": _sum("budget_sales_aed"),
        "actual_sales_aed": _sum("actual_sales_aed"),
        "price_variance_aed": _sum("price_variance_aed"),
        "volume_variance_aed": _sum("volume_variance_aed"),
        "total_sales_variance_aed": _sum("total_sales_variance_aed"),
        "max_abs_recon_gap_aed": round(float(df["recon_gap_aed"].abs().max()), 6),
        "variance_by_city_aed": by_city,
        "variance_by_category_aed": by_category,
    }


def run(pnl_path: Path | None = None) -> tuple[pd.DataFrame, dict]:
    OUTPUTS.mkdir(parents=True, exist_ok=True)
    pnl = load_pnl(pnl_path)
    variance = compute_variances(pnl)
    max_gap = float(variance["recon_gap_aed"].abs().max())
    if max_gap > RECON_TOLERANCE_AED:
        raise ValueError(f"Price + volume does not recon to total (max gap {max_gap} AED)")

    summary = summarize(variance)
    variance.to_csv(VARIANCE_CSV, index=False)
    SUMMARY_JSON.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    commentary_path = write_commentary(variance, summary)
    print(f"Wrote {VARIANCE_CSV}")
    print(f"Wrote {SUMMARY_JSON}")
    print(f"Wrote {commentary_path}")
    print(
        "GMV variance {total:,.2f} AED | price {price:,.2f} | volume {volume:,.2f}".format(
            total=summary["total_sales_variance_aed"],
            price=summary["price_variance_aed"],
            volume=summary["volume_variance_aed"],
        )
    )
    return variance, summary


def main() -> None:
    run()


if __name__ == "__main__":
    main()
