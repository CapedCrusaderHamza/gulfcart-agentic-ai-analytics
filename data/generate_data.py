"""Generate deterministic GulfCart budget vs actual P&L lines."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "gulfcart_pnl.csv"
SEED = 42

CITIES = ("Dubai", "Abu Dhabi", "Sharjah")
STORES = {
    "Dubai": ("DXB-ALQ", "DXB-MAR", "DXB-JBR"),
    "Abu Dhabi": ("AUH-COR", "AUH-KHL", "AUH-YAS"),
    "Sharjah": ("SHJ-MAJ", "SHJ-ALN", "SHJ-MUW"),
}
CATEGORIES = ("Grocery", "Fresh", "Pharmacy", "Household")
SKUS = {
    "Grocery": ("GC-MILK-1L", "GC-RICE-5KG"),
    "Fresh": ("FR-TOMATO-KG", "FR-CHICKEN-KG"),
    "Pharmacy": ("PH-PARA-500", "PH-VITD-60"),
    "Household": ("HH-TISSUE-12", "HH-DETER-2L"),
}
PERIODS = ("2026-06", "2026-07")

# Budget unit prices (AED) and typical monthly units per store
BUDGET_PRICE = {
    "GC-MILK-1L": 6.50,
    "GC-RICE-5KG": 28.00,
    "FR-TOMATO-KG": 7.25,
    "FR-CHICKEN-KG": 18.90,
    "PH-PARA-500": 12.00,
    "PH-VITD-60": 45.00,
    "HH-TISSUE-12": 16.50,
    "HH-DETER-2L": 22.75,
}
BUDGET_QTY = {
    "GC-MILK-1L": 4200,
    "GC-RICE-5KG": 980,
    "FR-TOMATO-KG": 1600,
    "FR-CHICKEN-KG": 1100,
    "PH-PARA-500": 640,
    "PH-VITD-60": 210,
    "HH-TISSUE-12": 740,
    "HH-DETER-2L": 510,
}

CITY_VOLUME_FACTOR = {"Dubai": 1.15, "Abu Dhabi": 0.95, "Sharjah": 0.82}


def generate_dataframe(seed: int = SEED) -> pd.DataFrame:
    """Build SKU × store × period budget and actuals with planted mix shifts."""
    rng = np.random.default_rng(seed)
    rows: list[dict] = []

    for period in PERIODS:
        period_shock = 0.04 if period == "2026-07" else 0.0
        for city in CITIES:
            for store in STORES[city]:
                for category in CATEGORIES:
                    for sku in SKUS[category]:
                        bq = int(round(BUDGET_QTY[sku] * CITY_VOLUME_FACTOR[city]))
                        bp = BUDGET_PRICE[sku]
                        qty_noise = rng.normal(0.02 + period_shock, 0.06)
                        price_noise = rng.normal(-0.01, 0.03)
                        # Planted July Dubai Fresh inflation and promo volume
                        if period == "2026-07" and city == "Dubai" and category == "Fresh":
                            qty_noise += 0.18
                            price_noise += 0.09
                        if period == "2026-07" and category == "Pharmacy":
                            qty_noise -= 0.12
                        aq = max(1, int(round(bq * (1.0 + qty_noise))))
                        ap = round(max(0.50, bp * (1.0 + price_noise)), 2)
                        rows.append(
                            {
                                "period": period,
                                "city": city,
                                "dark_store_id": store,
                                "category": category,
                                "sku": sku,
                                "budget_qty": bq,
                                "actual_qty": aq,
                                "budget_unit_price_aed": bp,
                                "actual_unit_price_aed": ap,
                            }
                        )

    df = pd.DataFrame(rows)
    df["budget_sales_aed"] = df["budget_qty"] * df["budget_unit_price_aed"]
    df["actual_sales_aed"] = df["actual_qty"] * df["actual_unit_price_aed"]
    return df


def write_pnl(path: Path | None = None) -> Path:
    out = path or DATA_PATH
    out.parent.mkdir(parents=True, exist_ok=True)
    df = generate_dataframe()
    df.to_csv(out, index=False)
    return out


def main() -> None:
    path = write_pnl()
    df = pd.read_csv(path)
    print(f"Wrote {len(df)} P&L lines to {path}")
    print(df.groupby("city")[["budget_sales_aed", "actual_sales_aed"]].sum().round(2).to_string())


if __name__ == "__main__":
    main()
