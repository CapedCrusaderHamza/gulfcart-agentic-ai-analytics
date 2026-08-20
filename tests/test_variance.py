"""Unit tests for GulfCart variance identities and pipeline artefacts."""

from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from agent.narrator import narrate
from data.generate_data import generate_dataframe
from engine.variance_engine import RECON_TOLERANCE_AED, compute_variances, summarize


class VarianceIdentityTests(unittest.TestCase):
    def test_price_plus_volume_equals_total_on_fixture(self) -> None:
        df = pd.DataFrame(
            {
                "period": ["2026-07"],
                "city": ["Dubai"],
                "dark_store_id": ["DXB-MAR"],
                "category": ["Grocery"],
                "sku": ["GC-MILK-1L"],
                "budget_qty": [100],
                "actual_qty": [110],
                "budget_unit_price_aed": [5.00],
                "actual_unit_price_aed": [5.50],
            }
        )
        result = compute_variances(df)
        row = result.iloc[0]
        self.assertAlmostEqual(row["price_variance_aed"], 55.0)
        self.assertAlmostEqual(row["volume_variance_aed"], 50.0)
        self.assertAlmostEqual(row["total_sales_variance_aed"], 105.0)
        self.assertAlmostEqual(row["recon_gap_aed"], 0.0)

    def test_generated_book_reconciles(self) -> None:
        result = compute_variances(generate_dataframe())
        max_gap = float(result["recon_gap_aed"].abs().max())
        self.assertLessEqual(max_gap, RECON_TOLERANCE_AED)

    def test_summary_totals_match_columns(self) -> None:
        result = compute_variances(generate_dataframe())
        summary = summarize(result)
        self.assertEqual(summary["line_count"], len(result))
        self.assertAlmostEqual(
            summary["total_sales_variance_aed"],
            round(float(result["total_sales_variance_aed"].sum()), 2),
        )


class GeneratorTests(unittest.TestCase):
    def test_schema_and_positive_quantities(self) -> None:
        df = generate_dataframe()
        required = {
            "period",
            "city",
            "dark_store_id",
            "category",
            "sku",
            "budget_qty",
            "actual_qty",
            "budget_unit_price_aed",
            "actual_unit_price_aed",
        }
        self.assertTrue(required.issubset(df.columns))
        self.assertGreater(len(df), 0)
        self.assertTrue((df["budget_qty"] > 0).all())
        self.assertTrue((df["actual_qty"] > 0).all())
        self.assertEqual(set(df["city"].unique()), {"Dubai", "Abu Dhabi", "Sharjah"})

    def test_seed_is_deterministic(self) -> None:
        a = generate_dataframe(42)
        b = generate_dataframe(42)
        pd.testing.assert_frame_equal(a, b)


class NarratorTests(unittest.TestCase):
    def test_commentary_mentions_total(self) -> None:
        result = compute_variances(generate_dataframe())
        summary = summarize(result)
        text = narrate(result, summary)
        self.assertIn("GulfCart GMV variance commentary", text)
        self.assertIn("Dubai", text)


class ArtefactTests(unittest.TestCase):
    """Integration checks used after the sequential pipeline writes outputs/."""

    def test_generated_csv_exists_after_pipeline(self) -> None:
        pnl = ROOT / "data" / "gulfcart_pnl.csv"
        if not pnl.exists():
            self.skipTest("run python data/generate_data.py first")
        df = pd.read_csv(pnl)
        self.assertGreater(len(df), 0)

    def test_variance_outputs_exist_after_engine(self) -> None:
        table = ROOT / "outputs" / "variance_table.csv"
        summary_path = ROOT / "outputs" / "variance_summary.json"
        commentary = ROOT / "outputs" / "commentary.md"
        if not table.exists():
            self.skipTest("run python -m engine.variance_engine first")
        self.assertTrue(summary_path.exists())
        self.assertTrue(commentary.exists())
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        self.assertIn("total_sales_variance_aed", summary)


if __name__ == "__main__":
    unittest.main()
