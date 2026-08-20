"""Rule-based GulfCart variance commentary (deterministic, no LLM)."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUTPUTS = ROOT / "outputs"
COMMENTARY_PATH = OUTPUTS / "commentary.md"

MATERIALITY_AED = 5000.0


def _sign_label(value: float) -> str:
    if value > 0:
        return "favourable"
    if value < 0:
        return "unfavourable"
    return "flat"


def narrate(variance: pd.DataFrame, summary: dict) -> str:
    total = summary["total_sales_variance_aed"]
    price = summary["price_variance_aed"]
    volume = summary["volume_variance_aed"]

    city_items = sorted(
        summary["variance_by_city_aed"].items(), key=lambda kv: abs(kv[1]), reverse=True
    )
    cat_items = sorted(
        summary["variance_by_category_aed"].items(), key=lambda kv: abs(kv[1]), reverse=True
    )

    ranked = variance.assign(abs_var=variance["total_sales_variance_aed"].abs())
    top = ranked.sort_values("abs_var", ascending=False).head(5)

    lines = [
        "# GulfCart GMV variance commentary",
        "",
        f"Total GMV variance is **{total:,.2f} AED** ({_sign_label(total)} vs budget),",
        f"of which price is **{price:,.2f} AED** and volume is **{volume:,.2f} AED**.",
        "",
        "## Cities",
    ]
    for city, value in city_items:
        lines.append(f"- {city}: {value:,.2f} AED ({_sign_label(value)})")

    lines.extend(["", "## Categories"])
    for category, value in cat_items:
        lines.append(f"- {category}: {value:,.2f} AED ({_sign_label(value)})")

    lines.extend(["", "## Material line items (top 5 by absolute GMV variance)"])
    for _, row in top.iterrows():
        v = float(row["total_sales_variance_aed"])
        tag = "MATERIAL" if abs(v) >= MATERIALITY_AED else "watch"
        lines.append(
            f"- [{tag}] {row['period']} {row['city']} {row['dark_store_id']} "
            f"{row['sku']}: {v:,.2f} AED "
            f"(price {row['price_variance_aed']:,.2f}, volume {row['volume_variance_aed']:,.2f})"
        )

    lines.extend(
        [
            "",
            "## Agent notes",
            "- Decomposition is price × actual qty and volume × budget price; mix sits inside volume.",
            "- Commentary is template-driven so the audit trail is reproducible without an LLM.",
            "",
        ]
    )
    return "\n".join(lines)


def write_commentary(variance: pd.DataFrame, summary: dict, path: Path | None = None) -> Path:
    out = path or COMMENTARY_PATH
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(narrate(variance, summary), encoding="utf-8")
    return out
