"""Independent audit of GulfCart variance artefacts (maker-checker)."""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import pandas as pd

from data.generate_data import DATA_PATH
from engine.variance_engine import (
    RECON_TOLERANCE_AED,
    SUMMARY_JSON,
    VARIANCE_CSV,
    compute_variances,
    load_pnl,
    summarize,
)
from agent.narrator import COMMENTARY_PATH

ROOT = Path(__file__).resolve().parents[1]
OUTPUTS = ROOT / "outputs"
AUDIT_LOG = OUTPUTS / "audit_log.json"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    digest.update(path.read_bytes())
    return digest.hexdigest()


def verify() -> dict:
    findings: list[str] = []

    required = [DATA_PATH, VARIANCE_CSV, SUMMARY_JSON, COMMENTARY_PATH]
    for path in required:
        if not path.exists():
            findings.append(f"missing artefact: {path}")

    if findings:
        return {"status": "FAIL", "findings": findings}

    source = load_pnl(DATA_PATH)
    independent = compute_variances(source)
    independent_summary = summarize(independent)
    written = pd.read_csv(VARIANCE_CSV)
    saved_summary = json.loads(SUMMARY_JSON.read_text(encoding="utf-8"))

    if len(written) != len(independent):
        findings.append(f"row count mismatch: csv={len(written)} independent={len(independent)}")

    for col in (
        "price_variance_aed",
        "volume_variance_aed",
        "total_sales_variance_aed",
    ):
        gap = (written[col] - independent[col]).abs().max()
        if float(gap) > RECON_TOLERANCE_AED:
            findings.append(f"{col} diverges from independent recompute (max gap {gap})")

    max_recon = float(independent["recon_gap_aed"].abs().max())
    if max_recon > RECON_TOLERANCE_AED:
        findings.append(f"identity break: price+volume vs total, max gap {max_recon} AED")

    for key in (
        "budget_sales_aed",
        "actual_sales_aed",
        "price_variance_aed",
        "volume_variance_aed",
        "total_sales_variance_aed",
    ):
        if abs(float(saved_summary[key]) - float(independent_summary[key])) > 0.05:
            findings.append(f"summary {key} does not match independent total")

    commentary = COMMENTARY_PATH.read_text(encoding="utf-8")
    if "GulfCart GMV variance commentary" not in commentary:
        findings.append("commentary header missing")
    if "Total GMV variance" not in commentary:
        findings.append("commentary total missing")

    status = "PASS" if not findings else "FAIL"
    return {
        "status": status,
        "findings": findings,
        "source_sha256": sha256_file(DATA_PATH),
        "variance_sha256": sha256_file(VARIANCE_CSV),
        "line_count": int(len(independent)),
        "max_recon_gap_aed": round(max_recon, 6),
        "independent_totals": independent_summary,
    }


def main() -> int:
    OUTPUTS.mkdir(parents=True, exist_ok=True)
    result = verify()
    AUDIT_LOG.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"Audit {result['status']}")
    if result["findings"]:
        for item in result["findings"]:
            print(f"  - {item}")
    else:
        print(f"  lines={result['line_count']} recon_gap={result['max_recon_gap_aed']}")
        print(f"  source_sha256={result['source_sha256']}")
    print(f"Wrote {AUDIT_LOG}")
    return 0 if result["status"] == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
