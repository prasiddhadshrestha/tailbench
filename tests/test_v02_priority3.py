"""v0.2.0 Priority 3 tests: SHA-256 provenance manifest & rolling deterioration."""

import hashlib
import json
from pathlib import Path

import pandas as pd

from tailbench.core.deterioration import plot_rolling_deterioration, rolling_quant_break_rate


def test_harvested_manifest_hashes_match():
    harvest_dir = Path("data/harvested")
    manifest = json.loads((harvest_dir / "manifest.json").read_text(encoding="utf-8"))
    assert len(manifest["files"]) == 5
    for fname, meta in manifest["files"].items():
        actual_sha = hashlib.sha256((harvest_dir / fname).read_bytes()).hexdigest()
        assert actual_sha == meta["sha256"]


def test_rolling_deterioration_and_plot(tmp_path: Path):
    prem_df = pd.read_parquet("data/harvested/prem_10seasons.parquet")
    rets_df = pd.read_parquet("data/harvested/quant_daily_returns.parquet")
    q_roll = rolling_quant_break_rate(rets_df)
    assert len(q_roll) > 1000
    out = plot_rolling_deterioration(prem_df, rets_df, tmp_path / "rolling.png")
    assert out.exists()
