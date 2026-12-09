"""End-to-end smoke test for tailbench CLI and plot generation."""

from pathlib import Path

import pytest

from tailbench.cli import main


@pytest.mark.slow
def test_cli_generates_plots(tmp_path: Path):
    rc = main(["--plots", "--plot-dir", str(tmp_path)])
    assert rc == 0
    assert (tmp_path / "prem_brier_ladder.png").exists()
    assert (tmp_path / "quant_kupiec_2022.png").exists()
    assert (tmp_path / "quant_regime_and_overfit.png").exists()
