"""CLI smoke tests and parameter dataclass validation tests."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from hen_fouling.cli import main
from hen_fouling.params import (
    CrudeProperties,
    EconomicsParams,
    ExchangerSpec,
    FoulingParams,
    load_train_config,
)

CONFIG_PATH = Path(__file__).resolve().parents[1] / "configs" / "crude_5hex_train.yaml"


def test_cli_estimate_and_optimize(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """CLI entry point runs estimate and optimize commands cleanly and writes JSON."""
    rc_est = main(["--config", str(CONFIG_PATH), "estimate", "--sigma-T", "0.5", "--seed", "11"])
    assert rc_est == 0
    est_payload = json.loads(capsys.readouterr().out)
    assert est_payload["provenance"] == "synthetic-disturbance"
    assert est_payload["mean_rts_rel_rmse_pct"] < 8.0

    out_json = tmp_path / "opt_summary.json"
    rc_opt = main(
        [
            "--config",
            str(CONFIG_PATH),
            "optimize",
            "--calendar-weeks",
            "16",
            "--out-json",
            str(out_json),
        ]
    )
    assert rc_opt == 0
    opt_payload = json.loads(out_json.read_text(encoding="utf-8"))
    assert "optimal" in opt_payload["termination"].lower()
    assert opt_payload["milp_savings_vs_noclean_usd"] > 0.0
    assert opt_payload["milp_savings_vs_calendar_usd"] > 0.0


def test_param_validation_rejects_unphysical_inputs() -> None:
    """Dataclass validators catch non-positive properties, bad bounds, and missing temps."""
    with pytest.raises(ValueError, match="positive"):
        CrudeProperties(0.0, 2400.0, 780.0, 0.125, 1.4e-3, 453.15, 1650.0, 120.0, 250.0)
    with pytest.raises(ValueError, match="T_target_C"):
        CrudeProperties(120.0, 2400.0, 780.0, 0.125, 1.4e-3, 453.15, 1650.0, 260.0, 250.0)
    with pytest.raises(ValueError, match="R_f_resid"):
        FoulingParams(0.01, 42000.0, 5e-13, 3e-3, 2e-3, 10.0, 0.25)
    with pytest.raises(ValueError, match="furnace_efficiency"):
        EconomicsParams(52, 1.2, 10.0, 0.0561, 50.0, 0.08, 0.75, 5000.0, 1, 6)

    foul = FoulingParams(0.01, 42000.0, 5e-13, 2.5e-5, 2e-3, 20.0, 0.25)
    with pytest.raises(ValueError, match="exactly one"):
        ExchangerSpec(
            "EX", "test", 100.0, 400.0, 1200.0, 50.0, 2300.0, None, None, None,
            1, 200, 2, 0.02, 6.0, 40000.0, foul, 25000.0, 2.0,
        )

    cfg = load_train_config(CONFIG_PATH)
    with pytest.raises(KeyError, match="Unknown exchanger"):
        cfg.index_of("NO_SUCH_HEX")
