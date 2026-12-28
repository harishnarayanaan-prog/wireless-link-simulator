"""Tests for Monte-Carlo simulation engine, link budget calculator, and CLI."""

from __future__ import annotations

import pytest
from pydantic import ValidationError
from typer.testing import CliRunner

from wls.channels import ChannelType
from wls.cli import app
from wls.engine import simulate_ber_point
from wls.link_budget import (
    LinkBudgetInput,
    compute_link_budget,
    db_to_linear,
    dbm_to_watts,
    free_space_path_loss_db,
    linear_to_db,
    thermal_noise_power_dbm,
    watts_to_dbm,
)
from wls.modulation import ModulationScheme


def test_engine_determinism_by_seed() -> None:
    r1 = simulate_ber_point(
        ModulationScheme.QPSK, ChannelType.AWGN, 4.0, min_errors=50, max_bits=50_000, seed=123
    )
    r2 = simulate_ber_point(
        ModulationScheme.QPSK, ChannelType.AWGN, 4.0, min_errors=50, max_bits=50_000, seed=123
    )
    assert r1 == r2
    assert r1.ber_ci_low <= r1.ber <= r1.ber_ci_high
    assert r1.ser_ci_low <= r1.ser <= r1.ser_ci_high


def test_link_budget_hand_checked_examples() -> None:
    # FSPL at 1 km and 2.4 GHz (2400 MHz) is about 100.04 dB
    fspl = free_space_path_loss_db(distance_km=1.0, frequency_mhz=2400.0)
    assert fspl == pytest.approx(100.0442, abs=0.01)

    # Thermal noise floor for 20 MHz at 290 K is about -101 dBm (-100.96 dBm)
    noise_dbm = thermal_noise_power_dbm(bandwidth_hz=20e6, temperature_k=290.0)
    assert noise_dbm == pytest.approx(-100.96, abs=0.05)


def test_unit_conversions() -> None:
    assert db_to_linear(10.0) == pytest.approx(10.0, rel=1e-12)
    assert linear_to_db(100.0) == pytest.approx(20.0, rel=1e-12)
    assert dbm_to_watts(30.0) == pytest.approx(1.0, rel=1e-12)
    assert watts_to_dbm(0.001) == pytest.approx(0.0, abs=1e-12)


def test_compute_link_budget_and_validation() -> None:
    inp = LinkBudgetInput(
        tx_power_dbm=20.0,
        tx_gain_dbi=2.0,
        tx_cable_loss_db=1.0,
        distance_km=1.0,
        frequency_mhz=2400.0,
        rx_gain_dbi=2.0,
        rx_cable_loss_db=1.0,
        bandwidth_hz=20e6,
        noise_figure_db=6.0,
        target_ber=1e-5,
        scheme=ModulationScheme.QPSK,
        channel=ChannelType.AWGN,
    )
    out = compute_link_budget(inp)
    assert out.eirp_dbm == pytest.approx(21.0)
    assert out.fspl_db == pytest.approx(100.0442, abs=0.01)
    assert out.rx_power_dbm == pytest.approx(21.0 - 100.0442 + 1.0, abs=0.01)
    assert out.link_margin_db > 0.0

    with pytest.raises(ValidationError):
        LinkBudgetInput(
            tx_power_dbm=20.0,
            distance_km=-1.0,
            frequency_mhz=2400.0,
            bandwidth_hz=20e6,
        )


def test_cli_ber_and_linkbudget() -> None:
    runner = CliRunner()
    res_ber = runner.invoke(
        app,
        [
            "ber",
            "--scheme",
            "BPSK",
            "--eb-n0-start",
            "0",
            "--eb-n0-stop",
            "2",
            "--eb-n0-step",
            "2",
            "--max-bits",
            "10000",
        ],
    )
    assert res_ber.exit_code == 0
    assert "Sim BER" in res_ber.stdout

    res_lb = runner.invoke(app, ["linkbudget"])
    assert res_lb.exit_code == 0
    assert "Link Margin:" in res_lb.stdout


def test_cli_report_generates_figures(tmp_path) -> None:
    runner = CliRunner()
    res = runner.invoke(
        app,
        ["report", "--out-dir", str(tmp_path), "--max-bits", "5000"],
    )
    assert res.exit_code == 0
    assert (tmp_path / "ber_vs_ebn0.png").exists()
    assert (tmp_path / "shannon_capacity.png").exists()
    assert (tmp_path / "link_budget_margin.png").exists()
