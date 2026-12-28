"""Figure generation for BER vs Eb/N0, Shannon capacity, and link budget."""

from __future__ import annotations

from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from wls.channels import ChannelType
from wls.engine import simulate_ber_curve
from wls.link_budget import LinkBudgetInput, compute_link_budget
from wls.modulation import ModulationScheme
from wls.theory import shannon_capacity_bps, theoretical_ber


def generate_all_figures(
    out_dir: Path = Path("docs/figures"),
    max_bits: int = 500_000,
) -> list[Path]:
    """Generate BER vs Eb/N0, Shannon capacity, and link-budget PNG figures."""
    out_dir.mkdir(parents=True, exist_ok=True)
    generated: list[Path] = []

    # 1. BER vs Eb/N0 (AWGN & Rayleigh)
    fig, ax = plt.subplots(figsize=(8, 5), dpi=130)
    curves = [
        (ModulationScheme.BPSK, ChannelType.AWGN, np.arange(0, 11, 1), "tab:blue", "o"),
        (ModulationScheme.QPSK, ChannelType.AWGN, np.arange(0, 11, 1), "tab:cyan", "s"),
        (ModulationScheme.QAM16, ChannelType.AWGN, np.arange(0, 15, 1), "tab:orange", "^"),
        (ModulationScheme.QAM64, ChannelType.AWGN, np.arange(0, 19, 1), "tab:red", "d"),
        (ModulationScheme.BPSK, ChannelType.RAYLEIGH, np.arange(0, 15, 1), "tab:purple", "x"),
    ]
    for scheme, channel, grid, color, marker in curves:
        sim = simulate_ber_curve(
            scheme=scheme,
            channel=channel,
            eb_n0_db_grid=grid,
            min_errors=100,
            max_bits=max_bits,
            seed=42,
        )
        eb = np.array([r.eb_n0_db for r in sim])
        ber = np.array([max(r.ber, 1e-7) for r in sim])
        th = np.asarray(theoretical_ber(grid, scheme=scheme, channel=channel), dtype=np.float64)
        label = f"{scheme.value} ({channel.value})"
        ax.semilogy(grid, th, color=color, linestyle="-", linewidth=1.5, label=f"{label} theory")
        ax.semilogy(
            eb,
            ber,
            color=color,
            linestyle="none",
            marker=marker,
            markersize=5,
            label=f"{label} sim",
        )

    ax.set_ylim(1e-6, 1.0)
    ax.set_xlabel("Eb/N0 [dB]")
    ax.set_ylabel("Bit Error Rate (BER)")
    ax.set_title("Simulated BER vs Closed-Form Theory (95% Wilson CI, Pure Simulation)")
    ax.grid(True, which="both", linestyle=":", alpha=0.6)
    ax.legend(fontsize=7, ncol=2)
    fig.tight_layout()
    ber_path = out_dir / "ber_vs_ebn0.png"
    fig.savefig(ber_path)
    plt.close(fig)
    generated.append(ber_path)

    # 2. Shannon capacity vs SNR for 20 MHz channel
    fig, ax = plt.subplots(figsize=(7, 4.5), dpi=130)
    snr_grid = np.linspace(-10.0, 30.0, 200)
    cap_mbps = np.asarray(shannon_capacity_bps(20e6, snr_grid)) / 1e6
    ax.plot(snr_grid, cap_mbps, color="tab:green", linewidth=2.0, label="B = 20 MHz")
    ax.set_xlabel("SNR [dB]")
    ax.set_ylabel("Shannon Capacity [Mbit/s]")
    ax.set_title("AWGN Shannon-Hartley Capacity (B = 20 MHz)")
    ax.grid(True, linestyle=":", alpha=0.6)
    ax.legend()
    fig.tight_layout()
    cap_path = out_dir / "shannon_capacity.png"
    fig.savefig(cap_path)
    plt.close(fig)
    generated.append(cap_path)

    # 3. Link-budget margin vs distance (2.4 GHz, 20 MHz, QPSK, 1e-5 BER)
    fig, ax = plt.subplots(figsize=(7, 4.5), dpi=130)
    distances = np.geomspace(0.1, 10.0, 40)
    margins = []
    for d_km in distances:
        res = compute_link_budget(
            LinkBudgetInput(
                tx_power_dbm=20.0,
                tx_gain_dbi=2.0,
                tx_cable_loss_db=1.0,
                distance_km=float(d_km),
                frequency_mhz=2400.0,
                rx_gain_dbi=2.0,
                rx_cable_loss_db=1.0,
                bandwidth_hz=20e6,
                noise_figure_db=6.0,
                target_ber=1e-5,
                scheme=ModulationScheme.QPSK,
                channel=ChannelType.AWGN,
            )
        )
        margins.append(res.link_margin_db)
    ax.semilogx(distances, margins, color="tab:blue", linewidth=2.0)
    ax.axhline(0.0, color="tab:red", linestyle="--", linewidth=1.2, label="0 dB Margin")
    ax.set_xlabel("Distance [km]")
    ax.set_ylabel("Link Margin [dB]")
    ax.set_title("Link Margin vs Distance (2.4 GHz, 20 dBm TX, QPSK BER=1e-5)")
    ax.grid(True, which="both", linestyle=":", alpha=0.6)
    ax.legend()
    fig.tight_layout()
    lb_path = out_dir / "link_budget_margin.png"
    fig.savefig(lb_path)
    plt.close(fig)
    generated.append(lb_path)

    return generated
