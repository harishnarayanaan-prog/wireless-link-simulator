"""Typer CLI for the Wireless Link Simulator."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated

import numpy as np
import typer

from wls.channels import ChannelType
from wls.engine import simulate_ber_curve
from wls.link_budget import LinkBudgetInput, compute_link_budget
from wls.modulation import ModulationScheme
from wls.theory import theoretical_ber

app = typer.Typer(
    name="wls",
    help="Digital communication link simulator and link-budget calculator.",
    no_args_is_help=True,
)


@app.command("ber")
def cmd_ber(
    scheme: Annotated[
        ModulationScheme, typer.Option(help="Modulation scheme")
    ] = ModulationScheme.QPSK,
    channel: Annotated[ChannelType, typer.Option(help="Channel model")] = ChannelType.AWGN,
    eb_n0_start: Annotated[float, typer.Option(help="Start Eb/N0 [dB]")] = 0.0,
    eb_n0_stop: Annotated[float, typer.Option(help="Stop Eb/N0 [dB]")] = 10.0,
    eb_n0_step: Annotated[float, typer.Option(help="Step Eb/N0 [dB]")] = 2.0,
    min_errors: Annotated[int, typer.Option(help="Minimum bit errors per point")] = 100,
    max_bits: Annotated[int, typer.Option(help="Maximum simulated bits per point")] = 1_000_000,
    seed: Annotated[int, typer.Option(help="Random seed")] = 42,
    rician_k_db: Annotated[float, typer.Option(help="Rician K-factor [dB]")] = 0.0,
) -> None:
    """Run Monte-Carlo BER/SER simulation across an Eb/N0 grid."""
    if eb_n0_step <= 0.0:
        typer.echo("eb_n0_step must be positive", err=True)
        raise typer.Exit(code=2)
    grid = np.arange(eb_n0_start, eb_n0_stop + 1e-9, eb_n0_step)
    results = simulate_ber_curve(
        scheme=scheme,
        channel=channel,
        eb_n0_db_grid=grid,
        min_errors=min_errors,
        max_bits=max_bits,
        seed=seed,
        rician_k_db=rician_k_db,
    )
    typer.echo(
        f"{'Eb/N0(dB)':>9}  {'Bits':>10}  {'Errors':>8}  "
        f"{'Sim BER':>11}  {'95% Wilson CI':>23}  {'Theory BER':>11}"
    )
    for res in results:
        try:
            th = float(theoretical_ber(res.eb_n0_db, scheme=scheme, channel=channel))
            th_str = f"{th:.3e}"
        except ValueError:
            th_str = "N/A"
        ci_str = f"[{res.ber_ci_low:.3e}, {res.ber_ci_high:.3e}]"
        typer.echo(
            f"{res.eb_n0_db:9.2f}  {res.total_bits:10d}  {res.bit_errors:8d}  "
            f"{res.ber:11.3e}  {ci_str:>23}  {th_str:>11}"
        )


@app.command("linkbudget")
def cmd_linkbudget(
    tx_power_dbm: Annotated[float, typer.Option(help="TX power [dBm]")] = 20.0,
    tx_gain_dbi: Annotated[float, typer.Option(help="TX antenna gain [dBi]")] = 2.0,
    tx_cable_loss_db: Annotated[float, typer.Option(help="TX cable loss [dB]")] = 1.0,
    distance_km: Annotated[float, typer.Option(help="Distance [km]")] = 1.0,
    frequency_mhz: Annotated[float, typer.Option(help="Carrier frequency [MHz]")] = 2400.0,
    misc_loss_db: Annotated[float, typer.Option(help="Misc path/fade loss [dB]")] = 0.0,
    rx_gain_dbi: Annotated[float, typer.Option(help="RX antenna gain [dBi]")] = 2.0,
    rx_cable_loss_db: Annotated[float, typer.Option(help="RX cable loss [dB]")] = 1.0,
    bandwidth_hz: Annotated[float, typer.Option(help="Bandwidth [Hz]")] = 20_000_000.0,
    temperature_k: Annotated[float, typer.Option(help="Noise temperature [K]")] = 290.0,
    noise_figure_db: Annotated[float, typer.Option(help="RX noise figure [dB]")] = 6.0,
    target_ber: Annotated[float, typer.Option(help="Target BER")] = 1e-5,
    scheme: Annotated[
        ModulationScheme, typer.Option(help="Modulation scheme")
    ] = ModulationScheme.QPSK,
    channel: Annotated[ChannelType, typer.Option(help="Channel model")] = ChannelType.AWGN,
) -> None:
    """Compute an RF link budget and link margin."""
    inp = LinkBudgetInput(
        tx_power_dbm=tx_power_dbm,
        tx_gain_dbi=tx_gain_dbi,
        tx_cable_loss_db=tx_cable_loss_db,
        distance_km=distance_km,
        frequency_mhz=frequency_mhz,
        misc_loss_db=misc_loss_db,
        rx_gain_dbi=rx_gain_dbi,
        rx_cable_loss_db=rx_cable_loss_db,
        bandwidth_hz=bandwidth_hz,
        temperature_k=temperature_k,
        noise_figure_db=noise_figure_db,
        target_ber=target_ber,
        scheme=scheme,
        channel=channel,
    )
    out = compute_link_budget(inp)
    typer.echo(f"EIRP:               {out.eirp_dbm:.2f} dBm")
    typer.echo(f"FSPL:               {out.fspl_db:.2f} dB")
    typer.echo(f"RX Power:           {out.rx_power_dbm:.2f} dBm")
    typer.echo(f"Thermal Noise (kTB):{out.thermal_noise_dbm:.2f} dBm")
    typer.echo(f"Total Noise Power:  {out.noise_power_dbm:.2f} dBm")
    typer.echo(f"SNR:                {out.snr_db:.2f} dB")
    typer.echo(f"Received Eb/N0:     {out.received_eb_n0_db:.2f} dB")
    typer.echo(f"Required Eb/N0:     {out.required_eb_n0_db:.2f} dB")
    typer.echo(f"Link Margin:        {out.link_margin_db:.2f} dB")


@app.command("report")
def cmd_report(
    out_dir: Annotated[
        Path, typer.Option(help="Output directory for figures")
    ] = Path("docs/figures"),
    max_bits: Annotated[int, typer.Option(help="Max bits per Eb/N0 point")] = 500_000,
) -> None:
    """Regenerate simulation figures under docs/figures."""
    from wls.plotting import generate_all_figures

    paths = generate_all_figures(out_dir=out_dir, max_bits=max_bits)
    for path in paths:
        typer.echo(f"Generated {path}")
