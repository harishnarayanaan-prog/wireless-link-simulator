"""Run the pre-registered Phase 1 verification protocol and print summary."""

from __future__ import annotations

import numpy as np

from wls.channels import ChannelType
from wls.engine import simulate_ber_curve
from wls.modulation import ModulationScheme
from wls.theory import theoretical_ber


def main() -> None:
    configs = [
        (ModulationScheme.BPSK, ChannelType.AWGN, np.arange(0, 15, 1)),
        (ModulationScheme.QPSK, ChannelType.AWGN, np.arange(0, 15, 1)),
        (ModulationScheme.BPSK, ChannelType.RAYLEIGH, np.arange(0, 15, 1)),
        (ModulationScheme.QAM16, ChannelType.AWGN, np.arange(0, 19, 1)),
        (ModulationScheme.QAM64, ChannelType.AWGN, np.arange(0, 23, 1)),
    ]

    total_points = 0
    covered_points = 0
    misses: list[str] = []

    print(
        "| Scheme | Channel | Eb/N0 (dB) | Bits | Errors | Sim BER | 95% Wilson CI | "
        "Theory BER | In CI |"
    )
    print("|---|---|---:|---:|---:|---:|---|---:|---|")

    for scheme, channel, grid in configs:
        results = simulate_ber_curve(
            scheme=scheme,
            channel=channel,
            eb_n0_db_grid=grid,
            min_errors=100,
            max_bits=20_000_000,
            batch_symbols=100_000,
            seed=42,
        )
        for r in results:
            th = float(theoretical_ber(r.eb_n0_db, scheme=scheme, channel=channel))
            in_ci = r.ber_ci_low <= th <= r.ber_ci_high
            total_points += 1
            if in_ci:
                covered_points += 1
            else:
                misses.append(
                    f"{scheme.value} {channel.value} @ {r.eb_n0_db:.0f} dB: "
                    f"sim={r.ber:.4e} [{r.ber_ci_low:.4e}, {r.ber_ci_high:.4e}], theory={th:.4e}"
                )
            print(
                f"| {scheme.value} | {channel.value} | {r.eb_n0_db:.0f} | "
                f"{r.total_bits} | {r.bit_errors} | {r.ber:.3e} | "
                f"[{r.ber_ci_low:.3e}, {r.ber_ci_high:.3e}] | {th:.3e} | "
                f"{'PASS' if in_ci else 'MISS'} |"
            )

    pct = 100.0 * covered_points / total_points
    print(
        f"\nSummary: {covered_points}/{total_points} ({pct:.1f}%) "
        "grid points have theory inside 95% Wilson CI."
    )
    if misses:
        print("Misses:")
        for m in misses:
            print(f"  - {m}")


if __name__ == "__main__":
    main()
