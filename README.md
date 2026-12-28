# Wireless Link Simulator (`wls`)

A Python library and CLI that simulates digital communication links, checks every result against closed-form theory with 95% Wilson confidence intervals, and computes RF link budgets.

> **Simulation Notice:** All results are pure numerical simulations (NumPy/SciPy, deterministic by seed). No over-the-air or hardware validation is claimed.

## Features
- **Modulation (`wls.modulation`):** Gray-coded BPSK, QPSK, 16-QAM, and 64-QAM with unit average symbol energy and vectorized hard-decision demapping.
- **Channels (`wls.channels`):** AWGN (from $E_b/N_0$ with documented $E_s/N_0$ and SNR conversions), flat Rayleigh, and flat Rician fading with coherent detection and perfect CSI.
- **Monte-Carlo Engine (`wls.engine`):** Seeded, memory-bounded batched simulation stopping at $\ge 100$ bit errors or `max_bits`, with 95% Wilson confidence intervals.
- **Closed-Form Theory (`wls.theory`):** Exact BPSK/QPSK AWGN and BPSK Rayleigh BER, square $M$-QAM Gray approximation, Shannon capacity, and numerical inversion (`brentq`).
- **RF Link Budget (`wls.link_budget`):** Pydantic v2 validated EIRP, FSPL, $k_B T B$ thermal noise floor, noise figure, SNR, required $E_b/N_0$, and link margin.
- **Extensions:** 64-FFT OFDM with cyclic prefix and LS pilot channel estimation (`wls.ofdm`), rate-1/2 $K=7$ `(171, 133)` Viterbi coding (`wls.coding`), and ZF/MMSE equalizers (`wls.equalizer`).
- **CLI:** `wls ber`, `wls linkbudget`, `wls report`.

## Headline Verification Result (Simulated)
- **42 / 45 (93.3%)** exact-formula grid points (`BPSK AWGN`, `QPSK AWGN`, `BPSK Rayleigh`, 0–14 dB, up to `2e7` bits/point) have closed-form theory inside the simulation's 95% Wilson CI.
- **76 / 87 (87.4%)** overall across all 5 curves including `16-QAM` (0–18 dB) and `64-QAM` (0–22 dB); 6 of the 11 misses are the expected systematic low-$E_b/N_0$ (0–5 dB) error of the nearest-neighbor 64-QAM approximation. See [docs/verification.md](docs/verification.md).

## Quickstart
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e ".[dev]"
pytest --cov=wls
wls ber --scheme QPSK --channel awgn --eb-n0-start 0 --eb-n0-stop 10 --eb-n0-step 2
wls linkbudget --tx-power-dbm 20 --distance-km 1.0 --frequency-mhz 2400
wls report
```

## Documentation
- [Theory & Formulas](docs/theory.md)
- [Verification Protocol & Results](docs/verification.md)
- [Architecture](docs/architecture.md)
- [Limitations](docs/limitations.md)
- [Verification Matrix](docs/verification_matrix.md)
