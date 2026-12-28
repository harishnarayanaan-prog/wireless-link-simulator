# Architecture

`wls` is structured as a modular, pure-NumPy/SciPy simulation library with a Typer CLI.

```mermaid
flowchart LR
    CLI["wls CLI (cli.py)"] --> Engine["MC BER/SER Engine (engine.py)"]
    CLI --> LB["Link Budget (link_budget.py)"]
    CLI --> Plot["Figure Generator (plotting.py)"]

    Engine --> Mod["Modulation & Demapper (modulation.py)"]
    Engine --> Chan["AWGN / Rayleigh / Rician (channels.py)"]
    Engine --> Stats["Wilson 95% CI (stats.py)"]

    LB --> Theory["Closed-Form Theory & Inverse (theory.py)"]
    Plot --> Engine
    Plot --> Theory
    Plot --> LB

    OFDM["OFDM + LS Pilots (ofdm.py)"] --> Mod
    OFDM --> Chan
    Coding["Conv K=7 + Viterbi (coding.py)"] --> Mod
    Eq["ZF / MMSE Equalizer (equalizer.py)"] --> OFDM
```

## Module Responsibilities
- `modulation.py`: Gray-coded BPSK, QPSK, 16-QAM, 64-QAM mapping and $O(N)$ hard-decision demapping.
- `channels.py`: $E_b/N_0 \leftrightarrow E_s/N_0 \leftrightarrow \text{SNR}$ conversions, AWGN, flat Rayleigh, and flat Rician fading.
- `stats.py`: Wilson score confidence intervals for binomial proportions.
- `theory.py`: Closed-form BER formulas, Shannon capacity, and numerical inversion (`brentq`).
- `engine.py`: Seeded, memory-bounded batched Monte-Carlo simulation loop.
- `link_budget.py`: Pydantic v2 validated RF link budget calculator.
- `ofdm.py`, `coding.py`, `equalizer.py`: Optional/SHOULD baseband extensions (64-FFT OFDM, K=7 Viterbi, ZF/MMSE).
- `cli.py` & `plotting.py`: User-facing CLI and figure regeneration.
