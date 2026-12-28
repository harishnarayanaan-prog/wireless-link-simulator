# Verification Matrix

| Component / Requirement | Verification Method | Test / Script | Status |
|---|---|---|---|
| Unit-energy constellations & Gray mapping | Unit tests + Hypothesis | `tests/test_modulation.py` | Unit-test verified |
| $E_b/N_0 \leftrightarrow E_s/N_0 \leftrightarrow \text{SNR}$ & AWGN variance | Unit tests | `tests/test_channels.py` | Unit-test verified |
| Wilson 95% CI & Q-function properties | Unit tests + Hypothesis | `tests/test_stats_theory.py` | Unit-test verified |
| Link budget FSPL, kTB noise floor, Pydantic validation | Unit tests | `tests/test_engine_and_lb.py` | Unit-test verified |
| Monte-Carlo BER/SER vs closed-form theory (90%+ CI coverage) | Pre-registered sweep (`2e7` max bits) | `scripts/run_verification.py` | Simulation verified |
| OFDM 64-FFT, CP, LS pilots, overhead correction | Unit tests | `tests/test_should.py` | Unit-test verified |
| Rate-1/2 K=7 Viterbi & ZF/MMSE equalizers | Unit tests | `tests/test_should.py` | Unit-test verified |
| CLI (`wls ber`, `wls linkbudget`, `wls report`) | `CliRunner` + live run | `tests/test_engine_and_lb.py` | Unit-test verified |
