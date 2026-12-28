# Limitations and Scope

1. **Pure Numerical Simulation:** All BER, SER, OFDM, and coding results are generated offline in NumPy/SciPy. No over-the-air, RF frontend, or hardware-in-the-loop validation is performed.
2. **Perfect CSI Assumption (Single-Carrier Fading):** Flat Rayleigh and Rician simulations assume perfect channel state information ($h$) and ideal phase/timing synchronization at the receiver.
3. **Hard-Decision Demapping & Decoding:** Both the M-QAM demapper and the K=7 Viterbi decoder operate on hard-decision bits rather than soft LLRs (~2 dB soft-decision gain is not included).
4. **M-QAM Theory Formula:** `ber_mqam_awgn_approx` uses the standard nearest-neighbor Gray approximation, which overestimates/deviates slightly at very low $E_b/N_0$ where non-adjacent symbol errors occur.
5. **Link Budget Scope:** Uses free-space path loss (FSPL) without terrain, clutter, atmospheric absorption, or rain-fade models (though `misc_loss_db` allows adding an external fade margin).

## Future / Optional Receive-Only SDR Note
If extending to real-world captures in the future, only **receive-only** SDR workflows (e.g., RTL-SDR / GNU Radio capturing ISM or broadcast beacons) should be used; never transmit on any RF band without the proper licence and band-specific filtering.
