# Digital Communication Theory & Formulas

All models in `wls` are implemented in complex baseband with normalized unit average symbol energy $E_s = 1$.

## 1. $E_b/N_0$, $E_s/N_0$, and SNR Conversions

For a modulation scheme carrying $k = \log_2 M$ bits per symbol, FEC code rate $r \in (0, 1]$ ($r = 1$ uncoded), and oversampling factor $N_{\text{os}} \ge 1$ samples per symbol:

$$
\frac{E_s}{N_0}\;[\text{dB}] = \frac{E_b}{N_0}\;[\text{dB}] + 10 \log_{10}(k \cdot r)
$$

$$
\text{SNR}_{\text{sample}}\;[\text{dB}] = \frac{E_b}{N_0}\;[\text{dB}] + 10 \log_{10}(k \cdot r) - 10 \log_{10}(N_{\text{os}})
$$

With $E_s = 1$, complex circularly symmetric AWGN variance per sample is $N_0 = 10^{-\text{SNR}_{\text{sample}}[\text{dB}]/10}$, split equally across I and Q ($\sigma^2_I = \sigma^2_Q = N_0 / 2$).

- **Assumptions:** Ideal matched filtering, rectangular pulse shaping, flat noise PSD $N_0$.
- **Validity:** All $E_b/N_0 \in \mathbb{R}$, $k \ge 1$, $N_{\text{os}} \ge 1$.

## 2. Closed-Form Bit Error Rate (BER)

### BPSK and QPSK in AWGN (Exact)
$$
P_b = Q\left(\sqrt{2 \frac{E_b}{N_0}}\right), \qquad Q(x) = \frac{1}{2}\operatorname{erfc}\left(\frac{x}{\sqrt{2}}\right)
$$
- **Assumptions:** Coherent detection, Gray-coded QPSK (orthogonal I/Q BPSK channels), AWGN.
- **Validity:** Exact for all $E_b/N_0$.

### BPSK in Flat Rayleigh Fading (Exact)
$$
P_b = \frac{1}{2}\left(1 - \sqrt{\frac{\gamma_b}{1 + \gamma_b}}\right), \qquad \gamma_b = \frac{E_b}{N_0}
$$
- **Assumptions:** Flat Rayleigh fading $h \sim \mathcal{CN}(0, 1)$ with $\mathbb{E}[|h|^2] = 1$, perfect channel state information (CSI) at the receiver, coherent detection.
- **Validity:** Exact for all $\gamma_b > 0$.

### BPSK in Flat Rician Fading (Exact Numerical Integral)
For flat Rician fading with Rice factor $K = 10^{K_{\text{dB}}/10}$ and normalized power $\mathbb{E}[|h|^2] = 1$, the instantaneous bit SNR $\gamma = |h|^2 \bar{\gamma}_b$ follows a non-central $\chi^2$ density (equivalently, envelope $r = |h| \ge 0$ follows a Rician PDF):
$$
f_R(r) = 2(K + 1) r \exp\left(-K - (K + 1)r^2\right) I_0\left(2r\sqrt{K(K+1)}\right), \qquad r \ge 0
$$
$$
P_b = \int_0^\infty Q\left(\sqrt{2\bar{\gamma}_b}\, r\right) f_R(r)\, dr
$$
- **Assumptions:** Flat Rician fading, perfect CSI, coherent detection. At $K = 0$, $f_R(r)$ reduces to Rayleigh and $P_b$ equals the closed-form Rayleigh BER. As $K \to \infty$, $f_R(r) \to \delta(r - 1)$ and $P_b$ approaches AWGN.

### Square $M$-QAM with Gray Mapping in AWGN (Exact & Approximation)
Because Gray-coded square $M$-QAM ($M = 2^k$, $k = 2m$) decomposes into two independent $\sqrt{M}$-PAM channels on I and Q with $m = k/2$ bits per dimension and minimum half-distance $d = \sqrt{\frac{3k}{2(M-1)} E_b}$, the **exact** BER (Cho & Yoon, 2002) is the average over all $m$ bit positions:
$$
P_b = \frac{1}{m}\sum_{j=1}^{m} P_b(j), \qquad P_b(j) = \frac{1}{\sqrt{M}} \sum_{i=0}^{(1 - 2^{-j})\sqrt{M} - 1} (-1)^{\lfloor i \cdot 2^{j-1} / \sqrt{M} \rfloor} \left(2^{j-1} - \left\lfloor \frac{i \cdot 2^{j-1}}{\sqrt{M}} + \frac{1}{2} \right\rfloor\right) \cdot 2 Q\left((2i + 1)\sqrt{\frac{3k}{M - 1}\frac{E_b}{N_0}}\right)
$$
- **Assumptions:** Coherent detection, perfect carrier/symbol sync, Gray-coded square $M$-QAM, AWGN, equiprobable symbols.
- **Validity:** Exact for all $E_b/N_0 \in \mathbb{R}$ and even $k \ge 2$.
- **Nearest-neighbor approximation (retained as `ber_mqam_awgn_approx`):**
$$
P_b \approx \frac{4}{k}\left(1 - \frac{1}{\sqrt{M}}\right) Q\left(\sqrt{\frac{3k}{M - 1} \frac{E_b}{N_0}}\right)
$$
  Accurate at high $E_b/N_0$, but underestimates BER at low $E_b/N_0$ (e.g., 0–5 dB for 64-QAM) where multi-bit and non-nearest-neighbor errors occur.

## 3. Shannon-Hartley Capacity

$$
C = B \log_2(1 + \text{SNR}_{\text{linear}}) \;[\text{bit/s}]
$$
- **Assumptions:** Real/complex bandlimited AWGN channel with bandwidth $B$ [Hz] and average power constraint.
- **Validity:** Upper bound on error-free information rate; does not account for finite blocklength or specific modulation constraints.

## 4. RF Link Budget

- $\text{EIRP}\;[\text{dBm}] = P_{\text{tx}}\;[\text{dBm}] + G_{\text{tx}}\;[\text{dBi}] - L_{\text{tx}}\;[\text{dB}]$
- $\text{FSPL}\;[\text{dB}] = 20\log_{10}(d_{\text{km}}) + 20\log_{10}(f_{\text{MHz}}) + 32.44$
- $P_{\text{rx}}\;[\text{dBm}] = \text{EIRP} - \text{FSPL} - L_{\text{misc}} + G_{\text{rx}} - L_{\text{rx}}$
- $N_{\text{thermal}}\;[\text{dBm}] = 10\log_{10}(k_B T B \cdot 1000)$, $k_B = 1.380649 \times 10^{-23}\;\text{J/K}$
- $N_{\text{total}}\;[\text{dBm}] = N_{\text{thermal}} + \text{NF}\;[\text{dB}]$
- $\text{SNR}\;[\text{dB}] = P_{\text{rx}} - N_{\text{total}}$
- $\frac{E_b}{N_0}\;[\text{dB}] = \text{SNR}\;[\text{dB}] + 10\log_{10}(B / R_b)$
- $\text{Margin}\;[\text{dB}] = (E_b/N_0)_{\text{rx}} - (E_b/N_0)_{\text{req}}$

## 5. OFDM Cyclic-Prefix and Pilot Overhead

For $N_{\text{fft}} = 64$, cyclic prefix $N_{\text{cp}} = 16$, and $N_{\text{pilots}} = 8$ ($N_{\text{data}} = 56$):
$$
\text{Overhead}\;[\text{dB}] = 10\log_{10}\left(\frac{N_{\text{fft}} + N_{\text{cp}}}{N_{\text{data}}}\right) \approx 1.55\;\text{dB}
$$
After subtracting this overhead from $E_b/N_0$, AWGN OFDM BER matches single-carrier theory.
