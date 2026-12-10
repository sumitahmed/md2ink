# Discrete-Time Signals & LTI Systems:-

**Q1. What is an LTI system and how is its transfer function defined?**

A discrete-time system is Linear Time-Invariant (**LTI**) when it satisfies two properties: **Linearity** ($a x_1[n] + b x_2[n] \rightarrow a y_1[n] + b y_2[n]$) and **Time-Invariance**, where shifting the input shifts the output identically. Its output equals the convolution with impulse response $h[n]$:

$$y[n] = \sum_{k=-\infty}^{\infty} h[k] \, x[n - k]$$

- **Frequency & Delay:** Delaying a sequence by one sample scales its Z-transform by $z^{-1}$. On the unit circle ($z = e^{j\theta}$ with $\theta = 2\pi f$), this introduces a linear phase shift.
- **Transfer Function:** Applying the bilateral Z-transform converts convolution into $Y(z) = H(z)X(z)$, where:

$$H(z) = \frac{Y(z)}{X(z)} = \sum_{n=-\infty}^{\infty} h[n] \, z^{-n}$$

| Property | Condition | Stability Impact |
| --- | --- | --- |
| Causal | $h[n] = 0$ for $n < 0$ | ROC is $|z| > r_{max}$ |
| BIBO Stable | $\sum \|h[n]\| < \infty$ | ROC includes $|z| = 1$ |

**Q2. Outline the stages of a basic digital filtering chain.**

An analog signal is sampled into discrete values, processed numerically via $H(z)$, and reconstructed smoothly:

- **Sampler & ADC:** Samples and quantizes continuous $x(t)$ into $x[n]$.
- **DSP Core:** Evaluates the difference equation for $H(z)$ on digital registers.
- **DAC & Filter:** Reconstructs $y[n]$ back into analog $y(t)$ with $r_{max} < 1$.

[DIAGRAM: BLOCKS: x(t) -> [Sampler & / ADC] -> x[n] -> [DSP Core / H(z)] -> y[n] -> [DAC & / Filter] -> y(t) | Fig: Discrete-time LTI processing chain with transfer function H(z).]
