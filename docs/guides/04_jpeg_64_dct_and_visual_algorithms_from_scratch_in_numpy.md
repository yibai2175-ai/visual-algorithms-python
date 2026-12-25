---
title: "JPEG 64-Wave 2D DCT, PRNG Spectral Artifacts, and 180-Degree Shutter Motion Blur from Scratch in NumPy"
description: "An interactive first-principles teardown of three classic visual algorithms in pure NumPy: 8x8 orthonormal 2D DCT basis synthesis, Marsaglia LCG hyperplane defects via 2D FFT, and 180-degree rotary shutter motion blur vs stroboscopic aliasing."
tags: python, numpy, algorithms, graphics
---

# JPEG 64-Wave 2D DCT, PRNG Spectral Artifacts, and 180-Degree Shutter Motion Blur from Scratch in NumPy

Most programmers treat JPEG compression, random number generators, and camera motion blur as opaque library calls (`cv2`, `PIL`, or shader presets). Yet each rests on a remarkably clean matrix or integral identity that takes fewer than 30 lines of **NumPy** to derive and visualize from scratch.

In this teardown, we dissect three foundational visual algorithms—and show you how to verify their mathematical invariants numerically in pure Python:

1. **8×8 Orthonormal 2D DCT Basis Wave Synthesis:** How 64 weighted cosine standing waves reconstruct images via zig-zag frequency accumulation, and why 16 coefficients often capture >99% of signal energy.
2. **PRNG Spectral Artifacts (`RANDU` / LCG vs. `PCG64`):** How flawed Linear Congruential Generators collapse onto deterministic Marsaglia hyperplanes and spike 2D FFT power spectra.
3. **180° Rotary Shutter Motion Blur vs. Stroboscopic Aliasing:** Why instantaneous 0° sampling freezes spinning wheels (the wagon-wheel illusion) while a 180° cinema shutter acts as a physical $\operatorname{sinc}$ low-pass filter.

You can interact with the **8×8 2D Cosine Basis Explorer** directly in your browser at **[`/lab`](https://actionbridge-mcp-hf3mflzhvq-de.a.run.app/lab)**, preview 1080p renders on **[`/showcase`](https://actionbridge-mcp-hf3mflzhvq-de.a.run.app/showcase)**, and explore our open-source algorithms repo at **[`yibai2175-ai/visual-algorithms-python`](https://github.com/yibai2175-ai/visual-algorithms-python)**.

---

## 1. 8×8 Orthonormal 2D DCT Basis Wave Synthesis

JPEG does not compress pixels directly. It divides an image into $8 \times 8$ blocks and projects each block $X \in \mathbb{R}^{8 \times 8}$ onto 64 orthonormal 2D cosine basis functions (the Type-II Discrete Cosine Transform):

$$
C_{u, x} = \alpha(u) \cos\!\left(\frac{\pi (2x + 1) u}{16}\right), \qquad \alpha(u) = \begin{cases} \sqrt{\frac{1}{8}} & u = 0 \\ \sqrt{\frac{2}{8}} & u > 0 \end{cases}
$$

Because $C$ is strictly orthogonal ($C C^T = I_8$), the forward 2D transform and inverse reconstruction reduce to two clean matrix products:

$$
F = C X C^T, \qquad \hat{X}_k = C^T F_k C = \sum_{(u,v) \in \text{zigzag}(k)} F_{u,v} \left( C_u^T \otimes C_v \right)
$$

Sorting coefficients along JPEG's **zig-zag diagonal order** traverses from low-frequency smooth gradients $(0,0)$ up to high-frequency checkerboards $(7,7)$:

```text
(0,0) -> (0,1) -> (1,0) -> (2,0) -> (1,1) -> (0,2) -> (0,3) -> (1,2) ... -> (7,7)
  DC      horz     vert    diag     cross   ...                           Nyquist
```

By Parseval's identity, total energy $\|X\|_F^2 = \|F\|_F^2$ is conserved. Measuring cumulative energy $\sum_{i=1}^k F_i^2 / \|F\|_F^2$ alongside Peak Signal-to-Noise Ratio ($\text{PSNR} = 10 \log_{10}(255^2 / \text{MSE})$) shows exactly why JPEG discards high-frequency waves cleanly: on a smooth Gaussian-modulated cosine block, just **16 of 64 waves** retain **99.74%** of total energy (**32.27 dB** PSNR), and **32 waves** reach **100.00%** (**49.98 dB** PSNR).

---

## 2. Exposing PRNG Lattice Defects with Marsaglia Planes & 2D FFT

A pseudorandom generator can pass basic mean/variance tests and still destroy Monte Carlo rendering, procedural textures, or cryptographic sampling.

Consider IBM's infamous 1960s **RANDU** Linear Congruential Generator:

$$
x_{n+1} = (65539 \, x_n) \bmod 2^{31}
$$

Because $65539 = 2^{16} + 3$, expanding $(x_{n+2} - 6 x_{n+1} + 9 x_n)$ reveals a hidden algebraic identity:

$$
x_{n+2} - 6x_{n+1} + 9x_n = (2^{16} + 3)^2 x_n - 6(2^{16} + 3) x_n + 9x_n = 2^{32} x_n \equiv 0 \pmod{2^{31}}
$$

Every consecutive 3-tuple $(u_n, u_{n+1}, u_{n+2})$ lies strictly on **just 15 parallel Marsaglia hyperplanes** inside the unit cube! Similarly, wrapping a short-modulus LCG onto a $128 \times 128$ 2D texture produces stark periodic lattice streaks whose 2D FFT peak-to-median power ratio explodes to **$> 10^{17}$**, compared to **$\approx 13.3$** for NumPy's `PCG64` (`np.random.default_rng`).

---

## 3. 180° Rotary Shutter Motion Blur vs. Stroboscopic Aliasing

Why do spinning car rims look frozen or backward in crisp daylight footage, yet blur smoothly in cinema at 24 fps?

An ideal $0^\circ$ shutter captures an instantaneous snapshot $I(x, y, t_0)$. If a 6-spoke wheel rotates at $\omega = 4\text{ rev/s}$ under a $24\text{ fps}$ camera, each frame advances by $\frac{4}{24} \times 6 = 1.0$ full spoke pitch—so the wheel appears completely **stationary** (stroboscopic aliasing).

A physical cinema camera uses a **180° rotary shutter**, integrating light continuously over half the frame period ($T_{\exp} = \frac{1}{2\,\text{fps}}$):

$$
I_{180^\circ}(\theta) = \frac{1}{T_{\exp}} \int_{t_0}^{t_0 + T_{\exp}} \cos\!\big(N (\theta - \omega t)\big)\,\mathrm{d}t = \operatorname{sinc}(f_{\text{spoke}} T_{\exp}) \cos\!\Big(N\big(\theta - \omega (t_0 + T_{\exp}/2)\big)\Big)
$$

At the exact stroboscopic freeze frequency ($f_{\text{spoke}} = 24\text{ Hz}$ and $T_{\exp} = \frac{1}{48}\text{ s}$), the product $f_{\text{spoke}} T_{\exp} = 0.5$, so the 180° shutter naturally attenuates the aliased harmonic by $|\operatorname{sinc}(0.5)| = \frac{2}{\pi} \approx 0.6366$.

---

## Complete Runnable NumPy Verification Script

Copy the following script as `visual_algorithms_teardown.py` and run `python3 visual_algorithms_teardown.py` (requires only `numpy`):

```python
# visual_algorithms_teardown.py
import numpy as np

# 1. Orthonormal 8x8 2D DCT Basis & Zig-Zag Reconstruction
def dct2_matrix(n: int = 8) -> np.ndarray:
    u = np.arange(n)[:, None]
    x = np.arange(n)[None, :]
    alpha = np.where(u == 0, np.sqrt(1.0 / n), np.sqrt(2.0 / n))
    return alpha * np.cos(np.pi * (2.0 * x + 1.0) * u / (2.0 * n))

def zigzag_indices(n: int = 8):
    diags = [[] for _ in range(2 * n - 1)]
    for r in range(n):
        for c in range(n):
            diags[r + c].append((r, c))
    order = []
    for idx, d in enumerate(diags):
        order.extend(d[::-1] if idx % 2 == 0 else d)
    return order

def verify_dct() -> None:
    C = dct2_matrix(8)
    ortho_err = float(np.max(np.abs(C @ C.T - np.eye(8))))
    assert ortho_err < 1e-13

    yy, xx = np.mgrid[0:8, 0:8]
    target = 128.0 + 90.0 * np.exp(-((xx - 3.2) ** 2 + (yy - 3.5) ** 2) / 5.0) * np.cos(0.9 * xx)
    F = C @ target @ C.T
    total_energy = float(np.sum(F ** 2))
    zz = zigzag_indices(8)

    summary = {}
    for k in (4, 16, 32, 64):
        F_k = np.zeros_like(F)
        for r, c in zz[:k]:
            F_k[r, c] = F[r, c]
        recon = C.T @ F_k @ C
        mse = float(np.mean((target - recon) ** 2))
        psnr = float("inf") if mse < 1e-20 else float(round(10.0 * np.log10((255.0 ** 2) / mse), 2))
        energy_pct = round(100.0 * float(np.sum(F_k ** 2)) / total_energy, 2)
        summary[k] = (energy_pct, psnr)

    assert summary[64][0] == 100.0 and summary[16][0] > 90.0
    print(f"[PASS] 2D DCT ortho_err={ortho_err:.2e} | (energy%, PSNR dB)={summary}")

# 2. PRNG Spectral Artifacts: RANDU Hyperplanes & 2D FFT Peak Ratio
def randu_samples(n: int, seed: int = 1) -> np.ndarray:
    x = seed
    out = np.empty(n, dtype=np.float64)
    mod = 1 << 31
    for i in range(n):
        x = (65539 * x) % mod
        out[i] = x / mod
    return out

def verify_prng_fft() -> None:
    N = 128
    u = randu_samples(N * N, seed=1)
    plane_res = float(np.max(np.abs((9.0 * u[:-2] - 6.0 * u[1:-1] + u[2:]) - np.round(9.0 * u[:-2] - 6.0 * u[1:-1] + u[2:]))))
    assert plane_res < 1e-7

    x = 7
    bad_tile = np.empty(N * N, dtype=np.float64)
    for i in range(N * N):
        x = (57 * x + 1) % 256
        bad_tile[i] = x / 256.0
    bad_2d = bad_tile.reshape(N, N)
    pcg_2d = np.random.default_rng(42).random((N, N))

    def fft_peak_to_median(img: np.ndarray) -> float:
        spec = np.abs(np.fft.fftshift(np.fft.fft2(img - img.mean()))) ** 2
        return float(np.max(spec) / (np.median(spec) + 1e-12))

    bad_ratio = fft_peak_to_median(bad_2d)
    pcg_ratio = fft_peak_to_median(pcg_2d)
    assert bad_ratio > pcg_ratio * 20.0
    print(f"[PASS] RANDU hyperplane residual={plane_res:.1e} | 2D FFT peak/median: LCG={bad_ratio:.2e} vs PCG64={pcg_ratio:.1f}")

# 3. 180-Degree Rotary Shutter Temporal Integration vs 0-Degree Strobe
def verify_shutter_blur() -> None:
    fps = 24.0
    n_spokes = 6
    theta = np.linspace(0.0, 2.0 * np.pi, 720, endpoint=False)
    omega = 2.0 * np.pi * 4.0  # 4 rev/s -> exact 24 Hz spoke freeze at 24 fps
    t0 = 0.0

    def wheel(t: float) -> np.ndarray:
        return np.cos(n_spokes * (theta - omega * t))

    strobe = wheel(t0)
    t_sub = np.linspace(t0, t0 + 0.5 / fps, 64, endpoint=False)
    shutter_180 = np.mean([wheel(ts) for ts in t_sub], axis=0)

    ratio = float(np.max(np.abs(shutter_180)) / np.max(np.abs(strobe)))
    analytic = 2.0 / np.pi
    assert abs(ratio - analytic) < 0.02
    print(f"[PASS] 180-deg shutter temporal sinc attenuation={ratio:.4f} (analytic 2/pi={analytic:.4f})")

if __name__ == "__main__":
    verify_dct()
    verify_prng_fft()
    verify_shutter_blur()
```

Running it produces:

```text
[PASS] 2D DCT ortho_err=1.41e-15 | (energy%, PSNR dB)={4: (96.89, 21.46), 16: (99.74, 32.27), 32: (100.0, 49.98), 64: (100.0, inf)}
[PASS] RANDU hyperplane residual=0.0e+00 | 2D FFT peak/median: LCG=6.24e+17 vs PCG64=13.3
[PASS] 180-deg shutter temporal sinc attenuation=0.6365 (analytic 2/pi=0.6366)
```

---

## Explore Live in Browser & Grab the Visual Algorithms Kit

- **Interactive 8×8 DCT Basis Wave Explorer:** Scrub $k = 1 \to 64$ cosine basis waves live on an HTML5 canvas (with Dark Cinema ↔ Paper toggle and free PNG export) in the **[24-Model Interactive Lab (`/lab?model=dct`)](https://actionbridge-mcp-hf3mflzhvq-de.a.run.app/lab?model=dct)** · [`#lab-featured-strip`](https://actionbridge-mcp-hf3mflzhvq-de.a.run.app/lab#lab-featured-strip).
- **Watch 1080p Broadcast Algorithm & Physics Reels:** **[Live Showcase (`/showcase`)](https://actionbridge-mcp-hf3mflzhvq-de.a.run.app/showcase)**.
- **Open-Source Visual Algorithms Repository:** **[`github.com/yibai2175-ai/visual-algorithms-python`](https://github.com/yibai2175-ai/visual-algorithms-python)**.
- **Pack 03 `v2.0` — Visual Algorithms & Motion Physics Python Kit ($14 with code `ALGO14`):** Full 1080p (`16:9` + `9:16`, Dark & Paper) source scripts covering 8×8 2D DCT wave synthesis, PRNG 2D FFT spectral comparison, 180° shutter temporal motion blur, Bloch quantum phasors, and 2.5D volumetric parallax on **[Gumroad (`nvhfdx`)](https://yibai4.gumroad.com/l/nvhfdx)**.
- **All-Access Bundle `v5.0` (Packs 01–06) (`341` entries / `338` files, `$135 → $45 w/ BUNDLE45`, reg. `$59`):** All-access suite across Packs 01–02 `v3.0`, Packs 03–05 `v2.0` & Pack 06 `v6.0` on **[Gumroad (`hrtmnw`)](https://yibai4.gumroad.com/l/hrtmnw)** and **[`/showcase`](https://actionbridge-mcp-hf3mflzhvq-de.a.run.app/showcase)** (order claim portal via `/claim`).

Questions or custom technical animation requests for your CS channel or course? Contact **Yibai Studio** at `yibai2175@gmail.com`.
