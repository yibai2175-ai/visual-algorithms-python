# Visual Algorithms & Quantum Wave Python

[![CI](https://github.com/yibai2175-ai/visual-algorithms-python/actions/workflows/ci.yml/badge.svg)](https://github.com/yibai2175-ai/visual-algorithms-python/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

Pure-Python **signal processing**, **computer graphics**, **PRNG diagnostics**, **camera optics**, and **optimization** visualizers (`NumPy`, `Matplotlib`, `Pillow`, `FFmpeg`) — **zero SciPy, zero TeXLive, zero Manim required**.

- **Interactive 24-Model Browser Lab (`/lab v6.5`):** [actionbridge-mcp-hf3mflzhvq-de.a.run.app/lab#lab-featured-strip](https://actionbridge-mcp-hf3mflzhvq-de.a.run.app/lab#lab-featured-strip) *(60fps Canvas, `#lab-featured-strip` & `?model=` permalinks, Dark Cinema / Lecture Paper toggle, one-click LaTeX equation copy, 1080p PNG/WebM export)*
- **30/30 EN/JP Free Browser Tools (`60` localized pages, `135` sitemap routes, `60/60` reciprocal `hreflang`):** [EN `/tools/`](https://yibai2175-ai.github.io/tools/) · [&#26085;&#26412;&#35486; `/jp/tools/`](https://yibai2175-ai.github.io/jp/tools/)
- **Live MCP Playground (`actionbridge-mcp` — live Cloud Run `actionbridge-mcp-00077-zzk` at `ec59d9c`: `608/608`, `53` suites; GitHub `main` `624a175`: `632/632`, `55` suites, CI `51841799372`):** `22` live read-only `/mcp` tools, `44` presets, `5,883` tok / `95/100 PASS` — [Dogfood Audit (`?tool=audit_mcp_token_budget&preset=dogfood`)](https://actionbridge-mcp-hf3mflzhvq-de.a.run.app/playground?tool=audit_mcp_token_budget&preset=dogfood) · [Glama MCP Connector (`TDQS 4.2/5.0`)](https://glama.ai/mcp/connectors/io.github.yibai2175-ai/actionbridge-mcp)
- **1080p Video Showcase:** [actionbridge-mcp-hf3mflzhvq-de.a.run.app/showcase](https://actionbridge-mcp-hf3mflzhvq-de.a.run.app/showcase)
- **Self-Serve Order Claim Portal:** [actionbridge-mcp-hf3mflzhvq-de.a.run.app/claim](https://actionbridge-mcp-hf3mflzhvq-de.a.run.app/claim)
- **Ecosystem:** **`stem-animation-qa-cli@ebbe3e4`** (CI `51859038538`, `46/46`) · **`24`-model `/lab v6.5`** · **`30/30` EN/JP tools (`60` pages)** · **`All-Access Bundle v6.5 (Packs 01–06)` (`$135 → $45 w/ BUNDLE45`, reg. `$59`)**

---

## Featured Demos

### 1. 8×8 2D DCT Cosine Wave Reconstruction (How JPEG Sees an Image Block)

![JPEG 64-Wave 2D DCT Preview](assets/jpeg_64_dct_preview.gif)

**Why it's visually cool:** JPEG doesn't store pixels directly — it splits an image into `8×8` patches and expresses each patch as a weighted sum of **64 tiny cosine standing waves** (flat average in the top-left corner, sharp checkerboards in the bottom-right). Walking those waves in JPEG's diagonal zig-zag order lets you literally watch a coarse blur sharpen into the exact block long before all 64 waves are added.

Because the Type-II DCT matrix is strictly orthonormal (`C @ C.T = I_8`, verified error `1.41e-15`), total signal energy is conserved (`Parseval rel_err = 0.00e+00`). On the synthetic block in [`examples/dct_8x8_wave_teaser.py`](examples/dct_8x8_wave_teaser.py):

- **`k = 1` wave (DC average):** `94.66%` total energy (`18.55 dB` PSNR)
- **`k = 16 / 64` waves:** `98.76%` total energy / `76.81%` AC energy (`24.90 dB` PSNR)
- **`k = 32 / 64` waves:** `99.71%` total energy / `94.51%` AC energy (`31.16 dB` PSNR)
- **`k = 64 / 64` waves:** `100.00%` exact reconstruction (`65.00 dB` display cap)

![8x8 DCT Basis Teaser Preview](assets/dct_8x8_wave_teaser_preview.png)

Try scrubbing `k = 1 → 64` directly in your browser at **[`/lab?model=dct`](https://actionbridge-mcp-hf3mflzhvq-de.a.run.app/lab?model=dct)**, or render it locally:

```bash
python3 -W error::RuntimeWarning examples/dct_8x8_wave_teaser.py --preview
python3 -W error::RuntimeWarning examples/dct_8x8_wave_teaser.py --format gif --fps 12
python3 -W error::RuntimeWarning examples/dct_8x8_wave_teaser.py --format mp4 --output dct_8x8_teaser.mp4
```

### 2. Spectral Randomness & RANDU Lattice Artifacts (Why Bad PRNGs Collapse onto 3D Planes)

![JPEG 64-Wave 2D DCT, PRNG Spectral Artifacts, and Motion Blur in NumPy](https://yibai2175-ai.github.io/assets/devto/fig_5306173.png)

**Why it's visually cool:** A pseudorandom number generator can look completely uniform in a 1D histogram and still hide severe geometric structure in higher dimensions. IBM's infamous 1960s **RANDU** generator uses `x_{n+1} = (65539 * x_n) mod 2^31`. Because `65539 = 2^16 + 3`, every consecutive triple satisfies:

```text
x_{n+2} - 6*x_{n+1} + 9*x_n = 2^32 * x_n == 0  (mod 2^31)
```

In plain English, plot `(u_n, u_{n+1}, u_{n+2})` in 3D and the "random" cloud collapses onto just **15 flat parallel planes** inside the unit cube. Rotate the camera to the right angle and the noise turns into razor-thin sheets. Wrapping a short-modulus LCG into a `128×128` 2D image shows the same defect in frequency space: its 2D FFT peak-to-median power ratio explodes to `6.24e+17`, compared to `13.3` for NumPy's `PCG64`.

Run this self-contained NumPy verification right from the repo root (zero extra packages):

```bash
python3 - <<'EOF'
import numpy as np

n, x, mod = 128 * 128, 1, 1 << 31
u = np.empty(n, dtype=np.float64)
for i in range(n):
    x = (65539 * x) % mod
    u[i] = x / mod
res = 9.0 * u[:-2] - 6.0 * u[1:-1] + u[2:]
planes = np.unique(np.round(res)).astype(int)
print(f"RANDU: max_plane_residual={np.max(np.abs(res - np.round(res))):.1e}, distinct_planes={len(planes)} -> {planes.tolist()}")

x = 7
bad = np.empty(n, dtype=np.float64)
for i in range(n):
    x = (57 * x + 1) % 256
    bad[i] = x / 256.0
fft_ratio = lambda img: float(np.max(s := np.abs(np.fft.fftshift(np.fft.fft2(img - img.mean()))) ** 2) / (np.median(s) + 1e-12))
print(f"2D FFT peak/median: LCG={fft_ratio(bad.reshape(128, 128)):.2e} vs PCG64={fft_ratio(np.random.default_rng(42).random((128, 128))):.1f}")
EOF
```

Expected verified output:

```text
RANDU: max_plane_residual=0.0e+00, distinct_planes=15 -> [-5, -4, -3, -2, -1, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9]
2D FFT peak/median: LCG=6.24e+17 vs PCG64=13.3
```

Read the full step-by-step derivation (including 180° shutter motion blur vs. stroboscopic aliasing): [`docs/guides/04_jpeg_64_dct_and_visual_algorithms_from_scratch_in_numpy.md`](docs/guides/04_jpeg_64_dct_and_visual_algorithms_from_scratch_in_numpy.md) · [Read on Dev.to](https://dev.to/yibai2175/jpeg-64-wave-2d-dct-prng-spectral-artifacts-and-180-degree-shutter-motion-blur-from-scratch-in-41om)

---

## Quickstart & Test Suite

```bash
git clone https://github.com/yibai2175-ai/visual-algorithms-python
cd visual-algorithms-python
pip install -r requirements.txt

# Verify all 25 deterministic algorithm, edge-case, metadata & repo-integrity tests (zero warnings)
MPLBACKEND=Agg python3 -W error -m unittest discover -s tests -v
```

---

## Four More MIT Pure-NumPy `1920×1080` Teasers

Every standalone script below uses only `NumPy` + `Matplotlib` (**zero SciPy, zero TeXLive**) and passes `python3 -W error::RuntimeWarning`.

### 3. [`examples/fourier_epicycles_dft.py`](examples/fourier_epicycles_dft.py) — Fourier Epicycles & Complex DFT

Uniformly arc-length-sampled closed 5-pointed star (`M = 256`, Parseval residual `2.20e-16`), progressive epicycle reconstructions at **`N = 1, 4, 12, 32`**, harmonic amplitude spectrum `|c_k|`, and RMS convergence curve. Live version: [`/lab?model=fourier_epicycles`](https://actionbridge-mcp-hf3mflzhvq-de.a.run.app/lab?model=fourier_epicycles).

![Fourier Epicycles DFT 1920x1080 Preview](previews/fourier_epicycles_dft_1920x1080.png)

### 4. [`examples/double_slit_wave_interference.py`](examples/double_slit_wave_interference.py) — Double-Slit Wave Interference

2D coherent Huygens-Fresnel wavefield (`lambda = 550 nm`, `d = 4.0 um`, `a = 1.0 um`, `L = 20.0 um`), screen intensity comparing **`V = 1.00`** vs. **`V = 0.25`** partial coherence, and stacked fringe bands. Live version: [`/lab?model=wave_interference`](https://actionbridge-mcp-hf3mflzhvq-de.a.run.app/lab?model=wave_interference).

![Double-Slit Wave Interference 1920x1080 Preview](previews/double_slit_wave_interference_1920x1080.png)

### 5. [`examples/04_thin_lens_bokeh_teaser.py`](examples/04_thin_lens_bokeh_teaser.py) — Thin-Lens Optics, 7-Blade Bokeh & DoF

Exact thin-lens equation (`1/f = 1/s_o + 1/s_i`), marginal ray tracing, pure-NumPy **7-blade polygonal iris PSF bokeh** with ACES filmic tone mapping, and Circle of Confusion curves from `f/1.4` to `f/11`.

![Thin-Lens Bokeh & DoF Preview](assets/thin_lens_bokeh_preview.png)

### 6. [`examples/05_neural_saddle_momentum_teaser.py`](examples/05_neural_saddle_momentum_teaser.py) — Neural Saddle Point Escape

Optimization contour `f(x, y) = x^2 - y^2 + 0.15(x^4 + y^4)` comparing **Vanilla SGD** (stalling along the saddle ridge), **Heavy-Ball Momentum**, and **Nesterov Accelerated Gradient (NAG)** escaping into the global minimum. Live version: [`/lab?model=saddle`](https://actionbridge-mcp-hf3mflzhvq-de.a.run.app/lab?model=saddle).

![Neural Saddle Point Escape Preview](assets/neural_saddle_momentum_preview.png)

```bash
# Render any of the 1920x1080 teasers cleanly (pass --output <path> to save elsewhere)
python3 -W error::RuntimeWarning examples/fourier_epicycles_dft.py --output fourier_epicycles.png
python3 -W error::RuntimeWarning examples/double_slit_wave_interference.py --output double_slit.png
python3 -W error::RuntimeWarning examples/04_thin_lens_bokeh_teaser.py --output thin_lens_bokeh.png
python3 -W error::RuntimeWarning examples/05_neural_saddle_momentum_teaser.py --output neural_saddle.png
```

---

## Live 24-Model `/lab v6.5`, Free Tools & Optional Production Kits

All examples above are MIT-licensed and free forever. If you want the full interactive lab, free browser calculators, or production `16:9` + `9:16` source suites:

| Resource | Details | Link |
| :--- | :--- | :--- |
| **Interactive Lab `/lab v6.5`** | 24 real-time 60fps browser models (`#lab-featured-strip` & `?model=` permalinks: DCT, Fourier, double-slit, Lorenz, Foucault Coriolis, D2Q9 Karman vortex, Ising, QHO, tunneling, Schwarzschild lensing), Dark Cinema / Lecture Paper toggle, one-click LaTeX equation copy & 1080p PNG/WebM export | **[Open `/lab#lab-featured-strip`](https://actionbridge-mcp-hf3mflzhvq-de.a.run.app/lab#lab-featured-strip)** |
| **`30/30` EN/JP Free Browser Tools & `/playground` (`actionbridge-mcp`)** | `60` localized pages (`135` sitemap routes, `60/60` reciprocal `hreflang`: Fresnel & QHO calculator, SymPy cheatsheet, LaTeX checkers, MCP config & middleware generators) + **`22` live read-only `/mcp` tools** (`44` presets, `5,883` tok / `95/100 PASS`) — live Cloud Run `actionbridge-mcp-00077-zzk` (`ec59d9c`: `608/608`, `53` suites) vs GitHub `main` `624a175` (`632/632`, `55` suites, CI `51841799372`) | **[EN `/tools/`](https://yibai2175-ai.github.io/tools/)** · **[&#26085;&#26412;&#35486;](https://yibai2175-ai.github.io/jp/tools/)** · **[Dogfood Audit](https://actionbridge-mcp-hf3mflzhvq-de.a.run.app/playground?tool=audit_mcp_token_budget&preset=dogfood)** · **[Glama MCP Connector (`TDQS 4.2/5.0`)](https://glama.ai/mcp/connectors/io.github.yibai2175-ai/actionbridge-mcp)** |
| **Free STEM & MCP Starter Pack (`$0+`)** | Verified Google Colab sampler, MIT teasers & quickstart (`$0+` PWYW) | **[Download Free](https://yibai4.gumroad.com/l/adsbb)** |
| **Pack 03 `v2.0` — Visual Algorithms Suite** | 7 standalone `16:9` + `9:16` scripts + Colab `.ipynb` covering **64-wave 2D DCT**, **RANDU vs. `Xoshiro256**` 2D FFT**, **180° shutter motion blur**, **Bloch phasors**, **2.5D parallax**, **7-blade bokeh PSF**, and **neural saddle escape** (`$19` / **`$14` w/ `ALGO14`**) | **[Get Pack 03 `v2.0`](https://yibai4.gumroad.com/l/nvhfdx)** |
| **Pack 04 `v2.0` — AP/IB/Olympiad Math & Physics Kit** | 6 Spring 2027 `.tex` workbooks, compiled PDFs, rubrics & Python sims (`$19` / **`$14` w/ `CALC14`**) | **[Get Pack 04 `v2.0`](https://yibai4.gumroad.com/l/evgdqu)** |
| **All-Access Bundle `v6.5` (Packs 01–06)** | Packs 01–06: STEM visual/SymPy/LaTeX/PPTX suites + Pack 06 `v6.0` MCP templates; promo codes: `BUNDLE45`, `MCP19`, `EARLY19`, `ALGO14`, `CALC14`, `DECK9` — **`$135 → $45 w/ BUNDLE45`** (`67% OFF`, reg. `$59`) | **[Get All-Access Bundle `v6.5`](https://yibai4.gumroad.com/l/hrtmnw)** |

> **See the pipeline in context:** [SymPy-Verified STEM Physics Explainer Reel Case Study](https://yibai2175-ai.github.io/case-studies/stem-physics-explainer-reel/) · [Live 1080p Showcase](https://actionbridge-mcp-hf3mflzhvq-de.a.run.app/showcase) · [Self-Serve Order Claim Portal](https://actionbridge-mcp-hf3mflzhvq-de.a.run.app/claim)

---

## Companion Open-Source Repositories

- **STEM & Verification:** [`python-stem-physics-animations`](https://github.com/yibai2175-ai/python-stem-physics-animations) · [`sympy-physics-verifier`](https://github.com/yibai2175-ai/sympy-physics-verifier) · [`physics-latex-referee`](https://github.com/yibai2175-ai/physics-latex-referee) · [`stem-animation-qa-cli`](https://github.com/yibai2175-ai/stem-animation-qa-cli) (`@ebbe3e4`, CI `51859038538`, `46/46`) · [`arxiv-latex-preflight`](https://github.com/yibai2175-ai/arxiv-latex-preflight) · [`latex-si-units-auditor`](https://github.com/yibai2175-ai/latex-si-units-auditor) · [`bibtex-citation-auditor`](https://github.com/yibai2175-ai/bibtex-citation-auditor)
- **MCP & OAuth 2.1:** [`actionbridge-mcp`](https://github.com/yibai2175-ai/actionbridge-mcp) · [`mcp-oauth21-starter`](https://github.com/yibai2175-ai/mcp-oauth21-starter) · [`mcp-rfc9728-probe`](https://github.com/yibai2175-ai/mcp-rfc9728-probe) · [`mcp-security-audit`](https://github.com/yibai2175-ai/mcp-security-audit) · [`openapi-to-mcp-ts`](https://github.com/yibai2175-ai/openapi-to-mcp-ts) · [All Open-Source Repos](https://github.com/yibai2175-ai)

## License & Contact

- **Repository Code, Teasers & Guides:** MIT License ([`LICENSE`](LICENSE))
- **Studio:** **Yibai Studio** (`yibai2175@gmail.com`) · [Dev.to](https://dev.to/yibai2175)
