# Visual Algorithms & Quantum Wave Python

[![CI](https://github.com/yibai2175-ai/visual-algorithms-python/actions/workflows/ci.yml/badge.svg)](https://github.com/yibai2175-ai/visual-algorithms-python/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

Pure-Python **computer graphics**, **signal processing**, **camera physics**, **optimization landscapes**, and **quantum wave** visualizers by **Yibai Studio** (`NumPy`, `Matplotlib`, `Pillow`, `FFmpeg`) — **zero SciPy / zero TeXLive / zero Manim installation required**.

- **Interactive 16-Model Browser Lab (`v4.5`, 60fps + LaTeX Drift Linter):** https://actionbridge-mcp-hf3mflzhvq-de.a.run.app/lab
- **Direct Deep Links:** [`/lab?model=fourier_epicycles`](https://actionbridge-mcp-hf3mflzhvq-de.a.run.app/lab?model=fourier_epicycles) · [`/lab?model=wave_interference`](https://actionbridge-mcp-hf3mflzhvq-de.a.run.app/lab?model=wave_interference) · [`/lab?model=black_hole_lensing`](https://actionbridge-mcp-hf3mflzhvq-de.a.run.app/lab?model=black_hole_lensing) · [`/lab?model=coupled_oscillators`](https://actionbridge-mcp-hf3mflzhvq-de.a.run.app/lab?model=coupled_oscillators) · [`/lab?model=dct`](https://actionbridge-mcp-hf3mflzhvq-de.a.run.app/lab?model=dct) · [`/lab?model=saddle`](https://actionbridge-mcp-hf3mflzhvq-de.a.run.app/lab?model=saddle)
- **1080p Broadcast Video Showcase:** https://actionbridge-mcp-hf3mflzhvq-de.a.run.app/showcase
- **Instant Order Claim & Custom Brief Portal:** https://actionbridge-mcp-hf3mflzhvq-de.a.run.app/claim
- **Contact & Custom Commissions:** `yibai2175@gmail.com` (**Yibai Studio**)
- **Ecosystem:** **Pack 03 `v2.0` (7 scenes, `ALGO14`)** · **16-model `/lab v4.5`** · **Free Starter `v3.0`** · **Mega-Bundle `v4.0` (`BUNDLE45`)** · **10 MIT repos**

![JPEG 64-Wave 2D DCT Preview](assets/jpeg_64_dct_preview.gif)

---

## Visual Preview & Case Study

![JPEG 64-Wave 2D DCT, PRNG Spectral Artifacts, and Motion Blur in NumPy](https://yibai2175-ai.github.io/assets/devto/fig_5306173.png)

![Physically Based Thin-Lens Bokeh and 5-Layer 2.5D Volumetric Parallax in NumPy](https://yibai2175-ai.github.io/assets/devto/fig_5331727.png)

> **See this verification & visual pipeline in production:** [SymPy-Verified STEM Physics Explainer Reel Case Study](https://yibai2175-ai.github.io/case-studies/stem-physics-explainer-reel/)

---

## Live Interactive Lab (`v4.5`) & Engineering Deep Dives

- **Try the Interactive 16-Model Browser Lab (`/lab v4.5`):** Scrub **Fourier Epicycles**, **Double-Slit Wave Interference**, **8×8 2D Cosine Basis**, **Neural Saddle Point Escape**, **Schwarzschild Lensing**, and **Coupled Oscillators** — toggle **Dark Cinema ↔ Lecture Paper** and export free 1080p PNG frames at **[actionbridge-mcp-hf3mflzhvq-de.a.run.app/lab](https://actionbridge-mcp-hf3mflzhvq-de.a.run.app/lab)**.
- **Article #4 — 2D DCT, PRNG Artifacts & 180° Shutter:** [`docs/guides/04_jpeg_64_dct_and_visual_algorithms_from_scratch_in_numpy.md`](docs/guides/04_jpeg_64_dct_and_visual_algorithms_from_scratch_in_numpy.md) · **[Read on Dev.to](https://dev.to/yibai2175/jpeg-64-wave-2d-dct-prng-spectral-artifacts-and-180-degree-shutter-motion-blur-from-scratch-in-41om)**
- **Article #6 — Elliptic Curve Group Law & Hofstadter Butterfly in Pure Python:** **[Read on Dev.to](https://dev.to/yibai2175/elliptic-curve-group-law-and-the-hofstadter-butterfly-fractal-spectrum-in-pure-python-39nn)**
- **Article #7 — Physically Based Thin-Lens Bokeh & 5-Layer 2.5D Volumetric Parallax in NumPy:** **[Read on Dev.to](https://dev.to/yibai2175/physically-based-thin-lens-bokeh-and-5-layer-25d-volumetric-parallax-from-scratch-in-numpy-ln)**

---

## New in `v1.2.0` — Two MIT Pure-NumPy `1920×1080` Teasers

Both standalone scripts depend solely on `NumPy` + `Matplotlib` (**zero SciPy, zero TeXLive**), run cleanly with `python3 -W error::RuntimeWarning`, and save crisp `1920×1080` Dark Cinema PNGs directly to `previews/`.

### 1. [`examples/fourier_epicycles_dft.py`](examples/fourier_epicycles_dft.py) — Fourier Epicycles & Complex DFT

Pure-NumPy complex DFT of a uniformly arc-length-sampled closed 5-pointed star ($M = 256$, Parseval residual $2.20 \times 10^{-16}$), showing progressive epicycle reconstructions at **`N = 1, 4, 12, 32`**, the 5-fold harmonic amplitude spectrum $|c_k|$, and RMS error / Parseval energy convergence curves.

![Fourier Epicycles DFT 1920x1080 Preview](https://raw.githubusercontent.com/yibai2175-ai/visual-algorithms-python/main/previews/fourier_epicycles_dft_1920x1080.png)

### 2. [`examples/double_slit_wave_interference.py`](examples/double_slit_wave_interference.py) — Double-Slit Wave Interference

2D coherent Huygens–Fresnel wavefield heatmap ($\lambda = 550\,\mathrm{nm}$, $d = 4.0\,\mu\mathrm{m}$, $a = 1.0\,\mu\mathrm{m}$, $L = 20.0\,\mu\mathrm{m}$, fringe pitch $\Delta y \approx 2.75\,\mu\mathrm{m}$), detector screen intensity $I(y)$ comparing **`V = 1.00`** vs. **`V = 0.25`** partial coherence and the incoherent envelope, plus stacked photographic fringe bands.

![Double-Slit Wave Interference 1920x1080 Preview](https://raw.githubusercontent.com/yibai2175-ai/visual-algorithms-python/main/previews/double_slit_wave_interference_1920x1080.png)

---

## `v1.1.0` — Two MIT Pure-NumPy `1920×1080` Teasers

Both scripts depend solely on `NumPy` + `Matplotlib` (**zero SciPy, zero TeXLive**) and run cleanly with `python3 -W error::RuntimeWarning`.

### 1. [`examples/04_thin_lens_bokeh_teaser.py`](examples/04_thin_lens_bokeh_teaser.py) — Thin-Lens Optics, 7-Blade Bokeh & DoF

Exact thin-lens imaging ($\frac{1}{f} = \frac{1}{s_o} + \frac{1}{s_i}$), marginal ray-tracing across near/in-focus/far depth planes, pure-NumPy back-to-front **7-blade polygonal iris PSF bokeh render** with ACES filmic tone mapping, and Circle of Confusion $c(z)$ curves ($f/1.4$ to $f/11$ vs. the `30 µm` full-frame DoF limit).

![Thin-Lens Bokeh & DoF Preview](assets/thin_lens_bokeh_preview.png)

### 2. [`examples/05_neural_saddle_momentum_teaser.py`](examples/05_neural_saddle_momentum_teaser.py) — Neural Saddle Point Escape

Contour heatmap of $f(x, y) = x^2 - y^2 + 0.15(x^4 + y^4)$ comparing **Vanilla SGD** (stalling along the $f = 0$ saddle ridge), **Heavy-Ball Momentum**, and **Nesterov Accelerated Gradient (NAG)** escaping rapidly into the global minimum ($f^* = -1.667$), complete with loss curves and log-scale gradient norm telemetry.

![Neural Saddle Point Escape Preview](assets/neural_saddle_momentum_preview.png)

---

## Free Runnable Teaser: `examples/dct_8x8_wave_teaser.py`

[`examples/dct_8x8_wave_teaser.py`](examples/dct_8x8_wave_teaser.py) constructs an exact orthonormal Type-II 2D DCT basis matrix ($C C^T = I_8$, $\|C C^T - I_8\|_\infty < 10^{-14}$), verifies Parseval energy conservation ($\|X\|_F^2 = \|F\|_F^2$), and animates progressive zig-zag wave synthesis alongside AC energy compaction and PSNR telemetry.

![8x8 DCT Basis Teaser Preview](assets/dct_8x8_wave_teaser_preview.png)

### Quickstart (Zero SciPy / Zero TeXLive Required)

```bash
git clone https://github.com/yibai2175-ai/visual-algorithms-python
cd visual-algorithms-python
pip install -r requirements.txt

# Render the new v1.2.0 1920x1080 Dark Cinema teasers (0 RuntimeWarnings)
python3 -W error::RuntimeWarning examples/fourier_epicycles_dft.py
python3 -W error::RuntimeWarning examples/double_slit_wave_interference.py

# Render the v1.1.0 1920x1080 Dark Cinema teasers
python3 -W error::RuntimeWarning examples/04_thin_lens_bokeh_teaser.py
python3 -W error::RuntimeWarning examples/05_neural_saddle_momentum_teaser.py

# Render the 8x8 DCT teaser preview, GIF, or MP4
python3 examples/dct_8x8_wave_teaser.py --preview
python3 examples/dct_8x8_wave_teaser.py --format gif --fps 12
python3 examples/dct_8x8_wave_teaser.py --format mp4 --output dct_8x8_teaser.mp4
```

---

## Production Suites, Free Starter `v3.0` & Mega-Bundle `v4.0`

Watch the full **1080p Visual Algorithms Reels** on the **[Live Showcase](https://actionbridge-mcp-hf3mflzhvq-de.a.run.app/showcase)** before buying. Every Gumroad purchase includes instant automated ZIP delivery through the **[Order Claim Portal](https://actionbridge-mcp-hf3mflzhvq-de.a.run.app/claim)** (verify via Gumroad Sale ID + Checkout Email or License Key).

| Offer | What You Get | Link |
| :--- | :--- | :--- |
| **Free STEM & MCP Starter Pack `v3.0` (`$0+`)** | 6-scene verified Google Colab sampler (DCT + Photonics + LaTeX linter), MIT Python teasers & remote MCP quickstart — **Pay what you want (`$0+`)** | **[Download Free (`$0+`)](https://yibai4.gumroad.com/l/adsbb)** |
| **Pack 03 `v2.0` — Visual Algorithms & Quantum Wave Python Suite** | **7 standalone broadcast-grade scripts + Interactive Google Colab `.ipynb` notebook** (`16:9` widescreen + `9:16` Shorts/Reels, Dark Neon Bloom & Paper Print themes, batch demo runner + PDF QuickStart):<br>1. **JPEG 64-Wave 2D DCT Basis & Calibration Synthesis**<br>2. **PRNG Spectral Lattice Artifacts** (RANDU Marsaglia hyperplanes vs. Xoshiro256** 2D FFT)<br>3. **24fps 180° Shutter Motion Blur Physics** vs. Stroboscopic Aliasing<br>4. **Quantum Superposition Bloch Sphere & Complex Phasor Wheels**<br>5. **5-Layer 2.5D Volumetric Parallax Depth Rig**<br>6. **Physically Based 7-Blade Thin-Lens Bokeh PSF & DoF**<br>7. **Neural Saddle Point Escape (SGD vs. Heavy-Ball vs. Nesterov AG)**<br>— **`$19 -> $14` with code `ALGO14`**, instant ZIP delivery via `/claim` | **[Get Pack 03 `v2.0` (`$14` w/ `ALGO14`)](https://yibai4.gumroad.com/l/nvhfdx)** |
| **All-Access STEM Creator Mega-Bundle `v4.0` (Packs 01–05 all `v2.0`)** | **Every Yibai Studio production kit + 4 runnable Google Colab `.ipynb` notebooks in one archive:**<br>• **Pack 01 `v2.0`:** 8 Dual-Theme STEM Physics & Math Python Scenes + Colab (`$19` w/ `EARLY19`)<br>• **Pack 02 `v2.0`:** AI Physics Referee SymPy Cross-Audit Suite + Colab (`$24`)<br>• **Pack 03 `v2.0`:** 7 Visual Algorithms & Quantum Wave Scripts + Colab (`$14` w/ `ALGO14`)<br>• **Pack 04 `v2.0`:** 6 AP/IB/Olympiad Math & Physics LaTeX + Python Kits + Colab (`$14` w/ `CALC14`)<br>• **Pack 05 `v2.0`:** Dual 10-Slide Ivory & Obsidian PPTX Motion Decks (`232` native animations, `$9` w/ `DECK9`)<br>— **`$59 -> $45` with code `BUNDLE45`**, instant ZIP delivery via `/claim` | **[Get Mega-Bundle `v4.0` (`$45` w/ `BUNDLE45`)](https://yibai4.gumroad.com/l/hrtmnw)** |
| **48h Custom Equation-Driven Animation** | Bespoke equation-verified 1080p visualization tailored to your channel, research talk, or course (`16:9` and/or `9:16`): **$79 Starter** (15s) / **$149 Lecture Cut** (30–45s) | **[Commission Custom Reel (`$79` / `$149`)](https://yibai4.gumroad.com/l/kodakm)** |

---

## Companion Repositories (10 MIT Open-Source Repos) & Portals

- **Physics & Math Animations:** [`python-stem-physics-animations`](https://github.com/yibai2175-ai/python-stem-physics-animations) · **SymPy Physics Verifier:** [`sympy-physics-verifier`](https://github.com/yibai2175-ai/sympy-physics-verifier) · **Deterministic LaTeX Referee:** [`physics-latex-referee`](https://github.com/yibai2175-ai/physics-latex-referee)
- **ActionBridge MCP Ecosystem:** [`actionbridge-mcp`](https://github.com/yibai2175-ai/actionbridge-mcp) · [`openapi-to-mcp-ts`](https://github.com/yibai2175-ai/openapi-to-mcp-ts) · [`mcp-oauth21-starter`](https://github.com/yibai2175-ai/mcp-oauth21-starter) · [`mcp-rfc9728-probe`](https://github.com/yibai2175-ai/mcp-rfc9728-probe) · [`mcp-security-audit`](https://github.com/yibai2175-ai/mcp-security-audit) · [`custom-gpt-to-skill-md`](https://github.com/yibai2175-ai/custom-gpt-to-skill-md)
- **SEO Guides Hub:** [Python Physics Animations](https://yibai2175-ai.github.io/python-physics-animations/) · [Physics LaTeX Checker](https://yibai2175-ai.github.io/physics-latex-checker/) · [Spring 2027 STEM Lecture Kit](https://yibai2175-ai.github.io/spring-2027-stem-lecture-kit/)
- **All Engineering Deep-Dives on Dev.to:** https://dev.to/yibai2175
- **Interactive 16-Model Sandbox (`v4.5`) & LaTeX Drift Linter:** https://actionbridge-mcp-hf3mflzhvq-de.a.run.app/lab
- **1080p Production Reels:** https://actionbridge-mcp-hf3mflzhvq-de.a.run.app/showcase
- **Self-Serve Order Claim & Custom Brief Portal:** https://actionbridge-mcp-hf3mflzhvq-de.a.run.app/claim

---

## Live 24-Model Interactive Physics Lab & STEM Kits

Explore 24 deterministic, browser-native 60fps physics and math simulations (zero install, dark cinema & lecture paper themes, `1920x1080` PNG & WebM export) alongside our production STEM kits:

| Resource | Link |
| :--- | :--- |
| **Live 24-Model Interactive Physics Lab (`/lab`)** | [actionbridge-mcp-hf3mflzhvq-de.a.run.app/lab](https://actionbridge-mcp-hf3mflzhvq-de.a.run.app/lab) |
| **Live 1080p Showcase (`/showcase`)** | [actionbridge-mcp-hf3mflzhvq-de.a.run.app/showcase](https://actionbridge-mcp-hf3mflzhvq-de.a.run.app/showcase) |
| **All-Access STEM & MCP Mega-Bundle (Packs 01-06)** | [yibai4.gumroad.com/l/hrtmnw](https://yibai4.gumroad.com/l/hrtmnw) |

---

## License & Attribution

- **Free Teasers, Repo Docs & Templates:** MIT License ([`LICENSE`](LICENSE))
- **Studio:** **Yibai Studio** (`yibai2175@gmail.com`)
