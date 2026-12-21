# Visual Algorithms & Quantum Wave Python

Pure-Python **computer graphics**, **signal processing**, **camera physics**, **optimization landscapes**, and **quantum wave** visualizers by **Yibai Studio** (`NumPy`, `Matplotlib`, `Pillow`, `FFmpeg`) — **zero SciPy / zero TeXLive / zero Manim installation required**.

- **Interactive 10-Model Browser Lab (60fps + LaTeX Drift Linter):** https://actionbridge-mcp-hf3mflzhvq-de.a.run.app/lab
- **Direct Deep Links:** [`/lab?model=dct`](https://actionbridge-mcp-hf3mflzhvq-de.a.run.app/lab?model=dct) · [`/lab?model=saddle`](https://actionbridge-mcp-hf3mflzhvq-de.a.run.app/lab?model=saddle) · [`/lab?model=hofstadter`](https://actionbridge-mcp-hf3mflzhvq-de.a.run.app/lab?model=hofstadter) · [`/lab?model=ecc`](https://actionbridge-mcp-hf3mflzhvq-de.a.run.app/lab?model=ecc) · [`/lab?model=mohr`](https://actionbridge-mcp-hf3mflzhvq-de.a.run.app/lab?model=mohr)
- **1080p Broadcast Video Showcase:** https://actionbridge-mcp-hf3mflzhvq-de.a.run.app/showcase
- **Instant Order Claim & Custom Brief Portal:** https://actionbridge-mcp-hf3mflzhvq-de.a.run.app/claim
- **Contact & Custom Commissions:** `yibai2175@gmail.com` (**Yibai Studio**)

![JPEG 64-Wave 2D DCT Preview](assets/jpeg_64_dct_preview.gif)

---

## Live Interactive Lab & Engineering Deep Dives

- **Try the Interactive 10-Model Browser Lab (`/lab`):** Scrub the **8×8 2D Cosine Basis**, explore **Neural Saddle Point Escape**, toggle **Dark Cinema ↔ Lecture Paper**, and export free 1080p PNG frames at **[actionbridge-mcp-hf3mflzhvq-de.a.run.app/lab](https://actionbridge-mcp-hf3mflzhvq-de.a.run.app/lab)**.
- **Article #4 — 2D DCT, PRNG Artifacts & 180° Shutter:** [`docs/guides/04_jpeg_64_dct_and_visual_algorithms_from_scratch_in_numpy.md`](docs/guides/04_jpeg_64_dct_and_visual_algorithms_from_scratch_in_numpy.md) · **[Read on Dev.to](https://dev.to/yibai2175/jpeg-64-wave-2d-dct-prng-spectral-artifacts-and-180-degree-shutter-motion-blur-from-scratch-in-41om)**
- **Article #6 — Elliptic Curve Group Law & Hofstadter Butterfly in Pure Python:** **[Read on Dev.to](https://dev.to/yibai2175/elliptic-curve-group-law-and-the-hofstadter-butterfly-fractal-spectrum-in-pure-python-39nn)**
- **Article #7 — Physically Based Thin-Lens Bokeh & 5-Layer 2.5D Volumetric Parallax in NumPy:** **[Read on Dev.to](https://dev.to/yibai2175/physically-based-thin-lens-bokeh-and-5-layer-25d-volumetric-parallax-from-scratch-in-numpy-ln)**

---

## New in `v1.1.0` — Two MIT Pure-NumPy `1920×1080` Teasers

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

# Render the new 1920x1080 Dark Cinema teasers (0 RuntimeWarnings)
python3 -W error::RuntimeWarning examples/04_thin_lens_bokeh_teaser.py
python3 -W error::RuntimeWarning examples/05_neural_saddle_momentum_teaser.py

# Render the 8x8 DCT teaser preview, GIF, or MP4
python3 examples/dct_8x8_wave_teaser.py --preview
python3 examples/dct_8x8_wave_teaser.py --format gif --fps 12
python3 examples/dct_8x8_wave_teaser.py --format mp4 --output dct_8x8_teaser.mp4
```

---

## Production Suites, Free Starter Pack & All-Access Bundle

Watch the full **1080p Visual Algorithms Reels** on the **[Live Showcase](https://actionbridge-mcp-hf3mflzhvq-de.a.run.app/showcase)** before buying. Every Gumroad purchase includes instant automated ZIP delivery through the **[Order Claim Portal](https://actionbridge-mcp-hf3mflzhvq-de.a.run.app/claim)** (verify via Gumroad Sale ID + Checkout Email or License Key).

| Offer | What You Get | Link |
| :--- | :--- | :--- |
| **Free STEM & MCP Starter Pack (`$0+`)** | Verified Google Colab sampler (DCT + Photonics + LaTeX linter), 2 MIT Python teasers & remote MCP quickstart — **Pay what you want (`$0+`)** | **[Download Free (`$0+`)](https://yibai4.gumroad.com/l/adsbb)** |
| **Pack 03 — Visual Algorithms & Quantum Wave Python Suite** | **5 standalone broadcast-grade scripts + Interactive Google Colab `.ipynb` notebook** (`16:9` widescreen + `9:16` Shorts/Reels, Dark Neon Bloom & Paper Print themes, batch demo runner + PDF QuickStart):<br>1. **JPEG 64-Wave 2D DCT Basis & Calibration Synthesis**<br>2. **PRNG Spectral Lattice Artifacts** (RANDU Marsaglia hyperplanes vs. Xoshiro256** 2D FFT)<br>3. **24fps 180° Shutter Motion Blur Physics** vs. Stroboscopic Aliasing<br>4. **Quantum Superposition Bloch Sphere & Complex Phasor Wheels**<br>5. **5-Layer 2.5D Volumetric Parallax Depth Rig + Thin-Lens Bokeh**<br>— **$19 -> $14 with code `ALGO14`**, instant ZIP delivery via `/claim` | **[Get Pack 03 ($14 w/ `ALGO14`)](https://yibai4.gumroad.com/l/nvhfdx)** |
| **All-Access STEM Creator Mega-Bundle (Packs 01–05)** | **Every Yibai Studio production kit + 4 runnable Google Colab `.ipynb` notebooks in one archive (58% off):**<br>• **Pack 01:** 5 STEM Physics & Math Python Scenes + Colab (`$19` w/ `EARLY19`)<br>• **Pack 02:** AI Physics Referee SymPy Cross-Audit Suite + Colab (`$24`)<br>• **Pack 03:** 5 Visual Algorithms & Quantum Wave Scripts + Colab (`$14` w/ `ALGO14`)<br>• **Pack 04:** 4 AP/IB/Olympiad Math & Physics LaTeX + Python Kits + Colab (`$14` w/ `CALC14`)<br>• **Pack 05:** Dual 72-Animation Ivory & Obsidian PPTX Motion Decks (`$9` w/ `DECK9`)<br>— **$59 -> $45 with code `BUNDLE45`**, instant ZIP delivery via `/claim` | **[Get All-Access Bundle ($45 w/ `BUNDLE45`)](https://yibai4.gumroad.com/l/hrtmnw)** |
| **48h Custom Equation-Driven Animation** | Bespoke equation-verified 1080p visualization tailored to your channel, research talk, or course (`16:9` and/or `9:16`): **$79 Starter** (15s) / **$149 Lecture Cut** (30–45s) | **[Commission Custom Reel ($79 / $149)](https://yibai4.gumroad.com/l/kodakm)** |

---

## Companion Repositories & Portals

- **Physics & Math Animations + SymPy Audits:** [`yibai2175-ai/python-stem-physics-animations`](https://github.com/yibai2175-ai/python-stem-physics-animations) · [Zero-TeXLive Animation Guide (Dev.to)](https://dev.to/yibai2175/broadcast-grade-physics-animations-in-pure-python-without-texlive-bloom-computer-modern-32p7) · [SymPy Audit Guide (Dev.to)](https://dev.to/yibai2175/catching-llm-physics-hallucinations-with-sympy-symbolic-residuals-and-deterministic-latex-linting-3oaa)
- **ActionBridge MCP Linter & OAuth 2.1 Migration:** [`yibai2175-ai/actionbridge-mcp`](https://github.com/yibai2175-ai/actionbridge-mcp) · [OAuth 2.1 MCP Guide (Dev.to)](https://dev.to/yibai2175/migrating-retired-custom-gpts-and-gemini-gems-to-oauth-21-remote-mcp-servers-and-byok-portals-2oc5)
- **SEO Guides Hub:** [Python Physics Animations](https://yibai2175-ai.github.io/python-physics-animations/) · [Physics LaTeX Checker](https://yibai2175-ai.github.io/physics-latex-checker/) · [Spring 2027 STEM Lecture Kit](https://yibai2175-ai.github.io/spring-2027-stem-lecture-kit/)
- **All Engineering Deep-Dives on Dev.to:** https://dev.to/yibai2175
- **Interactive 10-Model Sandbox & LaTeX Drift Linter:** https://actionbridge-mcp-hf3mflzhvq-de.a.run.app/lab
- **1080p Production Reels:** https://actionbridge-mcp-hf3mflzhvq-de.a.run.app/showcase
- **Self-Serve Order Claim & Custom Brief Portal:** https://actionbridge-mcp-hf3mflzhvq-de.a.run.app/claim

---

## License & Attribution

- **Free Teasers, Repo Docs & Templates:** MIT License ([`LICENSE`](LICENSE))
- **Studio:** **Yibai Studio** (`yibai2175@gmail.com`)
