# Visual Algorithms & Quantum Wave Python

Pure-Python **computer graphics**, **signal processing**, **camera physics**, and **quantum wave** visualizers by **Yibai Studio** (`NumPy`, `Matplotlib`, `Pillow`, `FFmpeg`) — **zero TeXLive / Manim installation required**.

- **Interactive Browser Lab (60fps + 8-Check LaTeX Linter):** https://actionbridge-mcp-hf3mflzhvq-de.a.run.app/lab
- **1080p Broadcast Video Showcase:** https://actionbridge-mcp-hf3mflzhvq-de.a.run.app/showcase
- **Instant Order Claim & Custom Brief Portal:** https://actionbridge-mcp-hf3mflzhvq-de.a.run.app/claim
- **Contact & Custom Commissions:** `yibai2175@gmail.com` (**Yibai Studio**)

![JPEG 64-Wave 2D DCT Preview](assets/jpeg_64_dct_preview.gif)

---

## Live Interactive Lab & Engineering Deep Dive

- **Try the 8×8 2D Cosine Basis Explorer live in your browser:** Scrub $k = 1 \rightarrow 64$ zig-zag basis waves at 60fps, toggle **Dark Cinema ↔ Lecture Paper**, and export free 1080p PNG frames inside the **[Interactive Browser Lab (`/lab`)](https://actionbridge-mcp-hf3mflzhvq-de.a.run.app/lab)**.
- **Read the First-Principles Engineering Guide:** [`docs/guides/04_jpeg_64_dct_and_visual_algorithms_from_scratch_in_numpy.md`](docs/guides/04_jpeg_64_dct_and_visual_algorithms_from_scratch_in_numpy.md) · **[Read on Dev.to](https://dev.to/yibai2175/jpeg-64-wave-2d-dct-prng-spectral-artifacts-and-180-degree-shutter-motion-blur-from-scratch-in-41om)** — covers exact Type-II DCT matrix orthogonality, RANDU Marsaglia hyperplanes & 2D FFT spectral spikes (`> 10^17` vs `13.3` on `PCG64`), and 180° cinema shutter $\operatorname{sinc}$ motion-blur attenuation (`2/π ≈ 0.6366`).

---

## Free Runnable Teaser: `examples/dct_8x8_wave_teaser.py`

[`examples/dct_8x8_wave_teaser.py`](examples/dct_8x8_wave_teaser.py) constructs an exact orthonormal Type-II 2D DCT basis matrix ($C C^T = I_8$, $\|C C^T - I_8\|_\infty < 10^{-14}$), verifies Parseval energy conservation ($\|X\|_F^2 = \|F\|_F^2$), and animates progressive zig-zag wave synthesis alongside AC energy compaction and PSNR telemetry.

![8x8 DCT Basis Teaser Preview](assets/dct_8x8_wave_teaser_preview.png)

### Quickstart (Zero TeXLive Required)

```bash
git clone https://github.com/yibai2175-ai/visual-algorithms-python
cd visual-algorithms-python
pip install -r requirements.txt

# Render a crisp preview frame (PNG) and verify numerical invariants
python3 examples/dct_8x8_wave_teaser.py --preview

# Render the full animated GIF or MP4 (uses ffmpeg when available)
python3 examples/dct_8x8_wave_teaser.py --format gif --fps 12
python3 examples/dct_8x8_wave_teaser.py --format mp4 --output dct_8x8_teaser.mp4
```

---

## Pack 03 — Full 5-Scene Production Suite & All-Access Creator Bundle

Watch the full **16s 1080p Visual Algorithms Reel** on the **[Live Showcase](https://actionbridge-mcp-hf3mflzhvq-de.a.run.app/showcase)** before buying. Every Gumroad purchase includes instant automated ZIP delivery through the **[Order Claim Portal](https://actionbridge-mcp-hf3mflzhvq-de.a.run.app/claim)** (verify via Gumroad Sale ID + Checkout Email or License Key).

| Offer | What You Get | Link |
| :--- | :--- | :--- |
| **Pack 03 — Visual Algorithms & Quantum Wave Python Suite** | **5 standalone broadcast-grade scripts + Interactive Google Colab `.ipynb` notebook** (`16:9` widescreen + `9:16` Shorts/Reels, Dark Neon Bloom & Paper Print themes, batch demo runner + PDF QuickStart):<br>1. **JPEG 64-Wave 2D DCT Basis & Calibration Synthesis**<br>2. **PRNG Spectral Lattice Artifacts** (RANDU Marsaglia hyperplanes vs. Xoshiro256** 2D FFT)<br>3. **24fps 180° Shutter Motion Blur Physics** vs. Stroboscopic Aliasing<br>4. **Quantum Superposition Bloch Sphere & Complex Phasor Wheels**<br>5. **5-Layer 2.5D Volumetric Parallax Depth Rig + Thin-Lens Bokeh**<br>— **$19 -> $14 with code `ALGO14`**, instant ZIP delivery via `/claim` | **[Get Pack 03 ($14 w/ `ALGO14`)](https://yibai4.gumroad.com/l/nvhfdx)** |
| **All-Access STEM Creator Mega-Bundle (Packs 01–05)** | **Every Yibai Studio production kit + 4 runnable Google Colab `.ipynb` notebooks in one commercial-ready archive (58% off):**<br>• **Pack 01:** 5 STEM Physics & Math Python Scenes + Colab (`$19` w/ `EARLY19`)<br>• **Pack 02:** AI Physics Referee SymPy Cross-Audit Suite + Colab (`$24`)<br>• **Pack 03:** 5 Visual Algorithms & Quantum Wave Scripts + Colab (`$14` w/ `ALGO14`)<br>• **Pack 04:** 4 AP/IB/Olympiad Math & Physics LaTeX + Python Kits + Colab (`$14` w/ `CALC14`)<br>• **Pack 05:** Dual 72-Animation Ivory & Obsidian PPTX Motion Decks (`$9` w/ `DECK9`)<br>— **$59 -> $45 with code `BUNDLE45`**, instant ZIP delivery via `/claim` | **[Get All-Access Bundle ($45 w/ `BUNDLE45`)](https://yibai4.gumroad.com/l/hrtmnw)** |
| **48h Custom Equation-Driven Animation** | Bespoke equation-verified 1080p visualization tailored to your channel, research talk, or course (`16:9` and/or `9:16`): **$79 Starter** (15s) / **$149 Lecture Cut** (30–45s) | **[Commission Custom Reel ($79 / $149)](https://yibai4.gumroad.com/l/kodakm)** |

---

## Companion Repositories & Portals

- **Physics & Math Animations + SymPy Audits:** [`yibai2175-ai/python-stem-physics-animations`](https://github.com/yibai2175-ai/python-stem-physics-animations) · [Zero-TeXLive Animation Guide (Dev.to)](https://dev.to/yibai2175/broadcast-grade-physics-animations-in-pure-python-without-texlive-bloom-computer-modern-32p7) · [SymPy Audit Guide (Dev.to)](https://dev.to/yibai2175/catching-llm-physics-hallucinations-with-sympy-symbolic-residuals-and-deterministic-latex-linting-3oaa)
- **ActionBridge MCP Linter & OAuth 2.1 Migration:** [`yibai2175-ai/actionbridge-mcp`](https://github.com/yibai2175-ai/actionbridge-mcp) · [OAuth 2.1 MCP Guide (Dev.to)](https://dev.to/yibai2175/migrating-retired-custom-gpts-and-gemini-gems-to-oauth-21-remote-mcp-servers-and-byok-portals-2oc5)
- **All Engineering Deep-Dives on Dev.to:** https://dev.to/yibai2175
- **Interactive 60fps Sandbox & LaTeX Drift Linter:** https://actionbridge-mcp-hf3mflzhvq-de.a.run.app/lab
- **1080p Production Reels:** https://actionbridge-mcp-hf3mflzhvq-de.a.run.app/showcase
- **Self-Serve Order Claim & Custom Brief Portal:** https://actionbridge-mcp-hf3mflzhvq-de.a.run.app/claim

---

## License & Attribution

- **Free Teaser, Repo Docs & Templates:** MIT License ([`LICENSE`](LICENSE))
- **Studio:** **Yibai Studio** (`yibai2175@gmail.com`)
