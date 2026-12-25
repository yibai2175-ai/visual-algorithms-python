# AGENTS.md - visual-algorithms-python

## 1. Architecture & Key Paths
- `examples/`: Pure-Python visual algorithm scripts (`dct_8x8_wave_teaser.py`, `04_thin_lens_bokeh_teaser.py`, `05_neural_saddle_momentum_teaser.py`, `double_slit_wave_interference.py`, `fourier_epicycles_dft.py`).
- `tests/test_smoke.py`: Deterministic math-invariant, AST, README link, and hygiene tests.
- `docs/guides/`: Technical derivations; `assets/` & `previews/`: Rendered PNG/GIF outputs.
- `requirements.txt` & `.github/workflows/ci.yml`: Runtime dependencies and Python 3.11-3.13 CI matrix.

## 2. Verification Commands
- Install minimal CI deps: `python3 -m pip install numpy matplotlib` (full: `pip install -r requirements.txt`).
- Run test suite (zero warnings): `MPLBACKEND=Agg python3 -W error::RuntimeWarning -m unittest discover -s tests -v`
- Render preview check: `MPLBACKEND=Agg python3 -W error::RuntimeWarning examples/dct_8x8_wave_teaser.py --preview`

## 3. Non-Negotiable Invariants
- **Minimal pure-Python stack**: Zero SciPy, zero TeXLive, and zero Manim dependencies; CI tests run on `numpy` and `matplotlib` only.
- **Mathematical determinism & strict warnings**: Preserve exact DCT orthonormality/Parseval conservation, thin-lens CoC scaling, saddle gradients, double-slit visibility, and DFT reconstruction under `-W error::RuntimeWarning`.
- **Repo integrity**: Keep all relative `README.md` links valid and keep text files free of raw CJK characters and secrets (`tests/test_smoke.py` enforces this).
- **Commercial copy & public OPSEC**: Never reintroduce retired recurring subscription pricing wording; never commit internal Drive IDs, private emails/drafts, local machine paths, or personal identifying info.
