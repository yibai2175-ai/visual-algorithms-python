"""Fast, deterministic smoke and mathematical invariant tests for visual-algorithms-python."""

from __future__ import annotations

import ast
import importlib.util
import math
import re
import unittest
from pathlib import Path
from types import ModuleType

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
EXAMPLES_DIR = REPO_ROOT / "examples"

CJK_RE = re.compile(
    r"[\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff\uac00-\ud7af]"
)
SECRET_RE = re.compile(
    r"(sk-[a-zA-Z0-9_-]{16,}|ghp_[a-zA-Z0-9]{20,}|github_pat_[a-zA-Z0-9_]{20,}"
    r"|AIza[0-9A-Za-z_-]{30,}|xox[baprs]-[0-9A-Za-z-]+|AKIA[0-9A-Z]{16}"
    r"|-----BEG" + r"IN [A-Z0-9 ]*PRIVATE KEY-----)"
)
MD_LINK_RE = re.compile(r"!?\[[^\]]*\]\(([^)]+)\)")


def _load_example(filename: str) -> ModuleType:
    path = EXAMPLES_DIR / filename
    spec = importlib.util.spec_from_file_location(f"algo_ex_{path.stem}", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not create module spec for {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


THIN_LENS = _load_example("04_thin_lens_bokeh_teaser.py")
SADDLE = _load_example("05_neural_saddle_momentum_teaser.py")
DCT = _load_example("dct_8x8_wave_teaser.py")
DOUBLE_SLIT = _load_example("double_slit_wave_interference.py")
FOURIER = _load_example("fourier_epicycles_dft.py")


class TestRepoIntegrity(unittest.TestCase):
    def test_all_python_files_parse_cleanly(self) -> None:
        py_files = sorted(
            p for p in REPO_ROOT.rglob("*.py")
            if ".git" not in p.parts and "__pycache__" not in p.parts
        )
        self.assertGreaterEqual(len(py_files), 6)
        for path in py_files:
            source = path.read_text(encoding="utf-8")
            tree = ast.parse(source, filename=str(path))
            self.assertIsInstance(tree, ast.Module)

    def test_no_raw_cjk_or_secrets_in_text_files(self) -> None:
        skip_suffixes = {".png", ".gif", ".jpg", ".jpeg", ".pdf", ".mp4", ".pyc"}
        for path in sorted(REPO_ROOT.rglob("*")):
            if not path.is_file() or ".git" in path.parts or "__pycache__" in path.parts:
                continue
            if path.suffix.lower() in skip_suffixes:
                continue
            text = path.read_text(encoding="utf-8")
            rel = path.relative_to(REPO_ROOT)
            self.assertIsNone(CJK_RE.search(text), f"Unexpected CJK characters in {rel}")
            self.assertIsNone(SECRET_RE.search(text), f"Potential secret pattern in {rel}")

    def test_readme_integrity_and_local_links(self) -> None:
        readme = REPO_ROOT / "README.md"
        self.assertTrue(readme.is_file())
        self.assertTrue((REPO_ROOT / "LICENSE").is_file())
        text = readme.read_text(encoding="utf-8")
        self.assertGreater(len(text), 500)
        for raw_target in MD_LINK_RE.findall(text):
            target = raw_target.strip().split("#", 1)[0]
            if not target or target.startswith(("http://", "https://", "mailto:")):
                continue
            resolved = (REPO_ROOT / target).resolve()
            self.assertTrue(
                resolved.exists(),
                f"Broken relative README link target: {raw_target}",
            )


class TestDCT8x8(unittest.TestCase):
    def test_dct_matrix_orthonormality_and_dc_row(self) -> None:
        c = DCT.build_dct_matrix(8)
        self.assertEqual(c.shape, (8, 8))
        np.testing.assert_allclose(c @ c.T, np.eye(8), atol=1e-13)
        np.testing.assert_allclose(c.T @ c, np.eye(8), atol=1e-13)
        np.testing.assert_allclose(c[0], np.full(8, 1.0 / math.sqrt(8.0)), atol=1e-14)

    def test_zigzag_order_is_bijection(self) -> None:
        zz = DCT.zigzag_order(8)
        self.assertEqual(len(zz), 64)
        self.assertEqual(len(set(zz)), 64)
        self.assertEqual(zz[0], (0, 0))
        self.assertEqual(zz[-1], (7, 7))
        self.assertEqual(set(zz), {(u, v) for u in range(8) for v in range(8)})

    def test_parseval_and_monotonic_reconstruction(self) -> None:
        syn = DCT.precompute_synthesis(8)
        self.assertLess(syn["ortho_err"], 1e-13)
        self.assertLess(syn["parseval_rel_err"], 1e-13)
        self.assertEqual(len(syn["recons"]), 64)
        # Total energy percentage increases monotonically to 100%
        e_tot = syn["total_energies_pct"]
        self.assertTrue(np.all(np.diff(e_tot) >= -1e-12))
        self.assertAlmostEqual(float(e_tot[-1]), 100.0, places=10)
        # Exact reconstruction at k = 64
        np.testing.assert_allclose(syn["recons"][-1], syn["target"], atol=1e-10)
        self.assertAlmostEqual(float(syn["psnrs_db"][-1]), 65.0, places=6)


class TestThinLensBokeh(unittest.TestCase):
    def test_coc_zero_at_focus_and_infinity_limit(self) -> None:
        f_mm, s_focus_m, f_num = 85.0, 2.5, 1.4
        z = np.array([s_focus_m, 5.0, 10.0, 1e9])
        coc = THIN_LENS.circle_of_confusion_um(z, f_mm=f_mm, s_focus_m=s_focus_m, f_number=f_num)
        self.assertAlmostEqual(float(coc[0]), 0.0, places=12)
        self.assertGreater(float(coc[2]), float(coc[1]))
        f_m = f_mm * 1e-3
        expected_inf_um = (f_m * f_m / (f_num * (s_focus_m - f_m))) * 1e6
        self.assertAlmostEqual(float(coc[3]), expected_inf_um, places=4)

    def test_coc_scales_inversely_with_f_number(self) -> None:
        z = np.array([1.5, 4.0, 12.0])
        c_14 = THIN_LENS.circle_of_confusion_um(z, f_mm=85.0, s_focus_m=2.5, f_number=1.4)
        c_28 = THIN_LENS.circle_of_confusion_um(z, f_mm=85.0, s_focus_m=2.5, f_number=2.8)
        np.testing.assert_allclose(c_14, 2.0 * c_28, rtol=1e-12)


class TestNeuralSaddleMomentum(unittest.TestCase):
    def test_gradient_matches_central_differences_and_critical_points(self) -> None:
        # Saddle point at origin
        self.assertEqual(SADDLE.grad_fn(0.0, 0.0), (0.0, 0.0))
        # Exact minima at (0, +/-sqrt(1 / 0.3))
        y_min = math.sqrt(1.0 / 0.3)
        for sgn in (-1.0, 1.0):
            gx, gy = SADDLE.grad_fn(0.0, sgn * y_min)
            self.assertAlmostEqual(gx, 0.0, places=12)
            self.assertAlmostEqual(gy, 0.0, places=12)

        eps = 1e-6
        for x, y in [(1.2, -0.5), (-0.7, 1.8), (0.3, 0.4)]:
            gx, gy = SADDLE.grad_fn(x, y)
            fd_x = (SADDLE.loss_fn(x + eps, y) - SADDLE.loss_fn(x - eps, y)) / (2.0 * eps)
            fd_y = (SADDLE.loss_fn(x, y + eps) - SADDLE.loss_fn(x, y - eps)) / (2.0 * eps)
            self.assertAlmostEqual(gx, fd_x, places=7)
            self.assertAlmostEqual(gy, fd_y, places=7)

    def test_optimizers_escape_saddle_and_reject_unknown_kind(self) -> None:
        for kind in ("sgd", "heavy_ball", "nesterov"):
            traj = SADDLE.run_optimizer(kind, n_steps=80)
            self.assertEqual(traj["loss"].shape, (81,))
            self.assertTrue(np.all(np.isfinite(traj["loss"])))
            self.assertLess(float(traj["loss"][-1]), float(traj["loss"][0]))
            self.assertGreater(abs(float(traj["y"][-1])), abs(float(traj["y"][0])))

        with self.assertRaises(ValueError):
            SADDLE.run_optimizer("adam_unknown")


class TestDoubleSlitInterference(unittest.TestCase):
    def test_partial_coherence_interpolates_incoherent_to_coherent(self) -> None:
        x = np.full(80, 12.0)
        y = np.linspace(-4.0, 4.0, 80)
        e1 = DOUBLE_SLIT.slit_field_2d(x, y, y_center=-1.0, slit_width=0.3, wavelength=0.7)
        e2 = DOUBLE_SLIT.slit_field_2d(x, y, y_center=1.0, slit_width=0.3, wavelength=0.7)

        i_incoh = DOUBLE_SLIT.intensity_with_visibility(e1, e2, 0.0)
        i_half = DOUBLE_SLIT.intensity_with_visibility(e1, e2, 0.5)
        i_coh = DOUBLE_SLIT.intensity_with_visibility(e1, e2, 1.0)

        np.testing.assert_allclose(i_incoh, np.abs(e1) ** 2 + np.abs(e2) ** 2, atol=1e-12)
        np.testing.assert_allclose(i_coh, np.abs(e1 + e2) ** 2, atol=1e-12)
        np.testing.assert_allclose(i_half, 0.5 * (i_incoh + i_coh), atol=1e-12)
        self.assertTrue(np.all(i_coh >= -1e-15))

    def test_measured_michelson_visibility_increases_with_coherence(self) -> None:
        x = np.full(401, 18.0)
        y = np.linspace(-5.0, 5.0, 401)
        e1 = DOUBLE_SLIT.slit_field_2d(x, y, y_center=-1.2, slit_width=0.2, wavelength=0.7)
        e2 = DOUBLE_SLIT.slit_field_2d(x, y, y_center=1.2, slit_width=0.2, wavelength=0.7)

        vis_vals = [
            DOUBLE_SLIT.measure_central_visibility(
                y, DOUBLE_SLIT.intensity_with_visibility(e1, e2, v), half_window=3.0
            )
            for v in (0.0, 0.35, 0.7, 1.0)
        ]
        self.assertLess(vis_vals[0], 0.05)
        self.assertTrue(all(vis_vals[i] < vis_vals[i + 1] for i in range(len(vis_vals) - 1)))
        self.assertGreater(vis_vals[-1], 0.9)


class TestFourierEpicyclesDFT(unittest.TestCase):
    def test_star_contour_and_parseval_conservation(self) -> None:
        m = 128
        z = FOURIER.build_star_contour(m)
        self.assertEqual(z.shape, (m,))
        self.assertEqual(z.dtype, np.complex128)
        self.assertTrue(np.all(np.isfinite(z)))

        freqs, coeffs, parseval_err = FOURIER.compute_complex_dft(z)
        self.assertEqual(freqs.shape, (m,))
        self.assertEqual(coeffs.shape, (m,))
        self.assertLess(parseval_err, 1e-12)

        order_desc = np.argsort(np.abs(coeffs))[::-1]
        t_grid = np.linspace(0.0, 1.0, m, endpoint=False)
        z_full = FOURIER.reconstruct_top_n(freqs, coeffs, order_desc, m, t_grid)
        np.testing.assert_allclose(z_full, z, atol=1e-10)

    def test_epicycle_chain_matches_reconstruction_endpoint(self) -> None:
        z = FOURIER.build_star_contour(64)
        freqs, coeffs, _ = FOURIER.compute_complex_dft(z)
        order_desc = np.argsort(np.abs(coeffs))[::-1]
        n_modes = 12
        t_val = 0.37

        centers, radii = FOURIER.epicycle_chain(freqs, coeffs, order_desc, n_modes, t_val)
        recon = FOURIER.reconstruct_top_n(
            freqs, coeffs, order_desc, n_modes, np.array([t_val])
        )[0]
        self.assertEqual(centers.shape, (n_modes + 1,))
        self.assertEqual(radii.shape, (n_modes,))
        self.assertEqual(centers[0], 0.0 + 0.0j)
        self.assertAlmostEqual(centers[-1], recon, places=12)
        np.testing.assert_allclose(radii, np.abs(np.diff(centers)), atol=1e-12)


if __name__ == "__main__":
    unittest.main()
