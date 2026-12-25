"""Additive deterministic algorithm invariant, determinism, and edge-case tests."""

from __future__ import annotations

import importlib.util
import math
import struct
import unittest
from pathlib import Path
from types import ModuleType

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
EXAMPLES_DIR = REPO_ROOT / "examples"


def _load_example(filename: str) -> ModuleType:
    path = EXAMPLES_DIR / filename
    spec = importlib.util.spec_from_file_location(f"algo_ver_{path.stem}", path)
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


class TestDCTEdgeCasesAndDeterminism(unittest.TestCase):
    def test_dct_matrix_and_zigzag_across_sizes_including_singleton(self) -> None:
        c1 = DCT.build_dct_matrix(1)
        np.testing.assert_allclose(c1, np.array([[1.0]]), atol=1e-15)
        self.assertEqual(DCT.zigzag_order(1), [(0, 0)])

        for n in (2, 4, 8, 16):
            c = DCT.build_dct_matrix(n)
            self.assertEqual(c.shape, (n, n))
            np.testing.assert_allclose(c @ c.T, np.eye(n), atol=1e-13)
            self.assertAlmostEqual(abs(float(np.linalg.det(c))), 1.0, places=11)

            zz = DCT.zigzag_order(n)
            self.assertEqual(len(zz), n * n)
            self.assertEqual(len(set(zz)), n * n)
            self.assertEqual(zz[0], (0, 0))
            self.assertEqual(zz[-1], (n - 1, n - 1))
            # Every consecutive zig-zag step moves to a neighbor (Chebyshev distance 1)
            for (u0, v0), (u1, v1) in zip(zz, zz[1:]):
                self.assertEqual(max(abs(u1 - u0), abs(v1 - v0)), 1)

    def test_constant_block_concentrates_all_energy_in_dc(self) -> None:
        n = 8
        c = DCT.build_dct_matrix(n)
        const_block = np.full((n, n), 128.0, dtype=np.float64)
        coeffs = c @ const_block @ c.T
        self.assertAlmostEqual(float(coeffs[0, 0]), 128.0 * n, places=11)
        coeffs_ac = coeffs.copy()
        coeffs_ac[0, 0] = 0.0
        np.testing.assert_allclose(coeffs_ac, 0.0, atol=1e-11)

    def test_synthesis_basis_orthonormality_and_determinism(self) -> None:
        syn_a = DCT.precompute_synthesis(8)
        syn_b = DCT.precompute_synthesis(8)
        np.testing.assert_array_equal(syn_a["target"], syn_b["target"])
        np.testing.assert_array_equal(syn_a["coeffs"], syn_b["coeffs"])
        np.testing.assert_array_equal(syn_a["total_energies_pct"], syn_b["total_energies_pct"])
        np.testing.assert_array_equal(syn_a["psnrs_db"], syn_b["psnrs_db"])

        # Synthetic block bounds hold across small and standard dimensions
        for n in (1, 2, 4, 8):
            blk = DCT.make_synthetic_block(n)
            self.assertEqual(blk.shape, (n, n))
            self.assertTrue(np.all(np.isfinite(blk)))
            self.assertTrue(np.all((blk >= 0.0) & (blk <= 255.0)))

        # Every 2D DCT basis mode has unit Frobenius norm and pairwise zero inner product
        modes = [syn_a["basis_modes"][(u, v)] for u in range(4) for v in range(4)]
        for i, mi in enumerate(modes):
            self.assertAlmostEqual(float(np.sum(mi * mi)), 1.0, places=13)
            for j in range(i + 1, len(modes)):
                self.assertAlmostEqual(float(np.sum(mi * modes[j])), 0.0, places=13)


class TestThinLensEdgeCasesAndDeterminism(unittest.TestCase):
    def test_empty_singleton_sorted_reverse_and_duplicate_inputs(self) -> None:
        empty = THIN_LENS.circle_of_confusion_um(np.array([], dtype=np.float64))
        self.assertEqual(empty.shape, (0,))

        single = THIN_LENS.circle_of_confusion_um(np.array([2.5]), s_focus_m=2.5)
        self.assertEqual(single.shape, (1,))
        self.assertAlmostEqual(float(single[0]), 0.0, places=12)

        z_sorted = np.array([1.2, 2.0, 2.5, 4.0, 8.0, 8.0, 20.0])
        z_rev = z_sorted[::-1]
        c_sorted = THIN_LENS.circle_of_confusion_um(z_sorted)
        c_rev = THIN_LENS.circle_of_confusion_um(z_rev)
        np.testing.assert_allclose(c_rev, c_sorted[::-1], atol=1e-14)
        self.assertEqual(float(c_sorted[4]), float(c_sorted[5]))
        self.assertTrue(np.all(np.isfinite(c_sorted)))
        self.assertTrue(np.all(c_sorted >= 0.0))

    def test_bokeh_plate_bounds_determinism_and_blade_variants(self) -> None:
        p1 = THIN_LENS.render_bokeh_plate(width=128, height=72, n_blades=7)
        p2 = THIN_LENS.render_bokeh_plate(width=128, height=72, n_blades=7)
        self.assertEqual(p1.shape, (72, 128, 3))
        np.testing.assert_array_equal(p1, p2)
        self.assertTrue(np.all(np.isfinite(p1)))
        self.assertTrue(np.all((p1 >= 0.0) & (p1 <= 1.0)))

        for blades in (5, 6, 8):
            pb = THIN_LENS.render_bokeh_plate(width=112, height=63, n_blades=blades)
            self.assertEqual(pb.shape, (63, 112, 3))
            self.assertTrue(np.all(np.isfinite(pb)))
            self.assertTrue(np.all((pb >= 0.0) & (pb <= 1.0)))


class TestSaddleEdgeCasesAndDeterminism(unittest.TestCase):
    def test_loss_array_edge_cases_symmetry_and_curvature(self) -> None:
        empty = SADDLE.loss_fn(np.array([]), np.array([]))
        self.assertEqual(empty.shape, (0,))

        z_sorted = np.array([-2.0, -1.0, 0.0, 0.0, 1.0, 2.0])
        np.testing.assert_allclose(
            SADDLE.loss_fn(z_sorted, z_sorted[::-1]),
            SADDLE.loss_fn(-z_sorted, z_sorted[::-1]),
            atol=1e-14,
        )
        # Saddle curvature: convex in x, concave in y
        eps = 1e-4
        self.assertGreater(float(SADDLE.loss_fn(eps, 0.0)), float(SADDLE.loss_fn(0.0, 0.0)))
        self.assertLess(float(SADDLE.loss_fn(0.0, eps)), float(SADDLE.loss_fn(0.0, 0.0)))

        # Odd gradient symmetry
        gx, gy = SADDLE.grad_fn(1.3, -0.8)
        ngx, ngy = SADDLE.grad_fn(-1.3, 0.8)
        self.assertAlmostEqual(gx, -ngx, places=14)
        self.assertAlmostEqual(gy, -ngy, places=14)

    def test_optimizer_zero_steps_fixed_points_symmetry_and_determinism(self) -> None:
        y_star = math.sqrt(10.0 / 3.0)
        for kind in ("sgd", "heavy_ball", "nesterov"):
            # Zero steps returns initial state only
            t0 = SADDLE.run_optimizer(kind, x0=1.2, y0=0.3, n_steps=0)
            self.assertEqual(t0["x"].shape, (1,))
            self.assertEqual(float(t0["x"][0]), 1.2)
            self.assertEqual(float(t0["y"][0]), 0.3)

            # Exact saddle and exact minimum remain stationary
            t_sad = SADDLE.run_optimizer(kind, x0=0.0, y0=0.0, n_steps=20)
            np.testing.assert_allclose(t_sad["x"], 0.0, atol=1e-15)
            np.testing.assert_allclose(t_sad["y"], 0.0, atol=1e-15)

            t_min = SADDLE.run_optimizer(kind, x0=0.0, y0=y_star, n_steps=20)
            np.testing.assert_allclose(t_min["x"], 0.0, atol=1e-13)
            np.testing.assert_allclose(t_min["y"], y_star, atol=1e-13)

            # Exact determinism and reflection equivariance
            ta = SADDLE.run_optimizer(kind, x0=1.5, y0=0.02, n_steps=40)
            tb = SADDLE.run_optimizer(kind, x0=1.5, y0=0.02, n_steps=40)
            tc = SADDLE.run_optimizer(kind, x0=-1.5, y0=-0.02, n_steps=40)
            for key in ta:
                np.testing.assert_array_equal(ta[key], tb[key])
            np.testing.assert_allclose(tc["x"], -ta["x"], atol=1e-13)
            np.testing.assert_allclose(tc["y"], -ta["y"], atol=1e-13)
            np.testing.assert_allclose(tc["loss"], ta["loss"], atol=1e-13)


class TestDoubleSlitEdgeCasesAndDeterminism(unittest.TestCase):
    def test_empty_singleton_reverse_duplicate_and_linearity(self) -> None:
        empty = DOUBLE_SLIT.slit_field_2d(
            np.array([]), np.array([]), y_center=0.0, slit_width=0.5, wavelength=0.55
        )
        self.assertEqual(empty.shape, (0,))
        self.assertEqual(empty.dtype, np.complex128)

        single = DOUBLE_SLIT.slit_field_2d(
            np.array([10.0]), np.array([0.0]), y_center=0.0, slit_width=0.5, wavelength=0.55
        )
        self.assertEqual(single.shape, (1,))
        self.assertTrue(np.isfinite(single[0]))

        # Mirror symmetry and duplicate equality
        y_vals = np.array([-3.0, -1.0, 0.0, 0.0, 1.0, 3.0])
        x_vals = np.full_like(y_vals, 15.0)
        e_pos = DOUBLE_SLIT.slit_field_2d(x_vals, y_vals, y_center=1.5, slit_width=0.4, wavelength=0.6)
        e_neg = DOUBLE_SLIT.slit_field_2d(x_vals, -y_vals, y_center=-1.5, slit_width=0.4, wavelength=0.6)
        np.testing.assert_allclose(e_pos, e_neg, atol=1e-13)
        self.assertEqual(e_pos[2], e_pos[3])

        # Exact affine interpolation in visibility
        e2 = DOUBLE_SLIT.slit_field_2d(x_vals, y_vals, y_center=-1.5, slit_width=0.4, wavelength=0.6)
        i0 = DOUBLE_SLIT.intensity_with_visibility(e_pos, e2, 0.0)
        i1 = DOUBLE_SLIT.intensity_with_visibility(e_pos, e2, 1.0)
        for v in (0.0, 0.25, 0.6, 1.0):
            iv = DOUBLE_SLIT.intensity_with_visibility(e_pos, e2, v)
            np.testing.assert_allclose(iv, (1.0 - v) * i0 + v * i1, atol=1e-13)
            self.assertTrue(np.all(iv >= -1e-15))

        # Degenerate duplicate and singleton visibility measurements
        self.assertEqual(
            DOUBLE_SLIT.measure_central_visibility(y_vals, np.full_like(y_vals, 3.0)),
            0.0,
        )
        self.assertEqual(
            DOUBLE_SLIT.measure_central_visibility(np.array([0.0]), np.array([2.5])),
            0.0,
        )


class TestFourierDFTEdgeCasesAndDeterminism(unittest.TestCase):
    def test_singleton_constant_linearity_and_star_symmetry(self) -> None:
        # Singleton input
        fs, cs, err = FOURIER.compute_complex_dft(np.array([3.0 + 4.0j]))
        np.testing.assert_array_equal(fs, np.array([0]))
        np.testing.assert_allclose(cs, np.array([3.0 + 4.0j]), atol=1e-15)
        self.assertAlmostEqual(err, 0.0, places=14)

        # Constant (all duplicates) concentrates energy solely in k=0
        z_const = np.full(16, -2.0 + 5.0j, dtype=np.complex128)
        _, c_const, err_const = FOURIER.compute_complex_dft(z_const)
        self.assertAlmostEqual(err_const, 0.0, places=13)
        self.assertAlmostEqual(c_const[0], -2.0 + 5.0j, places=13)
        np.testing.assert_allclose(c_const[1:], 0.0, atol=1e-13)

        # Linearity and reversal energy preservation
        z1 = FOURIER.build_star_contour(40)
        z2 = np.exp(1j * np.linspace(0.0, 2.0 * np.pi, 40, endpoint=False))
        _, c1, _ = FOURIER.compute_complex_dft(z1)
        _, c2, _ = FOURIER.compute_complex_dft(z2)
        _, c_lin, _ = FOURIER.compute_complex_dft(2.5 * z1 - 0.7 * z2)
        np.testing.assert_allclose(c_lin, 2.5 * c1 - 0.7 * c2, atol=1e-13)
        _, c_rev, _ = FOURIER.compute_complex_dft(z1[::-1])
        self.assertAlmostEqual(
            float(np.sum(np.abs(c1) ** 2)),
            float(np.sum(np.abs(c_rev) ** 2)),
            places=13,
        )

        # 5-fold rotational symmetry on M divisible by 5
        step = len(z1) // 5
        np.testing.assert_allclose(
            np.roll(z1, -step),
            z1 * np.exp(1j * 2.0 * np.pi / 5.0),
            atol=1e-12,
        )

    def test_epicycle_and_reconstruction_edge_cases_and_determinism(self) -> None:
        z = FOURIER.build_star_contour(60)
        freqs, coeffs, _ = FOURIER.compute_complex_dft(z)
        order_desc = np.argsort(-np.abs(coeffs))

        # Empty t_grid
        empty_rec = FOURIER.reconstruct_top_n(freqs, coeffs, order_desc, 5, np.array([]))
        self.assertEqual(empty_rec.shape, (0,))

        # Zero modes
        t_vals = np.array([0.0, 0.25, 0.25, 0.75])
        zero_rec = FOURIER.reconstruct_top_n(freqs, coeffs, order_desc, 0, t_vals)
        np.testing.assert_array_equal(zero_rec, np.zeros_like(t_vals, dtype=np.complex128))
        c0, r0 = FOURIER.epicycle_chain(freqs, coeffs, order_desc, 0, 0.3)
        np.testing.assert_array_equal(c0, np.array([0.0 + 0.0j]))
        self.assertEqual(r0.shape, (0,))

        # Permutation invariance (sorted, reverse, duplicate) and determinism
        rec_a = FOURIER.reconstruct_top_n(freqs, coeffs, order_desc, 12, t_vals)
        rec_b = FOURIER.reconstruct_top_n(freqs, coeffs, order_desc, 12, t_vals)
        rec_rev = FOURIER.reconstruct_top_n(freqs, coeffs, order_desc, 12, t_vals[::-1])
        np.testing.assert_array_equal(rec_a, rec_b)
        np.testing.assert_allclose(rec_rev, rec_a[::-1], atol=1e-14)
        self.assertEqual(rec_a[1], rec_a[2])


class TestPreviewMediaMetadata(unittest.TestCase):
    def test_visual_assets_have_valid_headers_and_16_9_aspect_ratio(self) -> None:
        media_files = sorted(
            list((REPO_ROOT / "previews").iterdir()) + list((REPO_ROOT / "assets").iterdir())
        )
        self.assertGreaterEqual(len(media_files), 6)
        for path in media_files:
            data = path.read_bytes()
            self.assertGreater(len(data), 1024, f"Unexpectedly tiny media file: {path}")
            if path.suffix.lower() == ".png":
                self.assertEqual(data[:8], b"\x89PNG\r\n\x1a\n", f"Invalid PNG header: {path}")
                width, height = struct.unpack(">II", data[16:24])
            elif path.suffix.lower() == ".gif":
                self.assertIn(data[:6], (b"GIF87a", b"GIF89a"), f"Invalid GIF header: {path}")
                width, height = struct.unpack("<HH", data[6:10])
            else:
                continue
            self.assertGreater(width, 0)
            self.assertGreater(height, 0)
            self.assertAlmostEqual(width / height, 16.0 / 9.0, places=4, msg=f"Bad aspect: {path}")
            if "_1920x1080" in path.stem:
                self.assertEqual((width, height), (1920, 1080), f"Mismatch in {path.name}")


if __name__ == "__main__":
    unittest.main()
