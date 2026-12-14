"""Paired raster, decoding, selection and decision controls for Pilot 12."""
from importlib.util import find_spec
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np
from PIL import Image

from benchmarks import compare12 as c, coverage12, phase12 as p, sources12


def source():
    return dict(x=252., y=248., w=8., h=16., mx=251, my=249, mw=12, mh=14)


def empty():
    return np.zeros((1, len(p.VIEWS), 17, 3, 3, 3, 5), np.float32)


class RasterTests(unittest.TestCase):
    def test_exact_native_and_bilinear_control(self):
        pixels = np.random.default_rng(42).integers(256, size=(512, 512, 3), dtype=np.uint8)
        views = p.render(Image.fromarray(pixels), source())
        np.testing.assert_array_equal(views[p.VIEWS.index("16")], pixels[188:324, 188:324])
        low = Image.fromarray(views[p.VIEWS.index("8")][34:102, 34:102])
        expected = np.asarray(low.resize((136, 136), Image.Resampling.BILINEAR))
        np.testing.assert_array_equal(views[-1], expected)
        self.assertFalse(np.array_equal(views[-1], views[p.VIEWS.index("16")]))
        with self.assertRaises(ValueError):
            p.render(Image.fromarray(pixels), dict(source(), x=0))

    def test_integer_translations_include_only_one_full_stride_control(self):
        grid = np.zeros((136, 136, 3), dtype=np.uint8)
        grid[68, 68] = (1, 2, 3)
        translated = p.crops(grid)
        self.assertEqual(len(set(p.PHASES)), 16)
        self.assertEqual(len(translated), 17)
        for (x, y), rgb in zip(p.POSITIONS, translated, strict=True):
            self.assertTupleEqual(tuple(rgb[64+y, 64+x]), (1, 2, 3))
            self.assertEqual(rgb.sum(), 6)

    def test_source_geometry_at_two_scales(self):
        a, b = c.targets([source()])
        i = p.VIEWS.index("8")
        np.testing.assert_array_equal(a[0, i], [0, 0, 4, 8])
        np.testing.assert_array_equal(b[0, i], [.5, 0, 6, 7])
        np.testing.assert_array_equal(b[0, -1], [1, 0, 12, 14])
        np.testing.assert_array_equal(a[0, -1], a[0, p.VIEWS.index("16")])

    def test_stride_guard_checks_side_controls_and_nonfinite_data(self):
        values = empty()
        self.assertEqual(p.stride_error(values), 0)
        values[0, 1, -1, 2, 0, 0, 4] = 2.e-4
        with self.assertRaises(ValueError):
            p.stride_error(values)
        values[0, 1, 3, 1, 0, 0, 1] = np.nan
        with self.assertRaisesRegex(ValueError, "Nonfinite"):
            p.stride_error(values)

    @unittest.skipUnless(find_spec("torch"), "needs torch")
    def test_extraction_uses_row_first_and_translates_full_control(self):
        import torch
        raw = torch.arange(17*5*32**2, dtype=torch.float32).reshape(17, 5, 32, 32)
        areas = p.neighborhoods(raw)
        for k, shift in enumerate((0, -6, 6)):
            self.assertEqual(areas[3, k, 0, 2, 4], raw[3, 4, 15, 17+shift].item())
            self.assertEqual(areas[-1, k, 0, 2, 4], raw[-1, 4, 16, 18+shift].item())


class MatchingTests(unittest.TestCase):
    def test_containment_tangent_and_half_threshold(self):
        a = np.array([0., 0., 6., 12.])
        b = np.array([[0, 0, 3, 6], [6, 0, 6, 12], [2, 0, 6, 12], [0, 0, 6, 12]])
        np.testing.assert_allclose(c.overlap(a, b), [.25, 0, .5, 1])

    def test_exact_offsets_all_phases(self):
        values = empty()
        for i, (x, y) in enumerate(p.PHASES):
            values[0, :, i, :, 1, 1, 0] = 3
            values[0, :, i, :, 1, 1, 1:3] = 1.5*np.arctanh((np.array([x, y])-2)/6)
        result = c.measure(values, [source()])
        np.testing.assert_allclose(result["iou"][0, -1], 1, atol=1e-6)
        self.assertTrue(result["hit"][0, -1].all())
        self.assertTrue(result["fixed"][0, -1].all())
        self.assertTrue(result["left"][0, -1].all())
        self.assertTrue(result["right"][0, -1].all())
        self.assertFalse(result["hit"][0, p.VIEWS.index("8")].any())

    def test_best_score_differs_from_best_overlap(self):
        values = empty()
        idx = p.PHASES.index((2, 2))
        result = c.measure(values, [source()])
        self.assertEqual(result["cell"][0, -1, idx], 0)  # row-major tie
        self.assertFalse(result["hit"][0, -1, idx])
        self.assertTrue(result["any_hit"][0, -1, idx])
        values[:, :, :, 0, :, :, 0] = -5
        values[:, :, :, 0, 1, 1, 0] = -2
        result = c.measure(values, [dict(source(), mx=256)])
        self.assertTrue(result["hit"][0, -1, idx])
        self.assertFalse(result["mask_hit"][0, -1, idx])
        self.assertFalse(result["left"][0, -1, idx])
        self.assertFalse(result["fixed"][0, -1, idx])

    def test_stages_can_only_lose_coverage(self):
        box = (100., 100., 108., 112.)
        grid = np.zeros((64, 960, 4))
        grid[26, 26] = box
        present, absent = np.array([box]), np.empty((0, 4))
        flags = list(coverage12.coverage(box, grid, (48, 96), [present, absent, absent], 3840))
        self.assertEqual(len(flags), 33)
        self.assertEqual(sum(f["dense"] for f in flags), 1)
        self.assertEqual(flags[0]["top100_tile"], 1)
        self.assertEqual(flags[0]["nms"], 0)
        with self.assertRaises(ValueError):
            list(coverage12.coverage(box, grid, (48, 96), [absent, present, absent], 3840))


class ProtocolTests(unittest.TestCase):
    def rows(self):
        return [dict(seed=s, group=g, view=v, hit=.5 if v=="16" else .4,
                     adjusted=.2 if v=="16" else .15, switched=.25)
                for s in p.SEEDS for g in ("all", *sources12.GROUPS) for v in p.VIEWS]

    def test_margins_and_full_frame_confirmation(self):
        self.assertTrue(all(v["passed"] for v in c.decide(self.rows(), 1).values()))
        self.assertFalse(c.decide(self.rows(), 0)["phase"]["passed"])
        rows = self.rows()
        for r in rows:
            if r["seed"] != 42 and r["group"] == "uav-residential" and r["view"] == "16":
                r["adjusted"] = .15
        self.assertFalse(c.decide(rows, 1)["scale"]["passed"])
        with self.assertRaises(ValueError):
            c.decide(rows[:-1]+[rows[0]], 1)

    def test_two_sites_must_agree_at_the_same_height(self):
        rows = self.rows()
        for r in rows:
            if (r["group"], r["view"]) in (("uav-residential", "16"), ("uav-lakeside", "8")):
                r["switched"] = .24
        self.assertFalse(c.decide(rows, 2)["phase"]["passed"])

    def test_recorded_translations_checked_per_frame(self):
        frame = SimpleNamespace(image_id=1, boxes=[(1, (20, 15, 99., 50))], width=100, height=60)
        correct = dict(image_id=1, x=-1, y=2, dropped=0)
        c.check_shifts([frame], [correct], 3, 2)
        for changes in ([], [dict(correct, x=3)], [dict(correct, dropped=1)], [dict(correct, image_id=2)]):
            with self.assertRaises(ValueError):
                c.check_shifts([frame], changes, 3, 2)

    def test_reject_changed_resampling(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            (folder/"manifest.json").write_text(json.dumps(dict(
                format="vv-phase12/1", sources=p.SOURCES, pixels="changed")))
            with self.assertRaisesRegex(ValueError, "Incompatible"):
                list(c.read_runs(folder))

    def test_abort_leaves_no_partial_run(self):
        def fail(stage):
            (stage/"incomplete").touch()
            raise ValueError("aborted")
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)/"run"
            with self.assertRaises(ValueError):
                p.new_folder(out, fail)
            self.assertFalse(out.exists())
            out.mkdir()
            with self.assertRaises(FileExistsError):
                p.new_folder(out, fail)
