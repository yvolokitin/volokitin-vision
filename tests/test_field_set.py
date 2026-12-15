"""Known-answer fixtures for the NMS-free CPU Field set decoder."""

from __future__ import annotations

import tempfile
import unittest
from importlib.util import find_spec
from pathlib import Path
from unittest.mock import patch

import numpy as np


@unittest.skipUnless(
    find_spec("torch") and find_spec("torchvision"), "Requires Field extra"
)
class FieldSetTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch

        from benchmarks import field_set, field_set_lab

        cls.model = field_set
        cls.lab = field_set_lab
        cls.t = torch
        cls.addClassCleanup(torch.set_rng_state, torch.get_rng_state())
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)

    def setUp(self):
        self.t.default_generator.manual_seed(124)
        self.rows = np.array(
            [
                [0, 0, 10, 10, 0, 0.91, 0.9],
                [0, 0, 10, 10, 0, 0.91, 0.9],
                [2, 0, 12, 10, 1, 0.8, 0.8],
                [30, 30, 40, 40, 0, 0.7, 0.8],
            ],
            np.float32,
        )

    def test_one_owner_per_instance_per_class_even_at_ties(self):
        m = self.model
        p, _, _ = m.inputs(self.rows, (50, 50))
        truth = [
            {"bbox": [0, 0, 10, 10], "category_id": 3},
            {"bbox": [0, 0, 15, 12], "category_id": 8, "iscrowd": 1},
            {"bbox": [30, 30, 10, 10], "category_id": 3},
        ]
        y = m.ownership(p, p[:, :4], truth, [3, 8])
        np.testing.assert_equal(y, [1.0, 0.0, -1.0, 1.0])
        truth.append({"bbox": [2, 0, 10, 10], "category_id": 8})
        np.testing.assert_equal(
            m.ownership(p, p[:, :4], truth, [3, 8]), [1.0, 0.0, 1.0, 1.0]
        )

    def test_owner_is_first_eligible_even_if_duplicate_localizes_better(self):
        m = self.model
        p = self.rows[:2].copy()
        p[0, 2] = 5
        gt = [{"bbox": [0, 0, 10, 10], "category_id": 3}]
        y = m.ownership(p, p[:, :4], gt, [3])
        np.testing.assert_allclose(y, [0.1, 0.0])

    def test_pool_excludes_other_classes_and_does_not_remove_any_candidate(self):
        m = self.model
        p, boxes, x = m.inputs(self.rows, (50, 50))
        np.testing.assert_allclose(p[:, :4], boxes, atol=1e-5)
        self.assertEqual(x.shape, (4, m.WIDTH))
        self.assertFalse(np.array_equal(x[0], x[1]))
        self.rows[1, 0:4] = [1, 0, 11, 10]
        _, changed, _ = m.inputs(self.rows, (50, 50))
        self.assertGreater(float(changed[0, 0]), 0.0)
        self.assertLess(float(changed[0, 0]), 1.0)
        np.testing.assert_allclose(changed[2:], boxes[2:])

    def test_decoder_never_calls_nms_and_only_caps_final_rank(self):
        m = self.model
        head = m.SetHead()
        with patch.object(self.lab.decode, "nms", side_effect=AssertionError):
            for n in (0, 1, 7, 800):
                raw = np.repeat(self.rows[:1], n, axis=0)
                values = m.variants(head, raw, (50, 50))
                np.testing.assert_array_equal(
                    m.rank(head, raw, (50, 50)), values["rank"]
                )
                for d in values.values():
                    self.assertEqual(d.shape, (min(n, 100), 6))
                    self.assertTrue(np.all(d[1:, 5] <= d[:-1, 5]))
                    self.assertTrue(np.isfinite(d).all())
            with self.assertRaises(ValueError):
                m.variants(head, np.repeat(self.rows[:1], 801, axis=0), (50, 50))

    def test_tiny_fit_separates_duplicate_but_keeps_distinct_object(self):
        t, m = self.t, self.model
        net = m.SetHead()
        opt = t.optim.AdamW(net.parameters(), lr=0.01)
        p, _, x = m.inputs(self.rows, (50, 50))
        y = t.tensor([[1.0, 1.0], [0.0, 0.0], [-1.0, -1.0], [1.0, 1.0]])
        for _ in range(50):
            inputs = net(
                t.from_numpy(x),
                t.from_numpy(p[:, 4]).long(),
                t.from_numpy(p[:, 5] * p[:, 6]),
            )
            cost = m.objective(inputs, y)
            opt.zero_grad(set_to_none=True)
            cost.backward()
            opt.step()
        for name, d in m.variants(net, self.rows, (50, 50)).items():
            if name == "raw":
                continue
            same = d[d[:, 4] == 0]
            self.assertLess(float(same[-1, 5]), 0.1)
            self.assertGreater(float(same[1, 5]), 0.8)
            self.assertEqual(sorted(np.rint(same[:2, 0]).tolist()), [0.0, 30.0])

    def test_checkpoint_roundtrip_and_reject_wrong_parent_or_bytes(self):
        t, lab = self.t, self.lab
        with tempfile.TemporaryDirectory() as work:
            folder = Path(work)
            lab.save(folder / "plan.json", {"test": True})
            net = self.model.SetHead()
            meta = {
                "format": lab.FORMAT,
                "parent": "parent",
                "plan": lab.sha(folder / "plan.json"),
            }
            file = folder / "head.pt"
            t.save({**meta, "state": net.state_dict()}, file)
            lab.save(folder / "fit.json", {**meta, "sha256": lab.sha(file)})
            loaded = lab.restore(folder, "parent")
            for p, q in zip(net.parameters(), loaded.parameters(), strict=True):
                self.assertTrue(t.equal(p, q))
            with self.assertRaisesRegex(ValueError, "metadata"):
                lab.restore(folder, "wrong")
            file.write_bytes(b"corrupt")
            with self.assertRaisesRegex(ValueError, "digest"):
                lab.restore(folder, "parent")

    def test_split_and_pre_registered_decision(self):
        with self.assertRaises(ValueError):
            self.lab.disjoint([1, 3], [2, 3])
        with self.assertRaises(ValueError):
            self.lab.disjoint([3, 3], [4])
        scores = {
            "wide-rank": {"AP": 40.0, "AP_S": 22.0},
            "pool": {"AP": 40.3, "AP_S": 21.5},
            "rank": {"AP": 40.25, "AP_S": 21.9},
        }
        self.assertFalse(self.lab.choose(scores)["go"])
        scores["pool"]["AP_S"] = 21.9
        self.assertTrue(self.lab.choose(scores)["go"])
