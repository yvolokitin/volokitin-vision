"""Native supervision, geometry, ablation and offline checkpoint regression tests."""
import argparse
import importlib.util
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np
from PIL import Image

HAS_TORCH = importlib.util.find_spec("torch") is not None
if HAS_TORCH:
    import torch

    from benchmarks import detail09 as experiment
    from benchmarks import detail09_net as network


@unittest.skipUnless(HAS_TORCH, "Requires torch")
class Detail09Tests(unittest.TestCase):
    def setUp(self):
        self.enterContext(torch.random.fork_rng(devices=[]))

    def test_all_shared_parameters_start_identically(self):
        torch.manual_seed(17)
        base = network.CenterNet09("base")
        torch.manual_seed(17)
        detail = network.CenterNet09("detail")
        for key, tensor in base.state_dict().items():
            self.assertTrue(torch.equal(tensor, detail.state_dict()[key]), key)
        self.assertGreater(sum(p.numel() for p in detail.parameters()),
                           sum(p.numel() for p in base.parameters()))

    def test_coincident_centers_keep_adjacent_origins_and_sizes(self):
        boxes = [(60, 59, 70, 71), (63, 61, 67, 69), (68, 61, 72, 69)]
        target = network.encode(boxes, 160)
        np.testing.assert_array_equal(target, network.encode(reversed(boxes), 160))
        decoded = []
        for j, i in zip(*np.where(target[0] == 1), strict=True):
            _, dx, dy, lw, lh = target[:, j, i]
            cx, cy = 4 * (i+.5+dx), 4 * (j+.5+dy)
            rx, ry = 4 * np.exp(lw), 8 * np.exp(lh)
            decoded.append((cx-rx, cy-ry, cx+rx, cy+ry))
        np.testing.assert_allclose(sorted(decoded), boxes, atol=1e-5)
        self.assertEqual(target[0, 16, 17], 1)
        with self.assertRaisesRegex(ValueError, "coincident"):
            network.encode([(60, 59, 70, 71)] * 10, 160)

    def test_hidden_halo_has_no_loss_and_empty_negatives_still_train(self):
        target = torch.from_numpy(network.encode([(0, 0, 4, 8)], 160))[None]
        self.assertFalse(target.any())
        raw = torch.zeros_like(target, requires_grad=True)
        loss = network.objective(raw, target)
        loss.backward()
        self.assertGreater(loss.item(), 0.)
        self.assertGreater(raw.grad[0, 0, 16, 16].item(), 0.)
        self.assertFalse(raw.grad[:, 1:].any())
        self.assertFalse(raw.grad[:, :, :8].any())

    def test_training_prior_supports_sea_extremes_without_changing_uav(self):
        examples = [SimpleNamespace(boxes=[(1, (0, 0, 12, 10)), (1, (0, 0, 480, 364))])]
        prior = network.training_anchor(examples)
        target = network.encode([(-160, -102, 320, 262)], 160, prior)
        self.assertEqual(target[0].sum(), 1)
        np.testing.assert_allclose(target[3:, 20, 20], [2., 2.])
        uav = [SimpleNamespace(boxes=[(1, (0, 0, 2, 5)), (1, (0, 0, 25, 68))])]
        self.assertEqual(network.training_anchor(uav), network.ANCHOR)
        with self.assertRaisesRegex(ValueError, "size range"):
            network.training_anchor(examples + uav)

    def test_large_raw_geometry_remains_bounded(self):
        raw = torch.tensor([[[1000., -1000.]] * 4])
        value = network.geometry(raw)
        self.assertTrue(torch.isfinite(value).all())
        self.assertTrue((value[:, :2].abs() <= 1.5).all())
        self.assertTrue((value[:, 2:].abs() <= network.LIMIT).all())

    def test_decode_clips_frame_and_removes_padding_before_topk(self):
        side = (network.CORE + 2 * network.HALO) // network.STRIDE
        raw = torch.zeros(1, 5, side, side)
        raw[:, 0] = 100.  # Padded region would consume every top rank.
        raw[0, 0, 8, 8] = 0.
        result = list(network._decode(raw, [(384, 0, 385, 1)], 1, 385, 1))
        self.assertEqual(len(result), 1)
        self.assertEqual(result[0].tile_id, 1)
        self.assertEqual(result[0].score, .5)
        self.assertEqual(result[0].xyxy, (382., 0., 385, 1))

    def test_tiled_network_agrees_with_a_full_width_forward_at_the_seam(self):
        torch.manual_seed(42)
        model = network.CenterNet09("detail").eval()
        scene = np.random.default_rng(42).integers(0, 256, (112, 730, 3), dtype=np.uint8)
        _, patches = zip(*network.patches(scene), strict=True)
        left, right = patches
        full = np.concatenate((left[:, :416], right[:, 32:]), axis=1)
        with torch.no_grad():
            combined = model(torch.from_numpy(full).permute(2, 0, 1)[None])
            separate = model(torch.from_numpy(np.stack(patches)).permute(0, 3, 1, 2))
        stitched = torch.cat([separate[i:i+1, :, :, 8:-8] for i in range(2)], -1)
        torch.testing.assert_close(combined[:, :, :, 8:-8], stitched, atol=1e-5, rtol=1e-4)

    def test_reload_validation_is_label_bound_and_does_not_replace_outputs(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        for i, split in enumerate(("train", "valid")):
            folder = root / split
            folder.mkdir()
            Image.new("RGB", (81, 93), (20+i, 30, 40)).save(folder / "source.png")
            data = dict(categories=[dict(id=1, name="person")],
                        images=[dict(id=i, file_name="source.png", width=81, height=93, group_id=split)],
                        annotations=[dict(id=1, category_id=1, image_id=i, bbox=[36, 40, 8, 12])])
            (folder / "_annotations.coco.json").write_text(json.dumps(data))
        args = argparse.Namespace(seed=42, steps=1, variant="detail", dataset=root,
                                  overfit=False, output=root / "fit", device="cpu", reload=None)
        self.assertEqual(experiment.run(args), 0)
        with self.assertRaises(FileExistsError):
            experiment.run(args)
        args.reload = root / "fit/model.pt"
        args.output = root / "replay"
        self.assertEqual(experiment.run(args), 0)
        self.assertEqual((root / "fit/predictions.jsonl").read_bytes(),
                         (root / "replay/predictions.jsonl").read_bytes())
        path = root / "train/_annotations.coco.json"
        data = json.loads(path.read_bytes())
        data["annotations"][0]["bbox"][0] += 1
        path.write_text(json.dumps(data))
        args.output = root / "unexpected"
        with self.assertRaisesRegex(ValueError, "training data"):
            experiment.run(args)
        self.assertFalse(args.output.exists())
