import importlib.util
import threading
import unittest
from unittest.mock import patch
import numpy as np
from PIL import Image
from vv import inference04b as live


class GeometryTests(unittest.TestCase):
    def test_exact_contains_internal_and_thresholds(self):
        arr=np.array([[4,4,36,36,.25], [0,0,20,20,.23], [2,2,35.99999,30,.19],
                      [5,10,40.01,30,.20], [3,0,40,30,.25000001], [3,0,40,30,.15],
                      [2,10,30,40,.22],[60,60,100,100,.18],[64.1,64.1,100,100,.18]])
        ids=live.removed_indices(arr, [(0,0),(60,60)],40,(100,100))
        self.assertEqual(ids.tolist(),[0,6,7])
        np.testing.assert_array_equal(live.reject(arr,[(0,0),(60,60)],40,(100,100)),arr[[1,2,3,4,5,8]])
        self.assertEqual(len(live.removed_indices(arr[:0],[(0,0)],40,(100,100))),0)

    def test_any_containing_window_but_not_partial(self):
        arr=np.array([[31,10,55,40,.22],[29,10,55,40,.22]])
        self.assertEqual(live.removed_indices(arr,[(0,0),(30,0)],80,(110,80)).tolist(),[0])

    def test_reassign_after_removing_a_true_positive(self):
        # A previously unmatched box can take the GT of a suppressed detection.
        from vv.replay04b import replay
        row=dict(detections=[[0,10,40,30,.24,0],[0,10,33,30,.23,-1]],
                 origins=[(0,0)],tile=40,tp=1,fp=1)
        result=replay(row,dict(width=80,height=40,boxes=[[0,10,38,20]]))
        self.assertEqual(result['assigned'],[0])
        self.assertEqual((result['stats']['removed_tp'],result['stats']['lost']),(1,0))

    @unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch required for the CPU map worker")
    def test_static_strict_and_cpu_worker(self):
        import torch
        thread=threading.current_thread()
        image=Image.new("RGB",(3840,2160))
        def fake(net,photo):
            self.assertIsNot(thread,threading.current_thread())
            self.assertIsNot(image,photo)
            self.assertTrue(torch.is_inference_mode_enabled())
            return np.ones((12,12))
        def collect(model,rgb,side,origins,batch,t):
            self.assertIs(thread,threading.current_thread())
            return np.empty((0,5)),[len(origins)]
        with patch.object(live,'heatmap',side_effect=fake) as mock,patch.object(live,'collect',side_effect=collect):
            for m in ['grid','six','fixed']:
                live.detect(None,None,image,m,8)
            mock.assert_not_called()
            live.detect(None,None,image,'six_support_edge_thread',8)
            mock.assert_called_once()
            with self.assertRaises(ValueError):
                live.detect(None,None,image,'pilot04_thread',8)
