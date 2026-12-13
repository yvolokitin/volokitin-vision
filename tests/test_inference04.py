import unittest
from unittest.mock import patch
from types import SimpleNamespace
import numpy as np
from PIL import Image
from vv import inference04 as live
from vv.dynamic import choose_crops


class TestGeometry(unittest.TestCase):
    def test_six_and_full_coverage_both_orientations(self):
        for size in [(3840,2160),(2160,3840)]:
            heat=np.zeros((68,120))
            for key,expected in [('six',1408),('pilot04',1408),('pilot02',1536)]:
                side,origins=live.plan04(key,*size,heat)
                self.assertEqual(side,expected)
                self.assertEqual(len(set(origins)),6)
                covered=np.zeros(size[::-1],bool)
                for x,y in origins:covered[y:y+side,x:x+side]=True
                self.assertTrue(covered.all())

    def test_strong_equality_and_boundary(self):
        for w,h in [(3840,2160),(2160,3840)]:
            for n in (12,13,35):
                heat=np.zeros((68,120),dtype='f')
                heat.flat[:n]=1
                for m in ['pilot02','pilot04','pilot04_strict']:
                    self.assertEqual(live.plan04(m,w,h,heat),choose_crops(heat,w,h))
        self.assertEqual(live.plan04('pilot04',3800,2100,np.zeros((68,120)))[0],1088)

    def test_arbitrary_tail_and_shifts_not_padded(self):
        calls=[]
        def predict(images,threshold):
            self.assertIsInstance(images,list)
            calls.append(len(images))
            return [SimpleNamespace(data={},class_id=np.array([3,5]),confidence=np.array([.7,.3]),
                      xyxy=np.array([[1,2,6,7],[1,1,2,2]])) for im in images]
        rgb=Image.new('RGB',(100,80))
        origins=[(10*i,5*i) for i in range(9)]
        raw,sizes=live.collect(SimpleNamespace(predict=predict),rgb,10,origins,4,.25)
        self.assertEqual(calls,[4,4,1])
        self.assertEqual(sizes,calls)
        self.assertEqual(raw[:,:2].tolist(),[[x+1,y+2] for x,y in origins])
        self.assertEqual(len(live.nms(raw)),9)

    def test_barriers_around_work(self):
        events=[]
        with patch.object(live,'detect',side_effect=lambda *args:events.append('detect')):
            live.measure(None,None,lambda:events.append('sync'),None,'grid',8)
        self.assertEqual(events,['sync','detect','sync'])
