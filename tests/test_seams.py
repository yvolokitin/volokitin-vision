import unittest

import numpy as np

from vv.seams import filter_seams


class SeamTests(unittest.TestCase):
    def test_internal_edges_and_order(self):
        boxes = np.array([
            [76, 20, 100, 40, .9],
            [10, 10, 20, 20, .5],
            [60, 20, 116, 40, .9],
            [80, 20, 104, 40, .8],
        ])
        before = boxes.copy()
        for flip in (False, True):
            with self.subTest(flip=flip):
                data = boxes[:, [1, 0, 3, 2, 4]] if flip else boxes
                origins = [(0, 0), (0, 80) if flip else (80, 0)]
                result = filter_seams(data, origins, 100, 180, 180)
                np.testing.assert_array_equal(result, data[[1, 2]])
        np.testing.assert_array_equal(boxes, before)

    def test_thresholds(self):
        small = [76, 10, 96, 20, .8]  # 4 пикселя от правого края
        for large, drop in [
                ([80, 10, 130, 20, .8], True),  # ровно 80%, равный score
                ([81, 10, 130, 20, .9], False),  # 75%
                ([70, 10, 130, 20, .7], False),  # ниже score
                ([70, 10, 100, 20, .9], False),  # только касание
                ([69, 10, 99, 20, .9], False)]:  # нет пересечения с ребром
            with self.subTest(large=large):
                out = filter_seams([small, large], [(0, 0)], 100, 180, 100)
                np.testing.assert_array_equal(out, [large] if drop else [small, large])
        far = [75, 10, 95, 20, .8]
        data = [far, [70, 10, 130, 20, .9]]
        np.testing.assert_array_equal(filter_seams(data, [(0, 0)], 100, 180, 100), data)

    def test_external_edges_and_sparse_grid(self):
        # Рамки у края изображения не должны подавляться.
        data = [[0, 10, 20, 20, .7], [0, 10, 50, 20, .9]]
        np.testing.assert_array_equal(filter_seams(data, [(0, 0)], 100, 100, 100), data)
        # Продолжение ребра за пределами выбранного окна.
        data = [[80, 120, 100, 130, .7], [60, 120, 110, 130, .9]]
        np.testing.assert_array_equal(filter_seams(data, [(0, 0)], 100, 200, 200), data)

    def test_empty_and_equal_area(self):
        self.assertEqual(filter_seams([], [], 100, 200, 200).shape, (0, 5))
        data = [[80, 10, 100, 20, .7], [82, 10, 102, 20, .9]]
        np.testing.assert_array_equal(filter_seams(data, [(0, 0)], 100, 200, 200), data)


if __name__ == "__main__":
    unittest.main()
