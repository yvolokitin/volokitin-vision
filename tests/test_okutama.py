import unittest

from tools.audit_okutama import audit


class OkutamaTests(unittest.TestCase):
    def test_geometry_counts_only_visible_valid_boxes_and_same_frame_pairs(self):
        rows = [f'{t} 1 1 11 11 {frame} {lost} 0 0 "Person"' for t, frame, lost in
                [(0, 0, 0), (1, 0, 0), (0, 1, 0), (2, 0, 1)]]
        rows.append('3 1 1 24 11 0 0 0 0 "Person"')
        info = audit(rows, 20, 20, 2, geometry=True)
        self.assertEqual(info["pairs_iou_ge_090"], 1)
        self.assertEqual(info["small_area_lt_1024"], 3)
        self.assertEqual(info["min_area"], 100)
        self.assertEqual(info["max_area"], 100)

    def test_action_columns_and_missing_frames(self):
        rows = ['0 2 3 12 14 0 0 0 1 "Person" "Standing" "Carrying"',
                '0 4 2 21 9 1 0 1 0 "Person"',
                '1 1 2 5 6 1 1 0 0 "Person"']
        info = audit(rows, 20, 20, 3)
        self.assertEqual(info, dict(rows=3, frames=3, frames_with_visible_people=2,
                                    visible=2, lost=1, multiple_actions=1, occluded=1,
                                    interpolated=1, outside_or_invalid=1, frames_without_labels=1))
        with self.assertRaisesRegex(ValueError, "edit lists"):
            audit(rows, 20, 20, 1)
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            audit(rows + rows, 20, 20, 3)
