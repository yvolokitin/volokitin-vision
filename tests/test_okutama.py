import unittest

from tools.audit_okutama import audit


class OkutamaTests(unittest.TestCase):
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
