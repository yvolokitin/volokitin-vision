"""Paired non-regression and stability checks for Pilot 13."""
import unittest

from benchmarks import compare13 as c


class DecisionTests(unittest.TestCase):
    def cases(self):
        full, local = [], []
        for seed in c.p.SEEDS:
            for site in c.GROUPS:
                for method in c.METHODS:
                    row = dict(seed=seed, group=site, method=method, pair_hit=.2 if method=="control" else .21, hit=.3)
                    full.append(dict(**row, ap_small=.001, small_tp_at_limit=.25))
                    local.extend(dict(**row, view=v) for v in c.p.VIEWS)
        return full, local

    def test_persistent_misses_cannot_win(self):
        rates = c.success([0, 1, 2, 16])
        self.assertAlmostEqual(rates["hit"], 19/64)
        self.assertAlmostEqual(rates["pair_hit"], (240+2)/960)
        self.assertEqual((rates["never"], rates["sometimes"], rates["always"]), (1, 2, 1))
        self.assertEqual(c.success([0, 0, 0])["pair_hit"], 0.)
        full, local = self.cases()
        for row in full:
            row.update(hit=0., pair_hit=0.)
        self.assertFalse(c.decision(full, local)["advance"])
        for bad in ([], [-1], [17], [9.5]):
            with self.assertRaises(ValueError):
                c.success(bad)

    def test_real_gain_requires_both_hits_and_pairs_same_seed(self):
        full, local = self.cases()
        self.assertTrue(c.decision(full, local)["advance"])
        for r in full:
            if r["method"] == "consistent" and r["group"] == c.SITES[0]:
                if r["seed"] == 42:
                    r["hit"] = .29
                if r["seed"] == 17:
                    r["pair_hit"] = .2
        verdict = c.decision(full, local)
        self.assertFalse(verdict["advance"])
        self.assertEqual(verdict["comparisons"][0]["passes"], 1)

    def test_equal_counts_in_another_order_cannot_pass(self):
        full, local = self.cases()
        k = [2]*5+[7]*26
        base = c.success(k)
        self.assertEqual(base, c.success(list(reversed(k))))
        self.assertAlmostEqual(base["disagreement"], 2*(base["hit"]-base["pair_hit"]))
        for r in local:
            if r["view"] == "8" and r["group"] == c.SITES[0]:
                r["hit"] = base["hit"]
                r["pair_hit"] = base["pair_hit"]+(1e-16 if r["method"] == "consistent" else 0)
        self.assertFalse(c.decision(full, local)["advance"])

    def test_two_seeds_per_site_and_height(self):
        full, local = self.cases()
        chosen = [r for r in local if r["method"] == "consistent"
                  and r["group"] == c.SITES[1] and r["view"] == "8"]
        chosen[0]["pair_hit"] = .1
        self.assertTrue(c.decision(full, local)["advance"])
        chosen[1]["pair_hit"] = .1
        self.assertFalse(c.decision(full, local)["advance"])

    def test_quality_constraints_remain_binding(self):
        for metric, group in (("ap_small", c.SITES[1]), ("ap_small", "all"), ("small_tp_at_limit", "all")):
            full, local = self.cases()
            for r in full:
                if r["method"] == "consistent" and r["group"] == group and r["seed"] != 42:
                    r[metric] = 0
            self.assertFalse(c.decision(full, local)["advance"])

    def test_missing_duplicate_and_nonfinite_results_rejected(self):
        full, local = self.cases()
        with self.assertRaises(ValueError):
            c.decision(full[:-1], local)
        with self.assertRaises(ValueError):
            c.decision(full, local[:-1]+[local[0]])
        full[0]["ap_small"] = float("nan")
        with self.assertRaises(ValueError):
            c.decision(full, local)

    def test_coverage_includes_exactly_32_control_shifts_per_label(self):
        rows = [dict(frame=1, annotation=f"{group}-{i}", group=group, shift=shift, dx="0", dy="0",
                     dense=1, top100_tile=int(shift==0), nms=0, top500_frame=0)
                for group in c.SITES for i in range(c.TINY[group]) for shift in c.geometry10.SHIFTS]
        spec = dict(seed=42, method="control")
        result = list(c.coverage_rows(spec, rows))
        self.assertEqual(result[0]["shifted"], 127)
        self.assertEqual(result[1]["difference"], 127)
        for broken in (rows[:-1], rows+[rows[-1]], [dict(rows[0], dense=0)]+rows[1:]):
            with self.assertRaises(ValueError):
                list(c.coverage_rows(spec, broken))
