import unittest
from fractions import Fraction

from oranrl_lab.core import (
    GAINS, MAX_ANT, N_RU, N_UE, antenna_marginal, budget_satisfaction,
    census_stats, evaluate, greedy_savings, heuristic_configs,
    load_scaling, optimal_configs, optimal_power, pareto_frontier,
    power_of, satisfaction_rate, se_of, training_arithmetic,
)


class TestOranRL(unittest.TestCase):
    def test_config_space_size(self):
        total, _ = census_stats()
        self.assertEqual(total, 5 ** 3 * 7 ** 4)
        self.assertEqual(total, 300125)

    def test_feasible_fractions(self):
        _, feas = census_stats()
        self.assertEqual(feas[Fraction(1, 16)][0], Fraction(60421, 300125))
        self.assertEqual(feas[Fraction(1, 4)][0], Fraction(8844, 300125))
        self.assertEqual(feas[Fraction(1, 2)][0], Fraction(716, 300125))

    def test_min_power_ladder(self):
        _, feas = census_stats()
        self.assertEqual(feas[Fraction(1, 16)][1], 9)
        self.assertEqual(feas[Fraction(1, 8)][1], 10)
        self.assertEqual(feas[Fraction(3, 16)][1], 11)
        self.assertEqual(feas[Fraction(1, 4)][1], 12)
        self.assertEqual(feas[Fraction(3, 8)][1], 20)
        self.assertEqual(feas[Fraction(1, 2)][1], 22)

    def test_optimal_is_single_central_ru(self):
        for target, antennas in [(Fraction(1, 16), (0, 1, 0)),
                                 (Fraction(1, 8), (0, 2, 0)),
                                 (Fraction(1, 4), (0, 4, 0))]:
            best, total, found = optimal_configs(target)
            self.assertEqual(total, 256)
            self.assertTrue(all(a == antennas for a, _ in found))

    def test_pareto_cliff(self):
        frontier = pareto_frontier()
        self.assertEqual(frontier[1], (Fraction(9), Fraction(1, 16)))
        self.assertIn((Fraction(12), Fraction(1, 4)), frontier)
        # Vach da: sau 12 phai len 19 moi tang min-SE (bat O-RU thu hai).
        idx = frontier.index((Fraction(12), Fraction(1, 4)))
        self.assertEqual(frontier[idx + 1], (Fraction(19), Fraction(5, 16)))
        self.assertEqual(frontier[-1], (Fraction(32), Fraction(1)))

    def test_all_on_waste(self):
        a, m = heuristic_configs()["all_on_all_assoc"]
        p, ses = evaluate(a, m)
        self.assertEqual(p, 32)
        self.assertEqual(min(ses), 1)
        # Dat target 1/4 chi ton 12: tiet kiem 5/8 cong suat.
        self.assertEqual(Fraction(32 - 12, 32), Fraction(5, 8))

    def test_nearest_assoc_interference(self):
        a, m = heuristic_configs()["all_on_nearest"]
        p, ses = evaluate(a, m)
        self.assertEqual(p, 32)
        self.assertEqual(min(ses), Fraction(1, 6))

    def test_greedy_stuck(self):
        for target, greedy_p, opt_p in [(Fraction(1, 16), 12, 9),
                                        (Fraction(1, 8), 19, 10),
                                        (Fraction(1, 4), 21, 12)]:
            a, m = greedy_savings(target)
            p, ses = evaluate(a, m)
            self.assertEqual(p, greedy_p)
            self.assertTrue(all(s >= target for s in ses))
            self.assertEqual(optimal_power(target), opt_p)
            self.assertGreater(greedy_p, opt_p)

    def test_antenna_marginal_diminishing(self):
        rows = antenna_marginal()
        gains = [r[3] for r in rows[1:]]
        self.assertEqual(gains, [Fraction(1, 12), Fraction(1, 24),
                                 Fraction(1, 40), Fraction(1, 60)])

    def test_load_scaling(self):
        load = load_scaling()
        self.assertEqual(load[1][Fraction(1, 4)], Fraction(15, 2))
        self.assertEqual(load[4][Fraction(1, 4)], 12)
        # Cong suat toi uu tang theo tai nhung duoi tuyen tinh.
        self.assertLess(load[4][Fraction(1, 4)],
                        4 * load[1][Fraction(1, 4)])

    def test_budget_plateau(self):
        best = budget_satisfaction([Fraction(x) for x in (12, 15, 18)])
        self.assertEqual(best[Fraction(12)], Fraction(1, 4))
        self.assertEqual(best[Fraction(15)], Fraction(1, 4))
        self.assertEqual(best[Fraction(18)], Fraction(1, 4))

    def test_satisfaction_rate(self):
        a, m = heuristic_configs()["half_ant_nearest"]
        self.assertEqual(satisfaction_rate(a, m, Fraction(1, 8)), 1)
        self.assertEqual(satisfaction_rate(a, m, Fraction(1, 4)), Fraction(3, 4))

    def test_se_zero_when_ru_off(self):
        self.assertEqual(se_of(0, (0, 0, 0), 7), 0)

    def test_power_components(self):
        # 1 RU bat 1 antenna + fronthaul + 4 UE cloud: 4+1+2+2 = 9.
        self.assertEqual(power_of((0, 1, 0), (2, 2, 2, 2)), 9)

    def test_training_arithmetic(self):
        t = training_arithmetic()
        self.assertEqual(t["remaining_fraction"], Fraction(137, 1000))
        self.assertEqual(t["joint_cost_units"], Fraction(1507, 500))
        self.assertEqual(t["speedup"], Fraction(1000, 137))

    def test_gains_symmetric_center(self):
        self.assertEqual(GAINS[2], (Fraction(1, 4), Fraction(1, 2),
                                    Fraction(1, 4)))
        self.assertEqual((N_RU, MAX_ANT, N_UE), (3, 4, 4))


if __name__ == "__main__":
    unittest.main()
