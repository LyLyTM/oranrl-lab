"""In cac bang census cua oranrl-lab (exact Fraction)."""
import time
from fractions import Fraction

from oranrl_lab.core import (
    antenna_marginal, census_stats, evaluate, greedy_savings,
    heuristic_configs, load_scaling, optimal_configs, pareto_frontier,
    training_arithmetic,
)


def main():
    t0 = time.time()
    total, feas = census_stats()
    print(f"== Census {total} cau hinh (5^3 antenna x 7^4 gan UE) ==")
    for target, (frac, p) in feas.items():
        print(f"  SE>={target}: kha thi {frac} (~{float(frac):.2%}), "
              f"cong suat toi thieu {p}")

    print("== Bien Pareto (cong suat, min-SE) ==")
    print("  " + ", ".join(f"({p},{s})" for p, s in pareto_frontier()))

    print("== Cau hinh toi uu ==")
    for target in (Fraction(1, 16), Fraction(1, 8), Fraction(1, 4),
                   Fraction(1, 2)):
        best, n, found = optimal_configs(target, limit=1)
        print(f"  SE>={target}: cong suat {best}, {n} cau hinh toi uu, "
              f"vi du antenna={found[0][0]} gan={found[0][1]}")

    print("== Chinh sach co dinh ==")
    for name, (a, m) in heuristic_configs().items():
        p, ses = evaluate(a, m)
        print(f"  {name}: cong suat {p}, min-SE {min(ses)}")

    print("== Leo doi tiet kiem tu all-on vs toi uu ==")
    for target in (Fraction(1, 16), Fraction(1, 8), Fraction(3, 16),
                   Fraction(1, 4)):
        a, m = greedy_savings(target)
        p, _ = evaluate(a, m)
        print(f"  SE>={target}: greedy {p} (antenna={a}), "
              f"toi uu {feas[target][1]}")

    print("== Gia tri bien antenna (moi RU cung tang, gan nearest) ==")
    for a, p, s, gain in antenna_marginal():
        print(f"  a={a}: cong suat {p}, min-SE {s}, bien {gain}")

    print("== Cong suat toi uu theo tai (so UE) ==")
    for n, row in load_scaling().items():
        print(f"  {n} UE: " + ", ".join(f"SE>={t}: {p}"
                                        for t, p in row.items()))

    t = training_arithmetic()
    print("== So hoc huan luyen (abstract: 22 cau hinh, giam 86,3%) ==")
    print(f"  con lai {t['remaining_fraction']}, chi phi chung "
          f"{t['joint_cost_units']} don vi, speedup {t['speedup']} "
          f"(~{float(t['speedup']):.2f}x)")
    print(f"Tong thoi gian: {time.time() - t0:.1f} giay")


if __name__ == "__main__":
    main()
