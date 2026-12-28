"""Census chinh xac ve dieu phoi tai nguyen O-RAN cell-free massive MIMO.

Lay cam hung tu arXiv:2612.38847 (EACTRL: transformer-based RL cho dieu
phoi chung radio/fronthaul/cloud tiet kiem nang luong). Chi doc abstract;
lab tu hinh thuc hoa mot mang do choi dem vet can duoc, khong tai lap
mo hinh/so do goc. Moi dai luong la Fraction chinh xac tru khi ghi ro float.
"""
from fractions import Fraction
from itertools import product

# Mang do choi: 3 O-RU, moi O-RU 0..4 antenna kich hoat, 4 UE.
N_RU = 3
MAX_ANT = 4
# He so kenh g[ue][ru] (huu ti): UE 0,1 gan RU0/1; UE2 giua; UE3 xa.
GAINS = (
    (Fraction(1), Fraction(1, 4), Fraction(1, 16)),
    (Fraction(1, 4), Fraction(1), Fraction(1, 4)),
    (Fraction(1, 4), Fraction(1, 2), Fraction(1, 4)),
    (Fraction(1, 16), Fraction(1, 4), Fraction(1)),
)
N_UE = len(GAINS)

# Cong suat (don vi tuy y): co dinh theo O-RU bat, theo antenna,
# fronthaul (ONU) theo O-RU co UE gan, xu ly cloud theo UE duoc phuc vu.
P_RU_FIXED = Fraction(4)
P_ANT = Fraction(1)
P_FRONTHAUL = Fraction(2)
P_CLOUD_PER_UE = Fraction(1, 2)


def se_of(ue, antennas, assoc_mask):
    """SE proxy cua UE: tong tren O-RU duoc gan cua a_r * g / (1 + nhieu).

    Nhieu = tong a_r*g cua cac O-RU khong duoc gan (lien ket cheo chua
    triet tieu), chia 4 chuan hoa. Dang huu ti chinh xac.
    """
    signal = sum(antennas[r] * GAINS[ue][r]
                 for r in range(N_RU) if assoc_mask >> r & 1)
    interf = sum(antennas[r] * GAINS[ue][r]
                 for r in range(N_RU) if not (assoc_mask >> r & 1))
    return signal / (4 * (1 + interf))


def power_of(antennas, assoc_masks):
    p = Fraction(0)
    for r in range(N_RU):
        if antennas[r] > 0:
            p += P_RU_FIXED + antennas[r] * P_ANT
            if any(m >> r & 1 for m in assoc_masks):
                p += P_FRONTHAUL
    p += P_CLOUD_PER_UE * len(assoc_masks)
    return p


_SE_CACHE = {}


def se_table(antennas):
    """Bang SE[ue][mask] cho mot cau hinh antenna (cache)."""
    if antennas not in _SE_CACHE:
        _SE_CACHE[antennas] = tuple(
            tuple(se_of(u, antennas, m) for m in range(1 << N_RU))
            for u in range(N_UE))
    return _SE_CACHE[antennas]


def all_configs(n_ue=N_UE):
    """Moi cau hinh: (antennas tuple, assoc masks tuple)."""
    for antennas in product(range(MAX_ANT + 1), repeat=N_RU):
        for masks in product(range(1, 1 << N_RU), repeat=n_ue):
            yield antennas, masks


def evaluate(antennas, masks):
    table = se_table(antennas)
    ses = tuple(table[u][masks[u]] for u in range(len(masks)))
    return power_of(antennas, masks), ses


def optimal_power(se_target, n_ue=N_UE):
    """Cong suat toi thieu dat SE >= target cho moi UE; None neu bat kha thi."""
    best = None
    for antennas, masks in all_configs(n_ue):
        p, ses = evaluate(antennas, masks)
        if all(s >= se_target for s in ses) and (best is None or p < best):
            best = p
    return best


def pareto_frontier(n_ue=N_UE):
    """Bien Pareto (cong suat, min-SE): khong cau hinh nao re hon ma min-SE cao hon."""
    points = set()
    for antennas, masks in all_configs(n_ue):
        p, ses = evaluate(antennas, masks)
        points.add((p, min(ses)))
    frontier = []
    best_se = Fraction(-1)
    for p, s in sorted(points, key=lambda x: (x[0], -x[1])):
        if s > best_se:
            frontier.append((p, s))
            best_se = s
    return frontier


def satisfaction_rate(antennas, masks, se_target):
    _, ses = evaluate(antennas, masks)
    return Fraction(sum(1 for s in ses if s >= se_target), len(ses))


def heuristic_configs():
    """Cac chinh sach co dinh de so voi toi uu."""
    nearest = tuple(1 << max(range(N_RU), key=lambda r: GAINS[u][r])
                    for u in range(N_UE))
    all_assoc = tuple((1 << N_RU) - 1 for _ in range(N_UE))
    return {
        "all_on_nearest": ((MAX_ANT,) * N_RU, nearest),
        "all_on_all_assoc": ((MAX_ANT,) * N_RU, all_assoc),
        "half_ant_nearest": ((2,) * N_RU, nearest),
        "one_ru_off_nearest": ((MAX_ANT, MAX_ANT, 0), nearest),
        "min_ant_nearest": ((1,) * N_RU, nearest),
    }


def greedy_savings(se_target):
    """Leo doi tiet kiem: bat dau all-on/all-assoc, moi buoc giam 1 antenna
    hoac bo 1 lien ket gan neu van dat target, chon buoc tiet kiem nhat."""
    antennas = [MAX_ANT] * N_RU
    masks = [(1 << N_RU) - 1] * N_UE

    def ok(a, m):
        return all(se_of(u, a, m[u]) >= se_target for u in range(N_UE))

    improved = True
    while improved:
        improved = False
        cur_p = power_of(tuple(antennas), tuple(masks))
        best = None
        for r in range(N_RU):
            if antennas[r] > 0:
                a2 = antennas.copy(); a2[r] -= 1
                if ok(a2, masks):
                    p2 = power_of(tuple(a2), tuple(masks))
                    if best is None or p2 < best[0]:
                        best = (p2, ("ant", r))
        for u in range(N_UE):
            for r in range(N_RU):
                if masks[u] >> r & 1 and masks[u] != (1 << r):
                    m2 = masks.copy(); m2[u] &= ~(1 << r)
                    if ok(antennas, m2):
                        p2 = power_of(tuple(antennas), tuple(m2))
                        if best is None or p2 < best[0]:
                            best = (p2, ("assoc", u, r))
        if best is not None and best[0] < cur_p:
            kind = best[1]
            if kind[0] == "ant":
                antennas[kind[1]] -= 1
            else:
                masks[kind[1]] &= ~(1 << kind[2])
            improved = True
    return tuple(antennas), tuple(masks)


_CENSUS_CACHE = None


def census_stats():
    global _CENSUS_CACHE
    if _CENSUS_CACHE is not None:
        return _CENSUS_CACHE
    total = 0
    feasible = {}
    targets = [Fraction(1, 16), Fraction(1, 8), Fraction(3, 16),
               Fraction(1, 4), Fraction(3, 8), Fraction(1, 2)]
    counts = {t: 0 for t in targets}
    min_powers = {t: None for t in targets}
    for antennas, masks in all_configs():
        total += 1
        p, ses = evaluate(antennas, masks)
        m = min(ses)
        for t in targets:
            if m >= t:
                counts[t] += 1
                if min_powers[t] is None or p < min_powers[t]:
                    min_powers[t] = p
    feasible = {t: (Fraction(counts[t], total), min_powers[t]) for t in targets}
    _CENSUS_CACHE = (total, feasible)
    return _CENSUS_CACHE


def antenna_marginal():
    """Gia tri bien cua antenna thu k (k=1..4) khi moi RU cung tang, gan nearest."""
    nearest = heuristic_configs()["all_on_nearest"][1]
    rows = []
    prev = None
    for a in range(MAX_ANT + 1):
        antennas = (a,) * N_RU
        _, ses = evaluate(antennas, nearest)
        rows.append((a, power_of(antennas, nearest), min(ses),
                     None if prev is None else min(ses) - prev))
        prev = min(ses)
    return rows


def load_scaling():
    """Cong suat toi uu theo so UE (1..4 UE dau) o target co dinh."""
    out = {}
    for n in range(1, N_UE + 1):
        out[n] = {t: optimal_power(t, n_ue=n)
                  for t in (Fraction(1, 8), Fraction(1, 4))}
    return out


def training_arithmetic():
    """So hoc tu abstract: 22 cau hinh, giam 86,3% thoi gian huan luyen."""
    saved = Fraction(863, 1000)
    remaining = 1 - saved
    # Neu moi cau hinh rieng ton 1 don vi: tong 22; mot mo hinh chung ton
    # 22*remaining; ti le moi cau hinh duoc phuc vu.
    return {
        "configs": 22,
        "saved_fraction": saved,
        "remaining_fraction": remaining,
        "joint_cost_units": 22 * remaining,
        "per_config_units": remaining,
        "speedup": 1 / remaining,
    }


def optimal_configs(se_target, limit=5):
    """Cac cau hinh dat cong suat toi uu (toi da limit), cung tong so."""
    best = optimal_power(se_target)
    found = []
    total = 0
    for antennas, masks in all_configs():
        p, ses = evaluate(antennas, masks)
        if p == best and all(s >= se_target for s in ses):
            total += 1
            if len(found) < limit:
                found.append((antennas, masks))
    return best, total, found


def budget_satisfaction(budgets):
    """Voi moi ngan sach cong suat: min-SE tot nhat va ti le UE dat 1/4."""
    rows = {}
    best = {b: Fraction(-1) for b in budgets}
    for antennas, masks in all_configs():
        p, ses = evaluate(antennas, masks)
        m = min(ses)
        for b in budgets:
            if p <= b and m > best[b]:
                best[b] = m
    return best
