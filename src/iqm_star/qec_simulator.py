"""Reference vectorized leakage and [[4,2,2]] cycle simulator from NB02."""

from dataclasses import dataclass

import math

import numpy as np

AZ_IDX, AX_IDX = 0, 1
DATA_IDXS = (2, 3, 4, 5)

RES_IDX = 6

_BATCH_SIZE = 250_000

_H_PLANCK = 6.62607015e-34

_K_BOLTZMANN = 1.380649e-23

_Z_95 = 1.959963984540054

CARDINAL_STATES = {
    "00": ("Z", (0, 0, 0, 0), +1.0, +1.0),
    "01": ("Z", (0, 0, 1, 1), +1.0, -1.0),
    "10": ("Z", (0, 1, 0, 1), -1.0, +1.0),
    "11": ("Z", (1, 0, 0, 1), -1.0, -1.0),
    "++": ("X", (0, 0, 0, 0), +1.0, +1.0),
    "+-": ("X", (0, 1, 0, 1), +1.0, -1.0),
    "-+": ("X", (0, 0, 1, 1), -1.0, +1.0),
    "--": ("X", (1, 0, 0, 1), -1.0, -1.0),
}

_PAULI2_TABLE = np.array(
    [((c >> 0) & 1, (c >> 1) & 1, (c >> 2) & 1, (c >> 3) & 1) for c in range(1, 16)],
    dtype=np.uint8,
)

def depol1_p(f_sq_sim: float) -> float:
    return min(1.0, 2.0 * (1.0 - f_sq_sim))

def depol2_move_p(f_m_double: float) -> float:
    return min(1.0, (4.0 / 3.0) * (1.0 - math.sqrt(f_m_double)))

def depol2_cz_p(f_cz: float) -> float:
    return min(1.0, (4.0 / 3.0) * (1.0 - f_cz))

def idle_pauli_probs(t_ns: float, t1_us: float, t2_us: float) -> tuple[float, float, float]:
    if t_ns <= 0.0:
        return (0.0, 0.0, 0.0)
    dt = t_ns * 1e-3
    px = 0.25 * (1.0 - math.exp(-dt / t1_us))
    pz = max(0.0, 0.5 * (1.0 - math.exp(-dt / t2_us)) - px)
    tot = 2.0 * px + pz
    return (px / tot, px / tot, pz / tot) if tot > 1.0 else (px, px, pz)

def thermal_p(freq_ghz: float, temp_mk: float) -> float:
    return math.exp(-(_H_PLANCK * freq_ghz * 1e9) / (_K_BOLTZMANN * temp_mk * 1e-3))

def res_drain_probs(t_us: float, t1_res_us: float, n_init: int) -> np.ndarray:
    probs = np.zeros(4, dtype=float)
    surv = math.exp(-t_us / t1_res_us)
    for k in range(n_init + 1):
        probs[k] = math.comb(n_init, k) * (surv ** k) * ((1.0 - surv) ** (n_init - k))
    return probs

def wilson_ci(successes: int, total: int) -> tuple[float, float]:
    if total <= 0:
        return (math.nan, math.nan)
    p = successes / total
    z2 = _Z_95 * _Z_95
    denom = 1.0 + z2 / total
    center = (p + z2 / (2.0 * total)) / denom
    half = (_Z_95 / denom) * math.sqrt((p * (1.0 - p) + z2 / (4.0 * total)) / total)
    return (max(0.0, center - half), min(1.0, center + half))

def build_cycle_schedule(t_lru_ns=83.0, m_dumps=0, serial_lru=False, extra_wait_ns=0.0,
                         sqg_ns=40.0, move_ns=80.0, cz_ns=80.0, readout_ns=1000.0) -> dict:
    sz_gate_ns = 2.0 * sqg_ns + 2.0 * move_ns + 4.0 * cz_ns
    sx_gate_ns = sz_gate_ns
    az_ro_end = sz_gate_ns + readout_ns
    base_cycle = max(2.0 * readout_ns, sz_gate_ns - sqg_ns + sx_gate_ns)
    ax_ro_end_wrapped = (sz_gate_ns - sqg_ns + sx_gate_ns + readout_ns) - base_cycle
    az_slack = max(0.0, base_cycle - az_ro_end)
    ax_slack = max(0.0, (sz_gate_ns - sqg_ns) - ax_ro_end_wrapped)
    dump_block = m_dumps * (move_ns + t_lru_ns)
    az_ops = (t_lru_ns if (m_dumps > 0 or t_lru_ns > 0.0) else 0.0) + dump_block
    if serial_lru:
        extra_lru = 2.0 * t_lru_ns + dump_block
        dump_fits = False
    else:
        extra_lru = max(max(0.0, az_ops - az_slack), max(0.0, t_lru_ns - ax_slack))
        dump_fits = az_ops <= az_slack + 1e-9
    extra_cycle = extra_lru + extra_wait_ns
    data_windows = tuple(
        (sqg_ns + move_ns + k * cz_ns, (3 - k) * cz_ns + move_ns, move_ns + k * cz_ns,
         (3 - k) * cz_ns + move_ns, (base_cycle - (sz_gate_ns - sqg_ns + sx_gate_ns)) + extra_cycle)
        for k in range(4)
    )
    res_free_start = sz_gate_ns + sx_gate_ns - 2.0 * sqg_ns
    res_end = max(0.0, base_cycle - res_free_start - m_dumps * move_ns) + extra_cycle
    pre_dump_ns = max(0.0, readout_ns - sx_gate_ns + 2.0 * sqg_ns) + t_lru_ns
    return {
        "t_cycle_ns": base_cycle + extra_cycle, "az_slack_ns": az_slack, "ax_slack_ns": ax_slack,
        "az_reset_and_dump_ns": az_ops, "dump_fits_in_slack": dump_fits, "extra_cycle_ns": extra_cycle,
        "pre_dump_ns": pre_dump_ns,
        "az_idle_windows_ns": (4.0 * cz_ns, az_slack + extra_cycle),
        "ax_idle_windows_ns": (ax_slack + extra_cycle, 4.0 * cz_ns),
        "res_idle_windows_ns": (sqg_ns, sqg_ns, res_end),
        "data_idle_windows_ns": data_windows,
    }

@dataclass(frozen=True)
class LeakageParams:
    p_leak_q_ro: float = 0.005
    p_leak_q_cz: float = 0.002
    res_temp_mk: float = 43.0
    p_res_seed: float = 0.0
    seed_split: str = "sx_only"            # "sx_only" or "symmetric" (half after S_Z, half after S_X)
    p_reset_residual: float = 0.005
    p_lru_comp_err: float = 0.0025
    t_lru_ns: float = 83.0
    anc_reset_enabled: bool = False
    data_lru_enabled: bool = False
    t_wait_res_ns: float = 0.0
    m_dumps: int = 0
    ro_mode: str = "table3_shared"         # "table3_shared" or "appg_3state"
    postselect_leaked: bool = False        # Gates 3rd-state |2> flag in BOTH table3_shared and appg_3state
    p_2to1: float = 1.0                    # P(|2> -> 1) when not 3rd-state flagged
    couple_n1_frame: bool = False          # Upper bracket: stray |g,1> before MOVE #1 flips ancilla frame
    twirl_post_ro_anc: bool = False        # True ONLY for Stim parity Test 1; False uses asymmetric physical T1
    cz_q_leak_model: str = "dephase_res"   # "dephase_res" (max detection) or "no_kick" (min detection)
    apply_level_t1: bool = True            # False only for exact T1->inf unit checks
    p_flag_override: float | None = None
    p_leak_q_mv: float = 0.0
    p_leak_q_bg: float = 0.0
    data_t21_factor: float = 2.0

def _apply_depol1(rng, ex, ez, q, p, mask=None):
    if p <= 0.0:
        return
    hit = rng.random(ex.shape[0]) < p
    if mask is not None:
        hit &= mask
    idx = np.flatnonzero(hit)
    if idx.size:
        k = rng.integers(1, 4, size=idx.size)
        ex[idx, q] ^= ((k == 1) | (k == 2)).astype(np.uint8)
        ez[idx, q] ^= ((k == 2) | (k == 3)).astype(np.uint8)

def _apply_pauli1(rng, ex, ez, q, px, py, pz, mask=None):
    tot = px + py + pz
    if tot <= 0.0:
        return
    u = rng.random(ex.shape[0])
    hit = u < tot
    if mask is not None:
        hit &= mask
    idx = np.flatnonzero(hit)
    if idx.size:
        ui = u[idx]
        ex[idx, q] ^= (ui < (px + py)).astype(np.uint8)
        ez[idx, q] ^= (ui >= px).astype(np.uint8)

def _apply_depol2(rng, ex, ez, qa, qb, p, mask=None):
    if p <= 0.0:
        return
    hit = rng.random(ex.shape[0]) < p
    if mask is not None:
        hit &= mask
    idx = np.flatnonzero(hit)
    if idx.size:
        ch = _PAULI2_TABLE[rng.integers(0, 15, size=idx.size)]
        ex[idx, qa] ^= ch[:, 0]; ez[idx, qa] ^= ch[:, 1]
        ex[idx, qb] ^= ch[:, 2]; ez[idx, qb] ^= ch[:, 3]

def _apply_q_t1_th(rng, q_lvl, t_ns, t1_us, p_th, apply_t1=True, ex=None, ez=None, q_idx=None, q2_factor=2.0):
    if not apply_t1 or t_ns <= 0.0:
        return
    dt = t_ns * 1e-3
    p10 = 1.0 - math.exp(-dt / t1_us)
    p21 = 1.0 - math.exp(-q2_factor * dt / t1_us)
    p01 = min(1.0, p_th * p10)
    is2 = q_lvl == 2
    if np.any(is2):
        d2 = is2 & (rng.random(q_lvl.shape[0]) < p21)
        q_lvl[d2] = 1
        if ex is not None and np.any(d2):
            idx = np.flatnonzero(d2)
            ex[idx, q_idx] ^= rng.integers(0, 2, size=idx.size, dtype=np.uint8)
            ez[idx, q_idx] ^= rng.integers(0, 2, size=idx.size, dtype=np.uint8)
    is1 = q_lvl == 1
    if np.any(is1):
        q_lvl[is1 & (rng.random(q_lvl.shape[0]) < p10)] = 0
    if p01 > 0.0:
        is0 = q_lvl == 0
        if np.any(is0):
            q_lvl[is0 & (rng.random(q_lvl.shape[0]) < p01)] = 1

def _apply_post_ro_anc_idle(rng, ex, ez, q_lvl, q_idx, t_ns, t1_us, t2_us, p_th, twirl, apply_t1=True):
    if t_ns <= 0.0:
        return
    if twirl:
        px_a, py_a, pz_a = idle_pauli_probs(t_ns, t1_us, t2_us)
        _apply_pauli1(rng, ex, ez, q_idx, px_a, py_a, pz_a, q_lvl[:, q_idx] < 2)
        _apply_q_t1_th(rng, q_lvl[:, q_idx], t_ns, t1_us, p_th, apply_t1)
        return
    if not apply_t1:
        return
    dt = t_ns * 1e-3
    p10 = 1.0 - math.exp(-dt / t1_us)
    p21 = 1.0 - math.exp(-2.0 * dt / t1_us)
    p01 = min(1.0, p_th * p10)
    col = q_lvl[:, q_idx]
    is2 = col == 2
    is1 = col == 1
    is0 = col == 0
    if np.any(is2):
        d2 = is2 & (rng.random(col.shape[0]) < p21)
        col[d2] = 1
        ex[d2, q_idx] = 1
    if np.any(is1):
        d1 = is1 & (rng.random(col.shape[0]) < p10)
        col[d1] = 0
        ex[d1, q_idx] = 0
    if p01 > 0.0 and np.any(is0):
        u0 = is0 & (rng.random(col.shape[0]) < p01)
        col[u0] = 1
        ex[u0, q_idx] = 1

def _sync_anc_ex_after_reset(ex, ez, q_lvl, q_idx):
    col = q_lvl[:, q_idx]
    ex[col == 0, q_idx] = 0
    ex[col == 1, q_idx] = 1
    ez[:, q_idx] = 0

def _apply_res_t1_th(rng, res_n, t_ns, t1_res_us, p_th_res, apply_t1=True):
    if not apply_t1 or t_ns <= 0.0:
        return
    dt = t_ns * 1e-3
    for n0 in (1, 2, 3):
        idx = np.flatnonzero(res_n == n0)
        if idx.size:
            cdf = np.cumsum(res_drain_probs(dt, t1_res_us, n0))
            cdf[-1] = 1.0
            res_n[idx] = np.minimum(np.searchsorted(cdf, rng.random(idx.size), side="right"), 3).astype(np.uint8)
    p_up = min(1.0, p_th_res * (1.0 - math.exp(-dt / t1_res_us)))
    if p_up > 0.0:
        is0 = res_n == 0
        if np.any(is0):
            res_n[is0 & (rng.random(res_n.shape[0]) < p_up)] = 1

def _apply_res_excess_cz(rng, res_n, t_ns, t1_res_us, apply_t1=True):
    if not apply_t1 or t_ns <= 0.0:
        return
    dt = t_ns * 1e-3
    is2 = res_n == 2
    if np.any(is2):
        res_n[is2 & (rng.random(res_n.shape[0]) < (1.0 - math.exp(-dt / t1_res_us)))] = 1
    is3 = res_n == 3
    if np.any(is3):
        res_n[is3 & (rng.random(res_n.shape[0]) < (1.0 - math.exp(-2.0 * dt / t1_res_us)))] = 2

def _branch(rng, idx, probs, outs, a_lvl, res_n):
    if idx.size == 0:
        return
    arr = np.maximum(np.array(probs, dtype=float), 0.0)
    arr /= arr.sum()
    cdf = np.cumsum(arr); cdf[-1] = 1.0
    pick = np.searchsorted(cdf, rng.random(idx.size), side="right")
    for k, (na, nr) in enumerate(outs):
        m = pick == k
        if np.any(m):
            sel = idx[m]
            a_lvl[sel] = na
            res_n[sel] = nr

def _apply_move_pulse_leakage(rng, a_lvl, p_q_leak):
    """Split nominal full-pulse leakage symmetrically across entry and exit."""
    p_total = min(1.0, max(0.0, p_q_leak))
    p_half = 1.0 - math.sqrt(1.0 - p_total)
    if p_half <= 0.0:
        return
    hit = (a_lvl == 1) & (rng.random(a_lvl.shape[0]) < p_half)
    a_lvl[hit] = 2

def _apply_jc_move(rng, ex, ez, anc_idx, a_lvl, res_n, tbl, p_mv, is_dump=False, couple_n1=False, p_q_leak=0.0):
    if is_dump:
        ex[:, anc_idx] = 0
        ez[:, anc_idx] = 0
    _apply_move_pulse_leakage(rng, a_lvl, p_q_leak)
    a0, r0 = a_lvl.copy(), res_n.copy()
    comp = (a_lvl < 2) & (res_n < 2)
    if np.any(comp):
        idx = np.flatnonzero(comp)
        tx, tz = ex[idx, anc_idx].copy(), ez[idx, anc_idx].copy()
        ex[idx, anc_idx], ez[idx, anc_idx] = ex[idx, RES_IDX], ez[idx, RES_IDX]
        ex[idx, RES_IDX], ez[idx, RES_IDX] = tx, tz
        _apply_depol2(rng, ex, ez, anc_idx, RES_IDX, p_mv, comp)
    if couple_n1:
        # Upper bracket for load MOVE #1: stray |g,1> ruins the stabilizer phase; flipping ez on Res
        # AFTER SWAP #1 transfers through MOVE #2 and SQRT_Y_DAG into a 50/50 random syndrome flip.
        g1 = (a0 == 0) & (r0 == 1)
        if np.any(g1):
            idx_g1 = np.flatnonzero(g1)
            ez[idx_g1, RES_IDX] ^= rng.integers(0, 2, size=idx_g1.size, dtype=np.uint8)
    _branch(rng, np.flatnonzero((a0 == 1) & (r0 == 0)), (tbl["p_e0_to_g1"], 1.0 - tbl["p_e0_to_g1"]), ((0, 1), (1, 0)), a_lvl, res_n)
    _branch(rng, np.flatnonzero((a0 == 0) & (r0 == 1)), (tbl["p_g1_to_e0"], 1.0 - tbl["p_g1_to_e0"]), ((1, 0), (0, 1)), a_lvl, res_n)
    _branch(rng, np.flatnonzero((a0 == 1) & (r0 == 1)), (tbl["p_e1_to_e1"], tbl["p_e1_to_g2"], tbl["p_e1_to_f0"]), ((1, 1), (0, 2), (2, 0)), a_lvl, res_n)
    _branch(rng, np.flatnonzero((a0 == 0) & (r0 == 2)), (tbl["p_g2_to_g2"], tbl["p_g2_to_e1"], tbl["p_g2_to_f0"]), ((0, 2), (1, 1), (2, 0)), a_lvl, res_n)
    pf0_stay = max(0.0, 1.0 - tbl["p_f0_to_e1"] - tbl["p_f0_to_g2"])
    _branch(rng, np.flatnonzero((a0 == 2) & (r0 == 0)), (pf0_stay, tbl["p_f0_to_e1"], tbl["p_f0_to_g2"]), ((2, 0), (1, 1), (0, 2)), a_lvl, res_n)
    _branch(rng, np.flatnonzero((a0 == 1) & (r0 == 2)), (tbl["p_e2_to_e2"], tbl["p_e2_to_g3"], tbl["p_e2_to_f1"]), ((1, 2), (0, 3), (2, 1)), a_lvl, res_n)
    _branch(rng, np.flatnonzero((a0 == 0) & (r0 == 3)), (tbl["p_g3_to_g3"], tbl["p_g3_to_e2"], tbl["p_g3_to_f1"]), ((0, 3), (1, 2), (2, 1)), a_lvl, res_n)

    _apply_move_pulse_leakage(rng, a_lvl, p_q_leak)
    leaked_hit = (a0 >= 2) | (r0 >= 2) | (a_lvl >= 2) | (res_n >= 2)
    if np.any(leaked_hit):
        idx_l = np.flatnonzero(leaked_hit)
        ez[idx_l, RES_IDX] ^= rng.integers(0, 2, size=idx_l.size, dtype=np.uint8)
        ez[idx_l, anc_idx] ^= rng.integers(0, 2, size=idx_l.size, dtype=np.uint8)

def _apply_cz(rng, ex, ez, dq, d_lvl, res_n, p_cz, p_leak_q_cz, cz_q_leak_model="dephase_res"):
    comp = (d_lvl < 2) & (res_n < 2)
    if np.any(comp):
        idx = np.flatnonzero(comp)
        ez[idx, RES_IDX] ^= ex[idx, dq]
        ez[idx, dq] ^= ex[idx, RES_IDX]
        _apply_depol2(rng, ex, ez, RES_IDX, dq, p_cz, comp)
        if p_leak_q_cz > 0.0:
            d_lvl[comp & (rng.random(ex.shape[0]) < p_leak_q_cz)] = 2
    r_lk = (res_n >= 2) & (d_lvl < 2)
    if np.any(r_lk):
        idx_r = np.flatnonzero(r_lk)
        ez[idx_r, dq] ^= rng.integers(0, 2, size=idx_r.size, dtype=np.uint8)
    if cz_q_leak_model == "dephase_res":
        q_lk = d_lvl >= 2
        if np.any(q_lk):
            idx_q = np.flatnonzero(q_lk)
            ez[idx_q, RES_IDX] ^= rng.integers(0, 2, size=idx_q.size, dtype=np.uint8)
    elif cz_q_leak_model != "no_kick":
        raise ValueError(f"Unknown cz_q_leak_model: {cz_q_leak_model!r}")

def _classify_readout(rng, phys_bit, lvl, f_ro, lp: LeakageParams, bounds: dict):
    # Classify outcome BEFORE post-assignment p_leak_q_ro (late-pulse MIST).
    n = phys_bit.shape[0]
    out = phys_bit.copy()
    lk_flag = np.zeros(n, dtype=bool)
    u = rng.random(n)
    if lp.ro_mode == "table3_shared":
        p_err = 1.0 - f_ro
        flip = (lvl < 2) & (u < p_err)
        out[flip] ^= 1
        m2 = lvl >= 2
        if np.any(m2):
            if lp.postselect_leaked:
                p_flag = bounds["2"] if lp.p_flag_override is None else lp.p_flag_override
                lk_flag[m2 & (u < p_flag)] = True
                out[m2 & (u >= p_flag)] = 1
            else:
                out[m2] = (u[m2] < lp.p_2to1).astype(np.uint8)
    elif lp.ro_mode == "appg_3state":
        e0 = 1.0 - bounds["0"]
        e1 = 1.0 - bounds["1"]
        e2 = 1.0 - bounds["2"] if lp.p_flag_override is None else (1.0 - lp.p_flag_override)
        m0 = (lvl < 2) & (phys_bit == 0)
        m1 = (lvl < 2) & (phys_bit == 1)
        m2 = lvl >= 2
        out[m0 & (u < e0)] = 1
        out[m1 & (u < e1)] = 0
        if np.any(m2):
            if lp.postselect_leaked:
                lk_flag[m2 & (u >= e2)] = True
                out[m2 & (u < e2)] = 1
            else:
                out[m2] = (u[m2] < lp.p_2to1).astype(np.uint8)
    else:
        raise ValueError(f"Unknown ro_mode: {lp.ro_mode!r}")
    return out, lk_flag

def _reset_qubit(rng, lvl, p_res, p_th_rst):
    # p_th_rst is scaled to the active reset duration: p_th * (1 - exp(-t_lru / T1)).
    exc = lvl > 0
    if np.any(exc):
        lvl[exc & (rng.random(lvl.shape[0]) >= p_res)] = 0
    if p_th_rst > 0.0:
        lvl[(lvl == 0) & (rng.random(lvl.shape[0]) < p_th_rst)] = 1

def _data_lru(rng, ex, ez, d_lvl, dq, p_res, p_comp_err):
    lk = d_lvl == 2
    if np.any(lk):
        clr = lk & (rng.random(d_lvl.shape[0]) >= p_res)
        d_lvl[clr] = 1
        idx = np.flatnonzero(clr)
        if idx.size:
            ex[idx, dq] ^= rng.integers(0, 2, size=idx.size, dtype=np.uint8)
            ez[idx, dq] ^= rng.integers(0, 2, size=idx.size, dtype=np.uint8)
    if p_comp_err > 0.0:
        _apply_depol1(rng, ex, ez, dq, p_comp_err, ~lk)

def _apply_data_background_leakage(rng, q_lvl, p_per_cycle):
    """Split a phenomenological data leakage rate into two half-cycle opportunities."""
    p_half = min(1.0, max(0.0, p_per_cycle) * 0.5)
    if p_half <= 0.0:
        return
    n_shots = q_lvl.shape[0]
    for q in DATA_IDXS:
        hit = (q_lvl[:, q] < 2) & (rng.random(n_shots) < p_half)
        q_lvl[hit, q] = 2

def _sim_batch(cfg, tbl, lp: LeakageParams, state: str, n_cycles: int, shots: int, seed: int):
    rng = np.random.default_rng(seed)
    basis, prep_bits, exp1_id, exp2_id = CARDINAL_STATES[state]
    t = cfg["timings_ns"]
    sched = build_cycle_schedule(
        t_lru_ns=lp.t_lru_ns if (lp.anc_reset_enabled or lp.m_dumps > 0) else 0.0,
        m_dumps=lp.m_dumps, extra_wait_ns=lp.t_wait_res_ns,
        sqg_ns=t["sqg"], move_ns=t["move"], cz_ns=t["cz"], readout_ns=t["readout"],
    )
    qs = cfg["qubits"]
    bounds = cfg["physics"]["ro_3state_diag_bounds"]
    q_t1 = [q["t1_us"] for q in qs] + [cfg["resonator"]["t1_us"]]
    q_t2 = [q["t2_echo_us"] for q in qs] + [cfg["resonator"]["t2_star_us"]]
    p_sq = [depol1_p(q["f_sq_sim"]) for q in qs]
    p_mv = [depol2_move_p(q["f_m_double"]) for q in qs]
    p_cz = [depol2_cz_p(q["f_cz"]) for q in qs]
    f_ro = [q["f_ro"] for q in qs]
    p_th_q = [thermal_p(q["freq_ghz"], q["temp_mk"]) if lp.apply_level_t1 else 0.0 for q in qs]
    # Active-reset thermal repopulation scaled to t_lru_ns / T1_q.
    p_th_rst_az = p_th_q[AZ_IDX] * (1.0 - math.exp(-lp.t_lru_ns * 1e-3 / q_t1[AZ_IDX]))
    p_th_rst_ax = p_th_q[AX_IDX] * (1.0 - math.exp(-lp.t_lru_ns * 1e-3 / q_t1[AX_IDX]))
    p_th_res = thermal_p(cfg["resonator"]["freq_ghz"], lp.res_temp_mk) if lp.res_temp_mk > 1.0 else 0.0
    p_th_res_lvl = p_th_res if lp.apply_level_t1 else 0.0

    ex = np.zeros((shots, 7), dtype=np.uint8)
    ez = np.zeros((shots, 7), dtype=np.uint8)
    q_lvl = np.zeros((shots, 6), dtype=np.uint8)
    res_n = np.zeros(shots, dtype=np.uint8)

    for i, q in enumerate(qs):
        th = rng.random(shots) < thermal_p(q["freq_ghz"], q["temp_mk"])
        ex[th, i] ^= 1
        if lp.apply_level_t1:
            q_lvl[th, i] = 1
    if p_th_res > 0.0:
        res_n[rng.random(shots) < p_th_res] = 1

    for k, bit in enumerate(prep_bits):
        dq = DATA_IDXS[k]
        if bit == 1:
            _apply_depol1(rng, ex, ez, dq, p_sq[dq])
            if lp.apply_level_t1:
                q_lvl[:, dq] ^= 1
        if basis == "X":
            _apply_depol1(rng, ex, ez, dq, p_sq[dq])

    proj_z = np.zeros(shots, dtype=np.uint8) if basis == "Z" else rng.integers(0, 2, shots, dtype=np.uint8)
    proj_x = rng.integers(0, 2, shots, dtype=np.uint8) if basis == "Z" else np.zeros(shots, dtype=np.uint8)
    kept = np.ones(shots, dtype=bool)
    p_seed_sz = 0.5 * lp.p_res_seed if lp.seed_split == "symmetric" else 0.0
    p_seed_sx = 0.5 * lp.p_res_seed if lp.seed_split == "symmetric" else lp.p_res_seed
    px_r, py_r, pz_r = idle_pauli_probs(t["sqg"], q_t1[RES_IDX], q_t2[RES_IDX])
    res2_mid_sx_sum = 0.0

    for cyc in range(n_cycles):
        _apply_data_background_leakage(rng, q_lvl, lp.p_leak_q_bg)
        # S_Z half-cycle
        az_c = q_lvl[:, AZ_IDX] < 2
        ez[az_c, AZ_IDX] = 0
        if lp.apply_level_t1:
            q_lvl[az_c, AZ_IDX] = rng.integers(0, 2, int(np.sum(az_c)), dtype=np.uint8)
        ex[az_c, AZ_IDX], ez[az_c, AZ_IDX] = ez[az_c, AZ_IDX].copy(), ex[az_c, AZ_IDX].copy()
        _apply_depol1(rng, ex, ez, AZ_IDX, p_sq[AZ_IDX], az_c)

        _apply_pauli1(rng, ex, ez, RES_IDX, px_r, py_r, pz_r)
        _apply_res_t1_th(rng, res_n, t["sqg"], q_t1[RES_IDX], p_th_res_lvl, lp.apply_level_t1)
        if cyc > 0:
            _apply_post_ro_anc_idle(
                rng, ex, ez, q_lvl, AX_IDX, sched["ax_idle_windows_ns"][0],
                q_t1[AX_IDX], q_t2[AX_IDX], p_th_q[AX_IDX], lp.twirl_post_ro_anc, lp.apply_level_t1,
            )

        _apply_jc_move(rng, ex, ez, AZ_IDX, q_lvl[:, AZ_IDX], res_n, tbl, p_mv[AZ_IDX], couple_n1=lp.couple_n1_frame, p_q_leak=lp.p_leak_q_mv)
        for k, dq in enumerate(DATA_IDXS):
            w = sched["data_idle_windows_ns"][k][0]
            px_d, py_d, pz_d = idle_pauli_probs(w, q_t1[dq], q_t2[dq])
            _apply_pauli1(rng, ex, ez, dq, px_d, py_d, pz_d, q_lvl[:, dq] < 2)
            _apply_q_t1_th(rng, q_lvl[:, dq], w, q_t1[dq], p_th_q[dq], lp.apply_level_t1, ex, ez, dq, q2_factor=lp.data_t21_factor)
            _apply_cz(rng, ex, ez, dq, q_lvl[:, dq], res_n, p_cz[dq], lp.p_leak_q_cz, lp.cz_q_leak_model)
        _apply_res_excess_cz(rng, res_n, 4.0 * t["cz"], q_t1[RES_IDX], lp.apply_level_t1)

        px_a, py_a, pz_a = idle_pauli_probs(4.0 * t["cz"], q_t1[AZ_IDX], q_t2[AZ_IDX])
        _apply_pauli1(rng, ex, ez, AZ_IDX, px_a, py_a, pz_a, q_lvl[:, AZ_IDX] < 2)
        _apply_q_t1_th(rng, q_lvl[:, AZ_IDX], 4.0 * t["cz"], q_t1[AZ_IDX], p_th_q[AZ_IDX], lp.apply_level_t1)

        _apply_jc_move(rng, ex, ez, AZ_IDX, q_lvl[:, AZ_IDX], res_n, tbl, p_mv[AZ_IDX], p_q_leak=lp.p_leak_q_mv)
        if p_seed_sz > 0.0:
            sh = (res_n < 3) & (rng.random(shots) < p_seed_sz)
            res_n[sh] = np.minimum(res_n[sh] + 1, 3)

        az_c = q_lvl[:, AZ_IDX] < 2
        ex[az_c, AZ_IDX], ez[az_c, AZ_IDX] = ez[az_c, AZ_IDX].copy(), ex[az_c, AZ_IDX].copy()
        _apply_depol1(rng, ex, ez, AZ_IDX, p_sq[AZ_IDX], az_c)
        _apply_pauli1(rng, ex, ez, RES_IDX, px_r, py_r, pz_r)
        _apply_res_t1_th(rng, res_n, t["sqg"], q_t1[RES_IDX], p_th_res_lvl, lp.apply_level_t1)

        # w2 before S_X SQRT_Y.
        for k, dq in enumerate(DATA_IDXS):
            w = sched["data_idle_windows_ns"][k][1]
            px_d, py_d, pz_d = idle_pauli_probs(w, q_t1[dq], q_t2[dq])
            _apply_pauli1(rng, ex, ez, dq, px_d, py_d, pz_d, q_lvl[:, dq] < 2)
            _apply_q_t1_th(rng, q_lvl[:, dq], w, q_t1[dq], p_th_q[dq], lp.apply_level_t1, ex, ez, dq, q2_factor=lp.data_t21_factor)

        true_sz = ex[:, AZ_IDX] ^ proj_z
        m_az, lk_az = _classify_readout(rng, true_sz, q_lvl[:, AZ_IDX], f_ro[AZ_IDX], lp, bounds)
        kept &= (m_az == 0) & (~lk_az)
        if cyc == 0:
            proj_z[:] = 0
        c_az = q_lvl[:, AZ_IDX] < 2
        if lp.apply_level_t1:
            q_lvl[c_az, AZ_IDX] = true_sz[c_az]
        ex[c_az, AZ_IDX] = true_sz[c_az]
        ez[c_az, AZ_IDX] = 0
        if lp.p_leak_q_ro > 0.0:
            q_lvl[(q_lvl[:, AZ_IDX] < 2) & (rng.random(shots) < lp.p_leak_q_ro), AZ_IDX] = 2

        # S_X half-cycle
        _apply_data_background_leakage(rng, q_lvl, lp.p_leak_q_bg)
        ax_c = q_lvl[:, AX_IDX] < 2
        ez[ax_c, AX_IDX] = 0
        for idx in (AX_IDX, *DATA_IDXS):
            cm = q_lvl[:, idx] < 2
            ex[cm, idx], ez[cm, idx] = ez[cm, idx].copy(), ex[cm, idx].copy()
            _apply_depol1(rng, ex, ez, idx, p_sq[idx], cm)
        if lp.apply_level_t1:
            q_lvl[ax_c, AX_IDX] = rng.integers(0, 2, int(np.sum(ax_c)), dtype=np.uint8)

        _apply_jc_move(rng, ex, ez, AX_IDX, q_lvl[:, AX_IDX], res_n, tbl, p_mv[AX_IDX], couple_n1=lp.couple_n1_frame, p_q_leak=lp.p_leak_q_mv)
        if cyc == n_cycles - 1:
            res2_mid_sx_sum = float(np.sum(res_n >= 2))
        for k, dq in enumerate(DATA_IDXS):
            w = sched["data_idle_windows_ns"][k][2]
            px_d, py_d, pz_d = idle_pauli_probs(w, q_t1[dq], q_t2[dq])
            _apply_pauli1(rng, ex, ez, dq, px_d, py_d, pz_d, q_lvl[:, dq] < 2)
            _apply_q_t1_th(rng, q_lvl[:, dq], w, q_t1[dq], p_th_q[dq], lp.apply_level_t1, ex, ez, dq, q2_factor=lp.data_t21_factor)
            _apply_cz(rng, ex, ez, dq, q_lvl[:, dq], res_n, p_cz[dq], lp.p_leak_q_cz, lp.cz_q_leak_model)
        _apply_res_excess_cz(rng, res_n, 4.0 * t["cz"], q_t1[RES_IDX], lp.apply_level_t1)

        px_a, py_a, pz_a = idle_pauli_probs(sched["ax_idle_windows_ns"][1], q_t1[AX_IDX], q_t2[AX_IDX])
        _apply_pauli1(rng, ex, ez, AX_IDX, px_a, py_a, pz_a, q_lvl[:, AX_IDX] < 2)
        _apply_q_t1_th(rng, q_lvl[:, AX_IDX], sched["ax_idle_windows_ns"][1], q_t1[AX_IDX], p_th_q[AX_IDX], lp.apply_level_t1)

        _apply_jc_move(rng, ex, ez, AX_IDX, q_lvl[:, AX_IDX], res_n, tbl, p_mv[AX_IDX], p_q_leak=lp.p_leak_q_mv)
        if p_seed_sx > 0.0:
            sh = (res_n < 3) & (rng.random(shots) < p_seed_sx)
            res_n[sh] = np.minimum(res_n[sh] + 1, 3)

        for k, dq in enumerate(DATA_IDXS):
            w = sched["data_idle_windows_ns"][k][3]
            px_d, py_d, pz_d = idle_pauli_probs(w, q_t1[dq], q_t2[dq])
            _apply_pauli1(rng, ex, ez, dq, px_d, py_d, pz_d, q_lvl[:, dq] < 2)
            _apply_q_t1_th(rng, q_lvl[:, dq], w, q_t1[dq], p_th_q[dq], lp.apply_level_t1, ex, ez, dq, q2_factor=lp.data_t21_factor)
        for idx in (AX_IDX, *DATA_IDXS):
            cm = q_lvl[:, idx] < 2
            ex[cm, idx], ez[cm, idx] = ez[cm, idx].copy(), ex[cm, idx].copy()
            _apply_depol1(rng, ex, ez, idx, p_sq[idx], cm)

        _apply_post_ro_anc_idle(
            rng, ex, ez, q_lvl, AZ_IDX, sched["az_idle_windows_ns"][1],
            q_t1[AZ_IDX], q_t2[AZ_IDX], p_th_q[AZ_IDX], lp.twirl_post_ro_anc, lp.apply_level_t1,
        )

        if lp.m_dumps > 0:
            pre_ns = sched["pre_dump_ns"]
            px_p, py_p, pz_p = idle_pauli_probs(pre_ns, q_t1[RES_IDX], q_t2[RES_IDX])
            _apply_pauli1(rng, ex, ez, RES_IDX, px_p, py_p, pz_p)
            _apply_res_t1_th(rng, res_n, pre_ns, q_t1[RES_IDX], p_th_res_lvl, lp.apply_level_t1)
            px_i, py_i, pz_i = idle_pauli_probs(lp.t_lru_ns, q_t1[RES_IDX], q_t2[RES_IDX])
            _reset_qubit(rng, q_lvl[:, AZ_IDX], lp.p_reset_residual, p_th_rst_az)
            for _ in range(lp.m_dumps):
                _apply_jc_move(rng, ex, ez, AZ_IDX, q_lvl[:, AZ_IDX], res_n, tbl, p_mv[AZ_IDX], is_dump=True, p_q_leak=lp.p_leak_q_mv)
                _reset_qubit(rng, q_lvl[:, AZ_IDX], lp.p_reset_residual, p_th_rst_az)
                _apply_pauli1(rng, ex, ez, RES_IDX, px_i, py_i, pz_i)
                _apply_res_t1_th(rng, res_n, lp.t_lru_ns, q_t1[RES_IDX], p_th_res_lvl, lp.apply_level_t1)
            _sync_anc_ex_after_reset(ex, ez, q_lvl, AZ_IDX)
            post_ns = max(0.0, sched["az_slack_ns"] + sched["extra_cycle_ns"] - sched["az_reset_and_dump_ns"])
            if post_ns > 0.0:
                px_o, py_o, pz_o = idle_pauli_probs(post_ns, q_t1[RES_IDX], q_t2[RES_IDX])
                _apply_pauli1(rng, ex, ez, RES_IDX, px_o, py_o, pz_o)
                _apply_res_t1_th(rng, res_n, post_ns, q_t1[RES_IDX], p_th_res_lvl, lp.apply_level_t1)
        else:
            re_ns = sched["res_idle_windows_ns"][2]
            px_re, py_re, pz_re = idle_pauli_probs(re_ns, q_t1[RES_IDX], q_t2[RES_IDX])
            _apply_pauli1(rng, ex, ez, RES_IDX, px_re, py_re, pz_re)
            _apply_res_t1_th(rng, res_n, re_ns, q_t1[RES_IDX], p_th_res_lvl, lp.apply_level_t1)

        for k, dq in enumerate(DATA_IDXS):
            w = sched["data_idle_windows_ns"][k][4]
            px_d, py_d, pz_d = idle_pauli_probs(w, q_t1[dq], q_t2[dq])
            _apply_pauli1(rng, ex, ez, dq, px_d, py_d, pz_d, q_lvl[:, dq] < 2)
            _apply_q_t1_th(rng, q_lvl[:, dq], w, q_t1[dq], p_th_q[dq], lp.apply_level_t1, ex, ez, dq, q2_factor=lp.data_t21_factor)
            if lp.data_lru_enabled:
                _data_lru(rng, ex, ez, q_lvl[:, dq], dq, lp.p_reset_residual, lp.p_lru_comp_err)

        true_sx = ex[:, AX_IDX] ^ proj_x
        m_ax, lk_ax = _classify_readout(rng, true_sx, q_lvl[:, AX_IDX], f_ro[AX_IDX], lp, bounds)
        kept &= (m_ax == 0) & (~lk_ax)
        if cyc == 0:
            proj_x[:] = 0
        c_ax = q_lvl[:, AX_IDX] < 2
        if lp.apply_level_t1:
            q_lvl[c_ax, AX_IDX] = true_sx[c_ax]
        ex[c_ax, AX_IDX] = true_sx[c_ax]
        ez[c_ax, AX_IDX] = 0
        if lp.p_leak_q_ro > 0.0:
            q_lvl[(q_lvl[:, AX_IDX] < 2) & (rng.random(shots) < lp.p_leak_q_ro), AX_IDX] = 2

        if lp.anc_reset_enabled:
            if lp.m_dumps == 0:
                _reset_qubit(rng, q_lvl[:, AZ_IDX], lp.p_reset_residual, p_th_rst_az)
                _sync_anc_ex_after_reset(ex, ez, q_lvl, AZ_IDX)
            _reset_qubit(rng, q_lvl[:, AX_IDX], lp.p_reset_residual, p_th_rst_ax)
            _sync_anc_ex_after_reset(ex, ez, q_lvl, AX_IDX)

    branch = rng.integers(0, 2, size=shots, dtype=np.uint8)
    d_bits = np.zeros((shots, 4), dtype=np.uint8)
    for k, dq in enumerate(DATA_IDXS):
        if basis == "X":
            cm = q_lvl[:, dq] < 2
            ex[cm, dq], ez[cm, dq] = ez[cm, dq].copy(), ex[cm, dq].copy()
            _apply_depol1(rng, ex, ez, dq, p_sq[dq], cm)
        phys_bit = ex[:, dq] ^ prep_bits[k] ^ branch
        phys_out, lk_d = _classify_readout(rng, phys_bit, q_lvl[:, dq], f_ro[dq], lp, bounds)
        kept &= ~lk_d
        d_bits[:, k] = phys_out ^ prep_bits[k] ^ branch

    kept &= (np.sum(d_bits, axis=1) & 1) == 0
    surv = int(np.sum(kept))
    if surv == 0:
        s1 = s2 = 0.0
    else:
        d = d_bits[kept]
        if basis == "Z":
            s1 = float(np.sum(exp1_id * (1.0 - 2.0 * (d[:, 0] ^ d[:, 1]))))
            s2 = float(np.sum(exp2_id * (1.0 - 2.0 * (d[:, 0] ^ d[:, 2]))))
        else:
            s1 = float(np.sum(exp1_id * (1.0 - 2.0 * (d[:, 0] ^ d[:, 2]))))
            s2 = float(np.sum(exp2_id * (1.0 - 2.0 * (d[:, 0] ^ d[:, 1]))))

    anc_lk = (q_lvl[:, AZ_IDX] == 2) | (q_lvl[:, AX_IDX] == 2)
    dat_lk = np.any(q_lvl[:, DATA_IDXS] == 2, axis=1)
    res2 = res_n >= 2
    res1 = res_n == 1
    return (
        surv, s1, s2,
        float(np.sum(anc_lk)), float(np.sum(dat_lk)), float(np.sum(res2)), float(np.sum(res1)),
        res2_mid_sx_sum, float(np.sum(dat_lk & kept)), float(np.sum(res2 & kept)),
    )

def simulate_mc(config: dict, move_table: dict, lp: LeakageParams, state: str, n_cycles: int, shots: int, seed: int = 101,
                tag: str = "", label: str = "") -> dict:
    rem, bi, surv = int(shots), 0, 0
    acc = np.zeros(9, dtype=float)
    while rem > 0:
        b = min(rem, _BATCH_SIZE)
        res = _sim_batch(config, move_table, lp, state, int(n_cycles), b, seed + 997 * int(n_cycles) + 17 * bi)
        surv += res[0]
        acc += np.array(res[1:], dtype=float)
        rem -= b; bi += 1
    s1, s2, au, du, r2u, r1u, r2mid, dsv, r2sv = acc
    eta = surv / shots
    ci_lo, ci_hi = wilson_ci(surv, shots)
    _, _, ex1_id, ex2_id = CARDINAL_STATES[state]
    if surv == 0:
        e1 = e2 = eps1 = eps2 = se1 = se2 = d_sv = r2_sv = math.nan
    else:
        e1, e2 = s1 / surv, s2 / surv
        a1, a2 = ex1_id * e1, ex2_id * e2
        eps1 = 0.5 * (1.0 - a1 ** (1.0 / n_cycles)) if a1 > 0 else math.nan
        eps2 = 0.5 * (1.0 - a2 ** (1.0 / n_cycles)) if a2 > 0 else math.nan
        se1 = (0.5 * (a1 ** (1.0 / n_cycles - 1.0) / n_cycles) * math.sqrt(max(0.0, 1.0 - e1 * e1) / surv)) if a1 > 0 else math.nan
        se2 = (0.5 * (a2 ** (1.0 / n_cycles - 1.0) / n_cycles) * math.sqrt(max(0.0, 1.0 - e2 * e2) / surv)) if a2 > 0 else math.nan
        d_sv, r2_sv = dsv / surv, r2sv / surv
    sched = build_cycle_schedule(
        t_lru_ns=lp.t_lru_ns if (lp.anc_reset_enabled or lp.m_dumps > 0) else 0.0,
        m_dumps=lp.m_dumps, extra_wait_ns=lp.t_wait_res_ns,
    )
    return {
        "tag": tag, "label": label, "state": state, "n_cycles": int(n_cycles), "shots": int(shots),
        "survivors": surv, "eta_n": eta, "eta_ci_lo": ci_lo, "eta_ci_hi": ci_hi,
        "exp_l1": e1, "exp_l2": e2, "eps1_eff": eps1, "eps2_eff": eps2, "eps1_se": se1, "eps2_se": se2,
        "p_anc_uncond": au / shots, "p_data_uncond": du / shots, "p_res2_uncond": r2u / shots, "p_res1_uncond": r1u / shots,
        "p_res2_mid_sx": r2mid / shots, "p_data_surv": d_sv, "p_res2_surv": r2_sv,
        "t_cycle_ns": sched["t_cycle_ns"], "az_busy_ns": sched["az_reset_and_dump_ns"],
        "p_res_seed": lp.p_res_seed, "seed_split": lp.seed_split, "ro_mode": lp.ro_mode,
        "p_2to1": lp.p_2to1, "couple_n1": int(lp.couple_n1_frame), "cz_q_leak_model": lp.cz_q_leak_model,
        "twirl_post_ro_anc": int(lp.twirl_post_ro_anc),
        "p_leak_q_mv": lp.p_leak_q_mv, "p_leak_q_bg": lp.p_leak_q_bg,
        "data_t21_factor": lp.data_t21_factor,
    }

def simulate_decision_action(
    config: dict,
    move_table: dict,
    lambda_ro: float,
    lambda_mv: float,
    lambda_bg: float,
    *,
    anc_reset: bool = False,
    data_lru: bool = False,
    dump_m2: bool = False,
    p_res_seed: float = 0.005,
    t_res_mk: float = 43.0,
    shots: int = 250_000,
    n_cycles: int = 10,
    seed: int = 123,
    data_t21_factor: float = 2.0,
) -> tuple[float, float]:
    """Run an NB06 decision case on the canonical NB02 cycle engine.

    ``lambda_ro`` is per ancilla readout event and ``lambda_mv`` is the nominal
    full native MOVE-pulse leakage probability, split across pulse entry/exit.
    ``lambda_bg`` is a per-data-qubit cycle rate split over two half-cycle
    opportunities. The decision
    model is re-based on NB02's cycle schedule and native MOVE transition table.
    """
    params = LeakageParams(
        p_leak_q_ro=lambda_ro,
        p_leak_q_cz=0.0,
        p_leak_q_mv=lambda_mv,
        p_leak_q_bg=lambda_bg,
        res_temp_mk=t_res_mk,
        p_res_seed=p_res_seed,
        p_reset_residual=0.005,
        p_lru_comp_err=0.0025,
        t_lru_ns=83.0,
        anc_reset_enabled=anc_reset or dump_m2,
        data_lru_enabled=data_lru,
        m_dumps=2 if dump_m2 else 0,
        data_t21_factor=data_t21_factor,
    )
    result = simulate_mc(config, move_table, params, "00", n_cycles, shots, seed=seed)
    return float(result["eta_n"]), float(result["eps1_eff"])

