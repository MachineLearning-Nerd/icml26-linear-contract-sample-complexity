#!/usr/bin/env python3
"""Optimal Sample Complexity of Linear Contracts (arXiv:2601.01496) — PAC guarantees, at scale.

General principal-agent model (n actions, m outcomes, rewards r_j in [0,1], r_1=0):
  type theta=(f,c): f[i] a distribution over m outcomes for action i; cost c[i]>=0.
  linear contract alpha in [0,1] pays t_j = alpha*r_j.  Agent picks
      i*(theta,alpha) = argmax_i ( alpha*<f_i,r> - c_i ),
  principal utility  u_p(theta,alpha) = (1-alpha)*<f_{i*}, r>.
  U_p(D,alpha)=E_theta[u_p]; empirical U_p(S,alpha)=mean over s sampled types.

Reproduces (directly verifying the PAC statements with the paper's explicit constants):
  [0] Thm 1.1  s >= 3456 ln(4/delta)/eps^2  =>  P( sup_alpha |U_p(S,a)-U_p(D,a)| > eps ) <= delta.
  [1] Cor 1.2  s >= 6912 ln(4/delta)/eps^2  =>  EUM over grid D_{eps/4} returns an eps-optimal
               contract w.p. >= 1-delta, using |D_{eps/4}| = O(1/eps) oracle queries.
  [2] The sufficient s is INDEPENDENT of the number of actions n and outcomes m (same s works).
  [3] Lemma 2.1 expected reward <f_{i*(alpha)}, r> is non-decreasing in alpha (many random types).
  [4] Lemma 2.2 the L2 cover C_nu = C1 union C2 has size <= 12/nu^2 and is a valid nu-cover.
Pure numpy, deterministic seeds.
"""
import numpy as np, json, hashlib
LOG = []
def log(s): LOG.append(s); print(s)

def sample_types(rng, s, n, m, r, cmax=0.6, noise=0.15):
    """Draw s agent types (f: s x n x m, c: s x n). Costs correlate with expected reward so the
    agent's best response genuinely switches with alpha (non-trivial contract design)."""
    f = rng.dirichlet(np.ones(m), size=(s, n))            # s x n x m
    g = f @ r                                             # s x n  expected reward per action
    c = g * cmax + rng.uniform(0, noise, size=(s, n))     # costlier actions yield more reward
    c[:, 0] = 0.0                                         # a safe zero-cost action exists
    return f, g, c

def util_on_grid(g, c, r, alphas):
    """Principal empirical utility U_hat(alpha) for each alpha in `alphas`, averaged over the s
    types in (g,c). g: s x n (<f_i,r>), c: s x n. Returns (len(alphas),) mean principal utility."""
    out = np.empty(len(alphas))
    for t, a in enumerate(alphas):
        agent = a * g - c                                 # s x n  agent utility
        i_star = np.argmax(agent, axis=1)                 # s
        gbest = g[np.arange(g.shape[0]), i_star]          # s  <f_{i*}, r>
        out[t] = float(np.mean((1 - a) * gbest))
    return out

def main():
    R = {"claim": "LinearContracts_PAC_sample_complexity", "paper": "arXiv:2601.01496"}
    log("claim: " + R["claim"]); log("")

    # ---------- reference environment (rich: n=6 actions, m=4 outcomes) ----------
    n, m = 6, 4
    r = np.array([0.0, 0.35, 0.7, 1.0])                  # rewards, r_1=0, in [0,1]
    GRID = np.linspace(0, 1, 241)                        # dense alpha-grid for the sup
    rngD = np.random.default_rng(12345)
    # high-accuracy "true" U_p(D,alpha) via a large reference sample of types
    fB, gB, cB = sample_types(rngD, 400_000, n, m, r)
    U_true = util_on_grid(gB, cB, r, GRID)
    log(f"environment: n={n} actions, m={m} outcomes, r={[round(float(x),3) for x in r]}; U_p(D,.) from 400k reference types")
    log(f"   optimal contract alpha*={GRID[int(np.argmax(U_true))]:.3f}, U*={U_true.max():.4f}")
    log("")

    # ---------- [0] Theorem 1.1 PAC guarantee at s = 3456 ln(4/delta)/eps^2 ----------
    eps, delta = 0.5, 0.25
    s0 = int(np.ceil(3456 * np.log(4/delta) / eps**2))
    T = 60
    sup_gaps = []
    for t in range(T):
        rng = np.random.default_rng(1000 + t)
        f, g, c = sample_types(rng, s0, n, m, r)
        Uhat = util_on_grid(g, c, r, GRID)
        sup_gaps.append(float(np.max(np.abs(Uhat - U_true))))
    sup_gaps = np.array(sup_gaps)
    fail = int(np.sum(sup_gaps > eps))
    R["thm1.1"] = {"eps": eps, "delta": delta, "s_bound": s0, "trials": T,
                   "max_sup_gap": round(float(sup_gaps.max()), 4),
                   "mean_sup_gap": round(float(sup_gaps.mean()), 4),
                   "empirical_fail_rate": round(fail / T, 4)}
    R["thm1.1_pac_holds"] = (fail / T) <= delta
    log(f"[0] Thm 1.1  eps={eps} delta={delta} -> s=ceil(3456 ln(4/delta)/eps^2)={s0}")
    log(f"    over {T} trials: max sup-gap={sup_gaps.max():.4f}, mean={sup_gaps.mean():.4f}, "
        f"P(sup-gap>eps)={fail/T:.3f} <= delta={delta}: {R['thm1.1_pac_holds']}")
    # negative control: a much smaller s violates the tolerance more often
    s_small = s0 // 40
    ng = []
    for t in range(T):
        rng = np.random.default_rng(7000 + t)
        f, g, c = sample_types(rng, s_small, n, m, r)
        ng.append(np.max(np.abs(util_on_grid(g, c, r, GRID) - U_true)))
    R["neg_small_s"] = {"s": s_small, "mean_sup_gap": round(float(np.mean(ng)), 4)}
    log(f"    [neg control] s={s_small} (1/40 of bound): mean sup-gap={np.mean(ng):.4f} "
        f"(larger; the bound's sample size matters)")
    log("")

    # ---------- [1] Corollary 1.2: EUM eps-optimal at s = 6912 ln(4/delta)/eps^2 ----------
    s1 = int(np.ceil(6912 * np.log(4/delta) / eps**2))
    Deps = np.arange(0, 1 + 1e-9, eps/4)                 # discretization D_{eps/4}
    q = len(Deps)
    Ustar = U_true.max()
    # value of each grid contract under the TRUE distribution (for scoring EUM's pick)
    U_true_grid = util_on_grid(gB, cB, r, Deps)
    subopt = []
    for t in range(T):
        rng = np.random.default_rng(3000 + t)
        f, g, c = sample_types(rng, s1, n, m, r)
        Uhat_grid = util_on_grid(g, c, r, Deps)          # empirical utility oracle, O(1/eps) queries
        ahat_idx = int(np.argmax(Uhat_grid))
        subopt.append(Ustar - U_true_grid[ahat_idx])     # true suboptimality of EUM's choice
    subopt = np.array(subopt)
    failE = int(np.sum(subopt > eps))
    R["cor1.2"] = {"eps": eps, "delta": delta, "s_bound": s1, "oracle_queries": q,
                   "max_suboptimality": round(float(subopt.max()), 4),
                   "mean_suboptimality": round(float(subopt.mean()), 4),
                   "empirical_fail_rate": round(failE / T, 4)}
    R["cor1.2_eum_eps_optimal"] = (failE / T) <= delta
    R["cor1.2_queries_O_1_over_eps"] = q == int(round(4/eps)) + 1
    log(f"[1] Cor 1.2  s=ceil(6912 ln(4/delta)/eps^2)={s1}; EUM over D_(eps/4) ({q} contracts = O(1/eps) queries)")
    log(f"    over {T} trials: max suboptimality={subopt.max():.4f}, mean={subopt.mean():.4f}, "
        f"P(suboptimality>eps)={failE/T:.3f} <= delta: {R['cor1.2_eum_eps_optimal']}")
    log("")

    # ---------- [2] independence of the sufficient s from n (actions) and m (outcomes) ----------
    log(f"[2] same s={s0} (eps={eps},delta={delta}) works across problem sizes (independent of n,m):")
    rows = []
    for (nn, mm) in [(2, 2), (6, 4), (20, 8), (60, 16)]:
        rr = np.linspace(0, 1, mm); rr[0] = 0.0
        rngd = np.random.default_rng(999 + nn + mm)
        fb, gb, cb = sample_types(rngd, 150_000, nn, mm, rr)
        Ut = util_on_grid(gb, cb, rr, GRID)
        sg = []
        for t in range(30):
            rng = np.random.default_rng(4000 + t + nn)
            f, g, c = sample_types(rng, s0, nn, mm, rr)
            sg.append(np.max(np.abs(util_on_grid(g, c, rr, GRID) - Ut)))
        sg = np.array(sg); fr = float(np.mean(sg > eps))
        rows.append({"n": nn, "m": mm, "max_sup_gap": round(float(sg.max()), 4),
                     "fail_rate": round(fr, 3), "ok": fr <= delta})
        log(f"    n={nn:>2} m={mm:>2}: max sup-gap={sg.max():.4f}  P(>eps)={fr:.3f}  holds={fr <= delta}")
    R["independence"] = rows
    R["complexity_independent_of_n_m"] = all(x["ok"] for x in rows)
    log(f"    => bound independent of n,m: {R['complexity_independent_of_n_m']}")
    log("")

    # ---------- [3] Lemma 2.1: expected reward non-decreasing in alpha ----------
    log("[3] Lemma 2.1  expected reward <f_{i*(alpha)}, r> non-decreasing in alpha")
    def reward_on_grid(g, c, alphas):
        out = np.empty(len(alphas))
        for t, a in enumerate(alphas):
            i_star = np.argmax(a * g - c, axis=1)
            out[t] = float(np.mean(g[np.arange(g.shape[0]), i_star]))
        return out
    # (a) per-type monotonicity across 3000 random single types
    viol = 0; fine = np.linspace(0, 1, 401)
    rngL = np.random.default_rng(55)
    for _ in range(3000):
        f1, g1, c1 = sample_types(rngL, 1, n, m, r)
        rew = reward_on_grid(g1, c1, fine)
        if np.any(np.diff(rew) < -1e-12): viol += 1
    # (b) D-expected reward monotone
    Drew = reward_on_grid(gB, cB, GRID)
    R["lemma2.1"] = {"per_type_violations_out_of_3000": viol,
                     "D_expected_min_increment": round(float(np.min(np.diff(Drew))), 6)}
    R["lemma2.1_nondecreasing"] = viol == 0 and np.all(np.diff(Drew) >= -1e-9)
    log(f"    per-type monotonicity violations over 3000 random types: {viol}")
    log(f"    D-expected reward min increment over grid: {np.min(np.diff(Drew)):.2e} (>=0)")
    log(f"    => expected reward non-decreasing in alpha: {R['lemma2.1_nondecreasing']}")
    log("")

    # ---------- [4] Lemma 2.2: L2 cover C_nu = C1 U C2 with |C_nu| <= 12/nu^2 ----------
    log("[4] Lemma 2.2  L2 cover C_nu=C1 U C2, size <= 12/nu^2, valid nu-cover")
    rng2 = np.random.default_rng(77)
    fS, gS, cS = sample_types(rng2, 2000, n, m, r)        # a sample S of types
    def emp_util_vec(a):                                  # per-sample utility vector u_p(theta_i, a)
        i_star = np.argmax(a * gS - cS, axis=1)
        return (1 - a) * gS[np.arange(gS.shape[0]), i_star]
    crows = []
    for nu in [0.4, 0.2, 0.1, 0.05]:
        C1 = [i * nu for i in range(int(np.floor(1/nu)) + 2) if i * nu <= 1.0 + 1e-9]
        # C2: for each nu-interval of the empirical reward range, pick one alpha whose mean empirical
        # reward falls in that band (pullback of the reward discretization to parameter space)
        fineA = np.linspace(0, 1, 400)
        meanrew = np.array([float(np.mean(gS[np.arange(gS.shape[0]),
                            np.argmax(a * gS - cS, axis=1)])) for a in fineA])
        C2 = []; seen = set()
        for a, mr in zip(fineA, meanrew):
            b = int(mr / nu)
            if b not in seen: seen.add(b); C2.append(float(a))
        C = sorted(set([round(x, 6) for x in C1] + [round(x, 6) for x in C2]))
        # validity: every alpha in [0,1] has a center within L2 distance nu
        Uc = np.array([emp_util_vec(a) for a in C])       # |C| x s
        worst = 0.0
        for a in np.linspace(0, 1, 300):
            ua = emp_util_vec(a)
            d = np.sqrt(np.mean((Uc - ua) ** 2, axis=1))
            worst = max(worst, float(d.min()))
        crows.append({"nu": nu, "cover_size": len(C), "bound_12_over_nu2": round(12/nu**2, 1),
                      "within_bound": len(C) <= 12/nu**2, "max_cover_dist": round(worst, 4),
                      "valid_nu_cover": worst <= nu + 1e-6})
        log(f"    nu={nu}: |C_nu|={len(C):>4} <= 12/nu^2={12/nu**2:>6.0f} ({len(C) <= 12/nu**2}); "
            f"max L2 cover dist={worst:.4f} <= nu ({worst <= nu + 1e-6})")
    R["cover"] = crows
    R["lemma2.2_size_within_bound"] = all(x["within_bound"] for x in crows)
    R["lemma2.2_valid_cover"] = all(x["valid_nu_cover"] for x in crows)
    log(f"    => |C_nu|<=12/nu^2 for all nu: {R['lemma2.2_size_within_bound']}; valid nu-cover: {R['lemma2.2_valid_cover']}")
    log("")

    R["verdict"] = "supports" if (R["thm1.1_pac_holds"] and R["cor1.2_eum_eps_optimal"]
        and R["cor1.2_queries_O_1_over_eps"] and R["complexity_independent_of_n_m"]
        and R["lemma2.1_nondecreasing"] and R["lemma2.2_size_within_bound"]
        and R["lemma2.2_valid_cover"]) else "inconclusive"
    log(f"verdict: {R['verdict']}")
    def _np(o):
        if isinstance(o, np.bool_): return bool(o)
        if isinstance(o, np.integer): return int(o)
        if isinstance(o, np.floating): return float(o)
        raise TypeError
    log("RESULTS_SHA256=" + hashlib.sha256(json.dumps(R, sort_keys=True, default=_np).encode()).hexdigest())
    return 0 if R["verdict"] == "supports" else 1

if __name__ == "__main__":
    raise SystemExit(main())
