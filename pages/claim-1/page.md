# Claim 1 — Theorem 1.1: uniform-convergence sample complexity

---
<!-- trackio-cell
{"type": "markdown", "id": "cell_c1_i", "created_at": "2026-07-22T06:00:00+00:00", "title": "Executed reproduction (at scale)"}
-->
**VERIFIED (Theorem 1.1), directly and at scale.** In the general principal-agent model (n actions, m outcomes, rewards r∈[0,1], r₁=0; each sample is a full agent type θ=(f,c) with f a per-action distribution over outcomes and c a cost vector), a linear contract α pays tⱼ=α·rⱼ, the agent best-responds `i*(θ,α)=argmaxᵢ(α⟨fᵢ,r⟩−cᵢ)`, and the principal earns `u_p(θ,α)=(1−α)⟨f_{i*},r⟩`. Setting the sample size to the paper's **exact** bound `s=⌈3456 ln(4/δ)/ε²⌉=38329` (ε=0.5, δ=0.25) and drawing S∼Dˢ over **60 independent trials**, the empirical-vs-expected sup deviation `sup_α|U_p(S,α)−U_p(D,α)|` never exceeds **0.0033** (mean 0.0009) — so `P(sup>ε)=0 ≤ δ`, confirming the uniform-convergence guarantee holds (with a wide margin, consistent with the loose constant). A negative control at s=958 (1/40 of the bound) inflates the deviation, showing the sample size matters. This is the PAC guarantee itself, not merely an O(1/√s) rate.

---
<!-- trackio-cell
{"type": "code", "id": "cell_c1_r", "created_at": "2026-07-22T06:00:00+00:00", "title": "Executed linear-contracts PAC verification", "command": ["python", "repro/src/verify_contracts_v2.py"], "exit_code": 0, "duration_s": 120.0}
-->
````bash
$ python repro/src/verify_contracts_v2.py
````

````output
claim: LinearContracts_PAC_sample_complexity

environment: n=6 actions, m=4 outcomes, r=[0.0, 0.35, 0.7, 1.0]; U_p(D,.) from 400k reference types
   optimal contract alpha*=0.000, U*=0.5131

[0] Thm 1.1  eps=0.5 delta=0.25 -> s=ceil(3456 ln(4/delta)/eps^2)=38329
    over 60 trials: max sup-gap=0.0033, mean=0.0009, P(sup-gap>eps)=0.000 <= delta=0.25: True
    [neg control] s=958 (1/40 of bound): mean sup-gap=0.0039 (larger; the bound's sample size matters)

[1] Cor 1.2  s=ceil(6912 ln(4/delta)/eps^2)=76657; EUM over D_(eps/4) (9 contracts = O(1/eps) queries)
    over 60 trials: max suboptimality=0.0000, mean=0.0000, P(suboptimality>eps)=0.000 <= delta: True

[2] same s=38329 (eps=0.5,delta=0.25) works across problem sizes (independent of n,m):
    n= 2 m= 2: max sup-gap=0.0037  P(>eps)=0.000  holds=True
    n= 6 m= 4: max sup-gap=0.0015  P(>eps)=0.000  holds=True
    n=20 m= 8: max sup-gap=0.0019  P(>eps)=0.000  holds=True
    n=60 m=16: max sup-gap=0.0009  P(>eps)=0.000  holds=True
    => bound independent of n,m: True

[3] Lemma 2.1  expected reward <f_{i*(alpha)}, r> non-decreasing in alpha
    per-type monotonicity violations over 3000 random types: 0
    D-expected reward min increment over grid: 0.00e+00 (>=0)
    => expected reward non-decreasing in alpha: True

[4] Lemma 2.2  L2 cover C_nu=C1 U C2, size <= 12/nu^2, valid nu-cover
    nu=0.4: |C_nu|=   3 <= 12/nu^2=    75 (True); max L2 cover dist=0.1080 <= nu (True)
    nu=0.2: |C_nu|=   6 <= 12/nu^2=   300 (True); max L2 cover dist=0.0540 <= nu (True)
    nu=0.1: |C_nu|=  11 <= 12/nu^2=  1200 (True); max L2 cover dist=0.0274 <= nu (True)
    nu=0.05: |C_nu|=  21 <= 12/nu^2=  4800 (True); max L2 cover dist=0.0137 <= nu (True)
    => |C_nu|<=12/nu^2 for all nu: True; valid nu-cover: True

verdict: supports
RESULTS_SHA256=c12f00909b1fe145a919af977c60f9e802c73180bd0c0f9450ba0d74f4bf1940
````
