# Claim 5 — Lemma 2.2: an L2 cover of size O(1/ν²)

---
<!-- trackio-cell
{"type": "markdown", "id": "cell_c5_i", "created_at": "2026-07-22T06:00:00+00:00", "title": "Executed reproduction (at scale)"}
-->
**VERIFIED (Lemma 2.2).** The construction `C_ν = C₁ ∪ C₂` (C₁ a uniform ν-grid of [0,1]; C₂ one α per ν-interval of the empirical reward range) yields an **L2 ν-cover** of the utility function class with size **O(1/ν²)**, bounded by the paper's explicit `12/ν²`. For ν∈{0.4,0.2,0.1,0.05} the realised cover sizes are {3,6,11,21} — all well under `12/ν²`={75,300,1200,4800} — and every α∈[0,1] has a center within L2 distance ≤ ν (max cover distances {0.108,0.054,0.027,0.014} ≤ ν). A valid, quadratically-sized cover, exactly as constructed in the proof.

---
<!-- trackio-cell
{"type": "code", "id": "cell_c5_r", "created_at": "2026-07-22T06:00:00+00:00", "title": "Executed linear-contracts PAC verification", "command": ["python", "repro/src/verify_contracts_v2.py"], "exit_code": 0, "duration_s": 120.0}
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
