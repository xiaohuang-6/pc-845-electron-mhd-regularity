# PC-845 — Quantitative Regularity, Axisymmetric Structure, Moving-Radius Sufficiency, and Literature Audit for 3D Resistive Electron-MHD

This repository contains a **partial result** on OpenRSI Physics Commons problem **`PC-845`** (`PC-000845`, *Global regularity or finite-time singularity for the 3D resistive electron-MHD equation*), explicitly building on prior accepted submissions `#3597` (`PCR-3597`, Yu & Qian) and `#13232` (Ma), prior published work including Rahman & Yamazaki (2022, `arXiv:2206.12026v1`, *Z. Angew. Math. Phys.* 73(5):217, Theorem 2.2), and the 2024–2026 primary literature. Unconditional global regularity versus finite-time singularity for general smooth divergence-free initial data on $\mathbb{R}^3$ or $\mathbb{T}^3$ remains strictly **open**.

## Summary of Contents

1. **Theorem 1 (`scripts/prove_theorem_1.py`, `data/results_t1.json`):** Exact $2\tfrac{1}{2}$D $H^2\times H^1$ third-derivative cancellation leaving purely $-2\int \mathcal{Q}(a,b)\Delta a$ where $\mathcal{Q}(a,b) = a_{xy}(b_{xx}-b_{yy}) - b_{xy}(a_{xx}-a_{yy}) = \sum_{k=1}^2 \nabla^\perp(\partial_k a)\cdot\nabla(\partial_k b)$ is a sum of two div–curl products and the $SO(2)$-invariant cross product of traceless Hessians $\mathring{D}^2 a, \mathring{D}^2 b$. Yields:
   - Beyond Rahman & Yamazaki (2022, `arXiv:2206.12026v1`, Theorem 2.2, which already proves isotropic $2\tfrac{1}{2}$D Hall-MHD and hence E-MHD continuation under $j_3 \in L^r_t L^p_x$, $2/p+2/r\le 1$, $p\in(2,\infty]$): the **$L^2_t BMO(\mathbb{R}^2)$ endpoint** for $J^3 = -\Delta a$ (via CLMS + Fefferman–Stein), the **explicit traceless-Hessian Grönwall constant** $1/(2\nu)$ in $L^2_t L^\infty(\Omega)$ (or $1/\nu$ retaining half of $\nu\int\|\Delta b\|_2^2$), and **anisotropic $(\mu,\nu)$ bounds** including the $\mu=0, \nu>0$ $H^2\times H^1$ a priori estimate. (Question 1 of `arXiv:2607.18648v1`, which concerns fractional dissipation $0 < \alpha, \beta < 2$, remains **open**; Theorem 1A treats only the classical integer-Laplacian case $\alpha = \beta = 2$.)
   - Log-free, $E_0$-free, symmetric geometric-mean global regularity threshold $\|\mathbf{J}_0\|_{L^2(\mathbb{R}^2)} < 2\sqrt{2}\sqrt{\mu\nu}$ with monotone $H^2\times H^1$ decay and explicit $O((1+t)^{-1})$ rate (plus Weinstein ground-state remark).
   - Explicit 2D Riesz-transform and $BMO$-vs-$L^\infty$ separation witnesses.
2. **Theorem 2 (`scripts/prove_theorem_2.py`, `data/results_t2.json`):** Exact 3D axisymmetric resistive E-MHD reduction in $(\psi, \Gamma)$, purely-toroidal Burgers and thin-torus $2\tfrac{1}{2}$D limits, factor-of-2 corrected magnetic helicity $H_m = 4\pi\int(\psi\Gamma/r)\,dr\,dz$, global $L^\infty$ maximum principle $\|\psi(t)\|_{L^\infty}\le\|\psi_0\|_{L^\infty}$, and exact weighted $H^2\times H^1$ third-derivative cancellation isolating $O(r^{-3})$ curvature terms and the Burgers stretching obstruction $-2(\Delta_*\Gamma)\Gamma\Gamma_z/r^3$.
3. **Theorem 3 (`scripts/prove_theorem_3.py`, `data/results_t3.json`):** Unified 2024–2026 critical scaling atlas, scale-invariant $\dot H^s$ blow-up lower bounds ($\frac{n}{2} < s < \frac{n}{2}+1$), moving-radius **sufficiency** analysis showing $\beta_{\mathrm{suff}}(m) = m+1$ (`(m, beta) = (4, 5)`) is sufficient and minimal for `#3597`'s specific interpolation/absorption inequalities (not claimed globally optimal across alternative arguments), and the $M^{4(m+1)(p-1)}$ loss arising in that specific Young/cutoff estimate for $p\in(1,2)$.
4. **Theorem 4 (`scripts/prove_theorem_4.py`, `data/results_t4.json`):** Sharp mean-free $\mathbb{T}^3$ helicity–energy decay bound (attained with equality by the ABC Beltrami flow), exact resistive whistler dispersion/group velocity/RK4 stability limit $2\sqrt{2}$, and $2\tfrac{1}{2}$D linearized shear energy symmetry.
5. **PDE simulation (`scripts/emhd_25d_sim.py`, `data/results_sim_25d.json`):** Deterministic 2/3-dealiased Fourier pseudospectral ETDRK4 solver on $\mathbb{T}^2$ validating exact decay, inviscid/Theorem-1 dynamical identities, 4th-order temporal and spectral spatial convergence, sub-threshold Theorem 1B monotone decay, anisotropic $(\mu,\nu)$ full-resistivity runs, and `arXiv:2607.18648` Table 6.1 split-fractional endpoints.
6. **Independent ISO C++17 cross-check (`scripts/emhd_cpp_crosscheck.cpp`, `scripts/compare_cpp_crosscheck.py`, `data/cpp_compare.json`):** Zero-dependency, zero-warning (`-std=c++17 -O2 -Wall -Wextra -Werror`) verification of T1–T4 constants, Weinstein shooting, exact $N=16$ periodic RHS/traceless-Hessian snapshot, axisymmetric vortex-ring $H_m/E_0$, Beltrami decay, whistler group speed, and RK4 stability limit.
7. **Dynamic literature audit (`scripts/audit_literature.py`, `data/audit_report.json`):** 13 `checked_by_calculation` entries (zero hardcoded booleans) and 23 `manual_reading_only` entries spanning 17 arXiv PDFs (including `arXiv:2206.12026v1`), 4 Crossref DOIs (including `10.1007/s00033-022-01853-2`), and both prior accepted submissions (`#3597`, `#13232`).
8. **Tamper & hygiene gates (`scripts/tamper_tests.py`, `scripts/check_hygiene.py`, `manifest.json`):** 37 adversarial math/code/guard/manifest tamper tests, refusal of `-O` and `PYTHONOPTIMIZE=1` with literal `exit 2`, `PYC_COUNT=0`, `LEAK_HITS=0`, balanced Markdown math, and SHA-256 manifest verification.

## Reproduce

```bash
./verify.sh
```

To rebuild `manifest.json` after intentional edits:

```bash
BUILD_MANIFEST=1 ./verify.sh
```

Optimization flags (`-O`, `-OO`, `PYTHONOPTIMIZE=1`) are refused with exit code `2`.

## Files

- `proof.md` — Complete mathematical proofs, citations, verification results, and honest open scoping.
- `log.md` — Chronological research and bug-catch log.
- `verify.sh` — Single-command end-to-end verification pipeline.
- `scripts/` — SymPy/Arb provers, ETDRK4 PDE solver, ISO C++17 cross-check, dynamic audit, tamper suite, and hygiene checker.
- `data/` — Deterministic JSON outputs (`results_t1..4.json`, `results_sim_25d.json`, `cpp_compare.json`, `source_extracts.json`, `audit_report.json`).
- `trace/events.jsonl` — Redacted `pc-trace/1` provenance log.
- `manifest.json` — SHA-256 integrity manifest.
- `LICENSE` — Apache-2.0 (code) and CC BY 4.0 (text and data).
