# Quantitative Regularity, Axisymmetric Structure, Scaling Optimality, and Literature Audit for 3D Resistive Electron-MHD (`PC-845`)

## Scope and Honest Status

This document presents a **partial result** on OpenRSI Physics Commons problem **`PC-845`** (`PC-000845`): global regularity versus finite-time singularity for the 3D resistive electron-magnetohydrodynamics (E-MHD, Hall–Ohmic) Cauchy problem with constant resistivity $\eta > 0$,
$$\partial_t \mathbf{B} + \nabla \times \big((\nabla \times \mathbf{B}) \times \mathbf{B}\big) = \eta \Delta \mathbf{B}, \qquad \nabla \cdot \mathbf{B} = 0, \qquad \mathbf{B}(0, x) = \mathbf{B}_0(x).$$
Unconditional global regularity versus finite-time singularity for general smooth divergence-free initial data on $\mathbb{R}^3$ or $\mathbb{T}^3$ (as well as for general $2\tfrac{1}{2}$D and general axisymmetric data with both components nonzero) remains strictly **open**.

This work explicitly credits and builds on the two prior accepted PC-845 submissions:
- **#3597 (`PCR-3597`)**, Huai-Ming Yu and Qingyun Qian (commit `bccf1c5e5a89e6b16443b5ffd9c63e054990294b`), which established the curl-of-current Besov continuation criterion $\int_0^T \|\nabla\times\mathbf{J}\|_{\dot B^0_{\infty,\infty}}\,dt < \infty$ (Theorem 1, using moving-radius threshold $A(t) = K M(t)^5$) and restricted large-data global regularity in $2\tfrac{1}{2}$D and slowly varying 3D regimes (Theorems 2–3).
- **#13232**, Yue Ma (commit `fe19f79ff11b3e1dd7c601c55e6e20b3c44bdf50`), which constructed finite iterations of scale-separated curved fast phases on $\mathbb{R}^3$, including axisymmetric Schwartz families with arbitrarily large poloidal and toroidal components and no globally slow Cartesian direction.

No theorem proved in `#3597`, `#13232`, or the published literature is claimed as new here. Classical identities (magnetic energy balance, magnetic helicity dissipation, Coifman–Lions–Meyer–Semmes div–curl lemma, Fefferman–Stein $\mathcal{H}^1$–$BMO$ duality, 2D Ladyzhenskaya inequality, Kato–Ponce commutator inequality) are explicitly cited and used only as ingredients.

---

## Theorem 1 — Exact $2\tfrac{1}{2}$D Traceless-Hessian Div–Curl Cancellation, Single-Component $J^3 \in L^2_t BMO$ / $L^2_t L^\infty$ Continuation Criterion, and Log-Free $\sqrt{\mu\nu}$ Global Threshold

Let $\Omega \in \{\mathbb{R}^2, \mathbb{T}^2\}$ and consider the $2\tfrac{1}{2}$D electron-MHD system with possibly distinct horizontal/vertical resistivities $\mu, \nu \ge 0$ (reducing to the physical resistive E-MHD system when $\mu = \nu = \eta > 0$). Write $\mathbf{B}(t,x,y) = (a_y, -a_x, b) = \nabla\times(a\hat{\mathbf{e}}_z) + b\hat{\mathbf{e}}_z$, so $\mathbf{J} = \nabla\times\mathbf{B} = (b_y, -b_x, -\Delta a)$ and $J^3 = -\Delta a$. With $\{f,g\} := \nabla^\perp f \cdot \nabla g = f_y g_x - f_x g_y$:
$$\partial_t a + (a_y b_x - a_x b_y) = \mu \Delta a, \qquad \partial_t b - (a_y \Delta a_x - a_x \Delta a_y) = \nu \Delta b.$$
(Exact equivalence with the 3D Hall term $\nabla\times(\mathbf{J}\times\mathbf{B})$ is verified symbolically in `scripts/prove_theorem_1.py`.)

### Lemma 1.1 (Exact $H^2 \times H^1$ Third-Derivative Cancellation and Traceless-Hessian Div–Curl Structure)

For every sufficiently smooth solution $(a, b)$ on $\Omega \in \{\mathbb{R}^2, \mathbb{T}^2\}$ (rapidly decaying on $\mathbb{R}^2$, periodic on $\mathbb{T}^2$) and any $\mu, \nu \ge 0$, define $E_{2,1}(t) := \|\Delta a(t)\|_{L^2}^2 + \|\nabla b(t)\|_{L^2}^2 = \|\mathbf{J}(t)\|_{L^2}^2$. Then
$$\frac{1}{2}\frac{d}{dt} E_{2,1}(t) + \mu \|\nabla\Delta a\|_{L^2}^2 + \nu \|\Delta b\|_{L^2}^2 = -2\int_\Omega \mathcal{Q}(a, b)\,\Delta a\,dx\,dy,$$
where
$$\mathcal{Q}(a, b) := a_{xy}(b_{xx} - b_{yy}) - b_{xy}(a_{xx} - a_{yy}).$$

**Proof.** Multiply the $a$-equation by $\Delta^2 a$ and the $b$-equation by $-\Delta b$, integrate over $\Omega$, and add. Integration by parts gives
$$\text{RHS} = \int_\Omega \Big[-\Delta a\,\Delta(a_y b_x - a_x b_y) - \Delta b\,(a_y \Delta a_x - a_x \Delta a_y)\Big]\,dx\,dy.$$
Expanding $\Delta(a_y b_x - a_x b_y) = ((\Delta a)_y b_x - (\Delta a)_x b_y) + (a_y (\Delta b)_x - a_x (\Delta b)_y) + 2\mathcal{Q}(a, b)$, we write the difference between the integrand and $-2\mathcal{Q}(a,b)\Delta a$ as the exact divergence $\partial_x G_1 + \partial_y G_2$ with
$$G_1 = -\Delta b\, a_y\, \Delta a + \tfrac{1}{2}(\Delta a)^2 b_y, \qquad G_2 = \Delta b\, a_x\, \Delta a - \tfrac{1}{2}(\Delta a)^2 b_x.$$
Integrating over $\Omega$ eliminates $\partial_x G_1 + \partial_y G_2$ identically (verified symbolically to zero on unrestricted 2D jets in `scripts/prove_theorem_1.py`). $\square$

**Structural properties of $\mathcal{Q}(a,b)$ (all verified symbolically):**
1. **Exact div–curl decomposition:**
   $$\mathcal{Q}(a, b) = \sum_{k=1}^2 \nabla^\perp(\partial_k a) \cdot \nabla(\partial_k b),$$
   where $\nabla\cdot \nabla^\perp(\partial_k a) \equiv 0$ and $\nabla^\perp\cdot \nabla(\partial_k b) \equiv 0$ for each $k \in \{1, 2\}$.
2. **Exact traceless-Hessian cross product & $SO(2)$ invariance:** Let $\mathring{D}^2 f := D^2 f - \frac{\Delta f}{2} I_2$ be the symmetric traceless Hessian, with $|\mathring{D}^2 f|_F^2 = \frac{1}{2}(f_{xx}-f_{yy})^2 + 2 f_{xy}^2 = |D^2 f|_F^2 - \frac{1}{2}(\Delta f)^2$. Then the exact Lagrange identity holds:
   $$|\mathring{D}^2 a|_F^2\, |\mathring{D}^2 b|_F^2 - \mathcal{Q}(a, b)^2 = (\mathring{D}^2 a : \mathring{D}^2 b)^2 \ge 0,$$
   hence $|\mathcal{Q}(a, b)| \le |\mathring{D}^2 a|_F |\mathring{D}^2 b|_F$ pointwise, with **equality** whenever the principal axes of $\mathring{D}^2 a$ and $\mathring{D}^2 b$ are misaligned by $45^\circ$ (e.g., $a_{xx}=-a_{yy}=1, a_{xy}=0, b_{xx}=b_{yy}=0, b_{xy}=1$), and **exact vanishing** whenever they are aligned (including arbitrary radial pairs $(a(r), b(r))$ and arbitrary 1D shear pairs $(a(x), b(x))$). Moreover $\mathcal{Q}(a, b)$ is strictly $SO(2)$-invariant (and flips sign under spatial reflection).
3. **Exact $L^2$ factor-of-2 gain:** Because $|D^2 f|_F^2 - (\Delta f)^2 = 2(f_{xy}^2 - f_{xx} f_{yy}) = 2[\partial_y(f_x f_{xy}) - \partial_x(f_x f_{yy})]$ integrates to zero on $\Omega \in \{\mathbb{R}^2, \mathbb{T}^2\}$, we obtain
   $$\|\mathring{D}^2 a\|_{L^2}^2 = \tfrac{1}{2}\|\Delta a\|_{L^2}^2, \qquad \|\mathring{D}^2 b\|_{L^2}^2 = \tfrac{1}{2}\|\Delta b\|_{L^2}^2.$$
   Therefore
   $$\left|-2\int_\Omega \mathcal{Q}(a, b)\,\Delta a\,dx\,dy\right| \le 2\|\Delta a\|_{L^\infty}\|\mathring{D}^2 a\|_{L^2}\|\mathring{D}^2 b\|_{L^2} = \|\Delta a\|_{L^\infty}\|\Delta a\|_{L^2}\|\Delta b\|_{L^2},$$
   improving the naive full-Hessian bound $2\|\Delta a\|_{L^\infty}\|\Delta a\|_{L^2}\|\Delta b\|_{L^2}$ by a factor of $2$ (and a factor of $4$ in the Grönwall exponent!).

### Theorem 1A (Scalar Out-of-Plane Current Continuation Criterion: $J^3 \in L^2_t BMO(\mathbb{R}^2)$, $L^2_t L^\infty(\Omega)$, and $L^p_t L^q(\Omega)$)

1. **Sharp $L^2_t L^\infty_x$ a priori bound ($\Omega = \mathbb{R}^2$ or $\mathbb{T}^2$, any $\mu \ge 0, \nu > 0$):** Applying Young's inequality $\|\Delta a\|_{L^\infty}\|\Delta a\|_{L^2}\|\Delta b\|_{L^2} \le \nu\|\Delta b\|_{L^2}^2 + \frac{1}{4\nu}\|\Delta a\|_{L^\infty}^2\|\Delta a\|_{L^2}^2$ gives
   $$\sup_{0\le t\le T} E_{2,1}(t) + 2\mu\int_0^T \|\nabla\Delta a\|_{L^2}^2\,dt \le E_{2,1}(0)\exp\!\left(\frac{1}{2\nu}\int_0^T \|J^3(t)\|_{L^\infty(\Omega)}^2\,dt\right),$$
   or, retaining $\nu\int_0^T\|\Delta b\|_{L^2}^2\,dt$ by splitting $\frac{\nu}{2}\|\Delta b\|_{L^2}^2 + \frac{1}{2\nu}\|\Delta a\|_{L^\infty}^2\|\Delta a\|_{L^2}^2$,
   $$\sup_{0\le t\le T} E_{2,1}(t) + \int_0^T \big(2\mu\|\nabla\Delta a\|_{L^2}^2 + \nu\|\Delta b\|_{L^2}^2\big)\,dt \le E_{2,1}(0)\exp\!\left(\frac{1}{\nu}\int_0^T \|J^3(t)\|_{L^\infty(\Omega)}^2\,dt\right).$$
2. **Strict $L^2_t BMO(\mathbb{R}^2)$ extension ($\Omega = \mathbb{R}^2$, any $\mu \ge 0, \nu > 0$):** By Property 1, the Coifman–Lions–Meyer–Semmes (1993) div–curl lemma gives $\|\mathcal{Q}(a, b)\|_{\mathcal{H}^1(\mathbb{R}^2)} \le C_{\mathrm{CLMS}}\|\nabla^2 a\|_{L^2}\|\nabla^2 b\|_{L^2} = C_{\mathrm{CLMS}}\|\Delta a\|_{L^2}\|\Delta b\|_{L^2}$. By Fefferman–Stein $\mathcal{H}^1$–$BMO$ duality, with $C_{\mathrm{BMO}} := 2 C_{\mathrm{FS}} C_{\mathrm{CLMS}}$,
   $$\left|-2\int_{\mathbb{R}^2} \mathcal{Q}(a, b)\,\Delta a\,dx\,dy\right| \le C_{\mathrm{BMO}}\|J^3\|_{BMO(\mathbb{R}^2)}\|\Delta a\|_{L^2}\|\Delta b\|_{L^2},$$
   yielding
   $$\sup_{0\le t\le T} E_{2,1}(t) + \int_0^T \big(2\mu\|\nabla\Delta a\|_{L^2}^2 + \nu\|\Delta b\|_{L^2}^2\big)\,dt \le E_{2,1}(0)\exp\!\left(\frac{C_{\mathrm{BMO}}^2}{\nu}\int_0^T \|J^3(t)\|_{BMO(\mathbb{R}^2)}^2\,dt\right).$$
3. **Full $L^p_t L^q_x$ family ($\mu > 0, \nu > 0$, $2 < q < \infty$, $\frac{2}{p}+\frac{2}{q}=1$):** Hölder with $(q, 2, \frac{2q}{q-2})$ and 2D Gagliardo–Nirenberg $\|\mathring{D}^2 a\|_{L^{2q/(q-2)}} \le C_q \|\Delta a\|_{L^2}^{1-2/q}\|\nabla\Delta a\|_{L^2}^{2/q}$, followed by three-term Young's inequality ($\frac{1}{2}+\frac{1}{q}+\frac{q-2}{2q}=1$), give
   $$\frac{d}{dt} E_{2,1} + \mu\|\nabla\Delta a\|_{L^2}^2 + \nu\|\Delta b\|_{L^2}^2 \le \tilde{C}_q \mu^{-\frac{1}{q-2}}\nu^{-\frac{q}{2(q-2)}}\|J^3\|_{L^q(\Omega)}^{\frac{2q}{q-2}} \|\Delta a\|_{L^2}^2,$$
   so $\int_0^T \|J^3(t)\|_{L^q(\Omega)}^p\,dt < \infty$ bounds $E_{2,1}$ and $\int_0^T(\|\nabla\Delta a\|_2^2 + \|\Delta b\|_2^2)\,dt$.
4. **Closing to smooth $H^m$ continuation ($\mu = \nu = \eta > 0$, all $m \ge 4$):** For a strong solution on $[0, T)$ in the class of PC-845, the bounds above yield $\nabla\mathbf{B} \in L^\infty(0, T; L^2) \cap L^2(0, T; H^1)$. By the 2D Ladyzhenskaya inequality (on $\mathbb{R}^2$, or with the constant-mode adjustment on $\mathbb{T}^2$ since $\nabla\mathbf{B}$ is mean-free), $\nabla\mathbf{B} \in L^4(0, T; L^4(\Omega))$ (and similarly $b \in L^4(0, T; L^4(\Omega))$, matching Theorem 1.3 of Dai & Wu 2022, `arXiv:2210.14345`, at $s=r=4$). Taking $\partial^\alpha$ ($|\alpha| = m \ge 2$) of $\mathbf{B}_t + \nabla\times(\mathbf{J}\times\mathbf{B}) = \eta\Delta\mathbf{B}$, integrating the outer curl onto $\partial^\alpha\mathbf{B}$, cancelling $\langle (\partial^\alpha\mathbf{J})\times\mathbf{B}, \partial^\alpha\mathbf{J}\rangle \equiv 0$, applying Kato–Ponce to $\nabla^{m-1}(\nabla\mathbf{B}\cdot\nabla\mathbf{B})$ in $L^2$ with $(L^4, L^4)$, and applying 2D Ladyzhenskaya $\|\nabla^m\mathbf{B}\|_{L^4} \le C\|\nabla^m\mathbf{B}\|_{L^2}^{1/2}\|\nabla^{m+1}\mathbf{B}\|_{L^2}^{1/2}$ gives
   $$\frac{1}{2}\frac{d}{dt}\|\nabla^m\mathbf{B}\|_{L^2}^2 + \eta\|\nabla^{m+1}\mathbf{B}\|_{L^2}^2 \le C_m \|\nabla\mathbf{B}\|_{L^4}\|\nabla^m\mathbf{B}\|_{L^2}^{1/2}\|\nabla^{m+1}\mathbf{B}\|_{L^2}^{3/2} \le \frac{\eta}{2}\|\nabla^{m+1}\mathbf{B}\|_{L^2}^2 + C_m'\eta^{-3}\|\nabla\mathbf{B}\|_{L^4}^4\|\nabla^m\mathbf{B}\|_{L^2}^2.$$
   Grönwall bounds every $H^m$ norm ($m \ge 4$) uniformly on $[0, T]$, and local well-posedness/uniqueness continues $\mathbf{B}$ smoothly past $T$. $\square$

**Honest scope note (answering Question 1 of `arXiv:2607.18648` at $\alpha = \beta = 2$):**
- For physical full resistivity ($\alpha = \beta = 2$, $\mu = \nu = \eta > 0$), Theorem 1A resolves Question 1 of Hu, Peng & Yang (2026) affirmatively using only the scalar out-of-plane current $J^3 = -\Delta a$ in $L^2_t BMO(\mathbb{R}^2)$ (strictly weaker than $L^2_t L^\infty_x(J^3)$, and strictly weaker than $L^2_t L^\infty_x(\nabla\tilde{\mathbf{B}})$ since 2D Riesz transforms fail on $L^\infty$).
- For vertical-only resistivity ($\mu = 0, \nu > 0$; Dai & Babaei 2025, `arXiv:2503.18149`), items 1–2 still give unconditional $H^2\times H^1 \cap L^2_t(H^1\times H^2)$ a priori bounds, but higher-order $H^{s+1}\times H^s$ continuation when $\mu = 0$ (and split fractional cases $\beta < 2$) remain **open**.
- **Explicit gap witnesses (`scripts/prove_theorem_1.py`):** (a) 2D harmonic-quadrupole shell sum $a_N(x,y) = \sum_{k=1}^N 4^{-2k}\rho(4^k r)(4^k x)^2\cos(2\theta)$ has disjoint $\mathrm{supp}(\Delta\psi_k)$, keeping $\|\Delta a_N\|_{L^\infty}$ uniformly bounded while $\partial_{xx} a_N(0) = 2N \to \infty$; (b) regularized $\log(|x|^2+\varepsilon^2)^{1/2}$ has $O(1)$ $BMO$ norm (exact 1D ball mean oscillation $2/e$) while its $L^\infty$ norm diverges as $\log(1/\varepsilon)$.

### Theorem 1B (Log-Free, $E_0$-Free, Symmetric Geometric-Mean Global Threshold on $\mathbb{R}^2$)

Let $\mu, \nu > 0$ and $\mathbf{B}_0 = (a_{0,y}, -a_{0,x}, b_0) \in H^m(\mathbb{R}^2)$ ($m \ge 4$) with $\mathbf{J}_0 = \nabla\times\mathbf{B}_0$. Using the elementary 2D vector Ladyzhenskaya inequality $\|F\|_{L^4(\mathbb{R}^2)}^4 \le \frac{1}{2}\|F\|_{L^2}^2\|\nabla F\|_{L^2}^2$ (proof: $\max_x |F|^2 \le \int |F||\partial_x F|\,dx$, $\max_y |F|^2 \le \int |F||\partial_y F|\,dy$, integrate and apply Cauchy–Schwarz + AM–GM), together with $\|\mathring{D}^2 a\|_2^2 = \frac{1}{2}\|\Delta a\|_2^2$, $\|\nabla\mathring{D}^2 a\|_2^2 = \frac{1}{2}\|\nabla\Delta a\|_2^2$, and $\|\mathring{D}^2 b\|_2^2 = \frac{1}{2}\|\Delta b\|_2^2$:
$$\left|-2\int_{\mathbb{R}^2}\mathcal{Q}(a,b)\,\Delta a\right| \le 2\|\Delta a\|_{L^4}\|\mathring{D}^2 a\|_{L^4}\|\mathring{D}^2 b\|_{L^2} \le \frac{1}{\sqrt{2}}\|\Delta a\|_{L^2}\|\nabla\Delta a\|_{L^2}\|\Delta b\|_{L^2}$$
$$\le \frac{\|\Delta a\|_{L^2}}{2\sqrt{2\,\mu\nu}}\Big(\mu\|\nabla\Delta a\|_{L^2}^2 + \nu\|\Delta b\|_{L^2}^2\Big).$$
Therefore, if
$$\|\mathbf{J}_0\|_{L^2(\mathbb{R}^2)} = \big(\|\Delta a_0\|_{L^2}^2 + \|\nabla b_0\|_{L^2}^2\big)^{1/2} < 2\sqrt{2}\,\sqrt{\mu\nu},$$
then $E_{2,1}(t) = \|\mathbf{J}(t)\|_{L^2}^2$ is **monotonically non-increasing for all $t \ge 0$**, the solution extends globally in every $H^m(\mathbb{R}^2)$ ($m \ge 4$), and satisfies the explicit algebraic decay bound $E_{2,1}(t) \le E_{2,1}(0)\big(1 + c'\|\mathbf{B}_0\|_{L^2}^{-2}E_{2,1}(0)t\big)^{-1}$ with $c' = 2\min(\mu,\nu)\big(1 - \|\mathbf{J}_0\|_2/(2\sqrt{2\mu\nu})\big)$.

*(Credit note: Bae, Kang & Shin 2025, `arXiv:2409.15847`, p. 6, remark that a small-$\|\mathbf{J}_0\|_{L^2}$ global result exists and skip its proof. Here we give the self-contained proof with the explicit traceless-Hessian constant $2\sqrt{2}\sqrt{\mu\nu}$ and anisotropic $\mu \ne \nu$ geometric-mean dependence. As a numerical remark, replacing the elementary constant $C_L^4 = 1/2$ by the sharp Weinstein 2D cubic NLS ground-state constant $2/\|Q\|_{L^2}^2$ improves the threshold to $\sqrt{2}\|Q\|_{L^2}\sqrt{\mu\nu}$, verified by independent Python and C++17 shooting below.)*

---

## Theorem 2 — Exact 3D Axisymmetric Resistive E-MHD Reduction, Factor-of-2 Helicity Law, $\psi$ Maximum Principle, and Weighted Commutator

In cylindrical coordinates $(r, \phi, z)$ with $\partial_\phi = 0$, write $\mathbf{B} = \nabla\times((\psi/r)\hat{\mathbf{e}}_\phi) + (\Gamma/r)\hat{\mathbf{e}}_\phi = (-\psi_z/r, \Gamma/r, \psi_r/r)$ and let $\Delta_* := \partial_{rr} - r^{-1}\partial_r + \partial_{zz}$ be the Grad–Shafranov operator, $\{f, g\}_{rz} := f_r g_z - f_z g_r$. Symbolically verified in `scripts/prove_theorem_2.py`:

1. **Exact coupled system:**
   $$\partial_t \psi + \frac{1}{r}\{\psi, \Gamma\}_{rz} = \eta \Delta_* \psi, \qquad \partial_t \Gamma - r\left\{\psi, \frac{\Delta_* \psi}{r^2}\right\}_{rz} - \frac{2}{r^2}\Gamma\Gamma_z = \eta \Delta_* \Gamma.$$
2. **Exact reductions:**
   - Setting $\psi \equiv 0$ ($B^\phi = \Gamma/r$) gives $\partial_t B^\phi - \frac{1}{r}\partial_z((B^\phi)^2) = \eta(\Delta - r^{-2})B^\phi$, matching the PC-845 statement verbatim.
   - Thin-torus limit $r = R + x$, $\psi = R a(x,z)$, $\Gamma = R b(x,z)$, $R \to \infty$ eliminates the Burgers term at $O(R^{-1})$ and recovers the $2\tfrac{1}{2}$D system identically.
3. **Exact weighted energy and magnetic helicity (catching the factor of 2):**
   - Energy: $E = \pi \int \frac{|\nabla\psi|^2 + \Gamma^2}{r}\,dr\,dz$, dissipation $D = 2\pi\eta \int \frac{(\Delta_*\psi)^2 + |\nabla\Gamma|^2}{r}\,dr\,dz$ (Hall flux divergence vanishes identically).
   - Helicity: because $\mathbf{A}_{\mathrm{pol}}\cdot\mathbf{B}_{\mathrm{pol}}$ integrates to $\mathbf{A}_\phi\mathbf{B}_\phi$, $H_m = \int_{\mathbb{R}^3}\mathbf{A}\cdot\mathbf{B}\,dV = 4\pi \int \frac{\psi\Gamma}{r}\,dr\,dz$ (NOT $2\pi$), satisfying $\frac{d H_m}{dt} = -2\eta \int_{\mathbb{R}^3}\mathbf{J}\cdot\mathbf{B}\,dV$ (explicitly verified on the smooth vortex ring $\psi = \Gamma = r^2 e^{-(r^2+z^2)}$ in SymPy and C++17).
4. **Exact $L^\infty$ maximum principle for poloidal flux $\psi$:** At any interior spatial extremum ($\psi_r = \psi_z = 0$), $\partial_t \psi = \eta(\psi_{rr} + \psi_{zz})$ with zero zeroth-order term, hence $\|\psi(t)\|_{L^\infty} \le \|\psi_0\|_{L^\infty}$ for all $t \ge 0$ and arbitrarily large poloidal and toroidal initial data.
5. **Exact weighted $H^2 \times H^1$ third-derivative cancellation & Burgers obstruction:** Testing $\psi_t$ against $-\Delta_*^2\psi/r$ and $\Gamma_t$ against $\Delta_*\Gamma/r$, all third-order derivatives of $\psi$ and $\Gamma$ cancel identically against exact divergence fluxes $-K = (-\psi_z(\Delta_*\psi)(\Delta_*\Gamma)/r^2, \psi_r(\Delta_*\psi)(\Delta_*\Gamma)/r^2)$ and $-L = (\Gamma_z(\Delta_*\psi)^2/(2r^2), -\Gamma_r(\Delta_*\psi)^2/(2r^2))$, leaving:
   - the leading $O(r^{-2})$ traceless-Hessian term $+2(\Delta_*\psi/r^2)\mathcal{Q}_{rz}(\psi, \Gamma)$,
   - strictly higher-order geometric curvature terms of order $O(r^{-3})$ and $O(r^{-4})$ only (zero $O(r^{-2})$ curvature remainder), and
   - the isolated axisymmetric Burgers stretching term $-2(\Delta_*\Gamma)\Gamma\Gamma_z/r^3$ (which vanishes when $\Gamma_z = 0$ or in the thin-torus limit, pinpointing the exact structural obstacle separating general axisymmetric 3D E-MHD from Theorem 1A).

---

## Theorem 3 — Unified Critical Scaling Atlas, $\dot H^s$ Blow-Up Rate Lower Bounds, and Optimality of `#3597`'s Moving-Radius Exponent $(m=4, \beta=5)$

Symbolically and Arb-verified in `scripts/prove_theorem_3.py`:

1. **Unified scaling atlas:** For generalized EMHD $\mathbf{B}_t + \mu\Lambda^\kappa\mathbf{B} + \nabla\times((\nabla\times\Lambda^{-s}\mathbf{B})\times\mathbf{B}) = 0$ (`arXiv:2603.15986v2`), $\mathbf{B}_\lambda(t,x) = \lambda^{\kappa+s-2}\mathbf{B}(\lambda^\kappa t, \lambda x)$, giving critical Sobolev index $\sigma_c = \frac{n}{2} + 2 - s - \kappa$ (recovering $3/2$ for 3D $\alpha=1$, $1$ for 2.5D $\alpha=1$, $L^2$-critical $\alpha = \frac{n}{4} + 1 = 7/4$ in 3D and $3/2$ in 2D, and `arXiv:2405.14127v1` / `arXiv:2603.20477` / `arXiv:2607.18648` $q^* = 3$ identically).
2. **Exact $\dot H^s(\mathbb{R}^n)$ blow-up rate lower bounds ($\eta > 0$, $\alpha = 1$):**
   - For $\frac{n}{2} < s < \frac{n}{2} + 1$, Gagliardo–Nirenberg interpolation $\|\nabla\mathbf{B}\|_{L^\infty} \le C\|\mathbf{B}\|_{\dot H^s}^{1-\theta}\|\mathbf{B}\|_{\dot H^{s+1}}^\theta$ with $\theta = 1 + \frac{n}{2} - s \in (0, 1)$ plus Young's inequality yields the scale-invariant lower bound
     $$\|\mathbf{B}(t)\|_{\dot H^s(\mathbb{R}^n)} \ge c_s\,\eta^{\frac{n/2+2-s}{2}}\,(T_* - t)^{-\frac{s - n/2}{2}}.$$
   - For all $s > \frac{n}{2}$, interpolating $\|\nabla\mathbf{B}\|_{L^\infty}$ between $L^2$ (uniformly bounded by $\|\mathbf{B}_0\|_{L^2}$) and $\dot H^{s+1}$ yields the non-scale-invariant bound $\|\mathbf{B}(t)\|_{\dot H^s} \ge c_s(\eta, \|\mathbf{B}_0\|_2)(T_* - t)^{-(s - n/2)/(n + 2)}$.
   *(Relation to prior work: Ye & Wang 2026, Math. Nachr. 299(6):1350–1357, `doi:10.1002/mana.70146`, study optimal $\dot H^s$ blow-up lower bounds; only Crossref metadata and abstract were accessible without paywall, so we make no priority claim over their theorem.)*
3. **Exact optimality of `#3597` Theorem 1's moving-radius parameters $(m, \beta) = (4, 5)$:** Within the weighted-$H^m$ moving-radius framework $E_m(t,x,r) = r^{2m-3}\int (1+|y|^2)^{-m}|\nabla^m\mathbf{B}(t,x+ry)|^2\,dy$ with $A(t) = K M(t)^\beta$:
   - The $k=2$ high-frequency tail decays as $(\lambda r)^{7/2 - m}$, which is summable if and only if $m > 7/2$, making **$m = 4$ the unique smallest integer order** (with radius-derivative bounds $[2m-3, 4m-3] = [5, 13]$).
   - Weighted interpolation $A \le C M^{1/(m+1)}(F_m + M)^{m/(m+1)}$ gives $F_m^2 / A^2 \ge c(A/M)^{2/m} - C(M/A)^2$; absorbing the boundary term $O(M^2)$ requires $(A/M)^{2/m} \gtrsim M^2$, i.e., **$\beta_{\min}(m) = m + 1$**, proving that $\beta = 5$ at $m = 4$ is **exact optimal** in this framework.
4. **Exact $p > 1$ obstruction for $L^p_t \dot B^{2/p}_{\infty,\infty}$:** In the moving-radius method, $G^2 \le C M^{2-p} d_p^p$ converges iff $1 \le p < 2$, yet for $\|\nabla^2\mathbf{B}\|_{L^\infty}$ the middle-band sum yields $r^{-(2-2/p)} d_p A^{2(2-2/p)}$. Young's inequality against $r^{-2}$ leaves a factor $A^{4(p-1)} d_p^p = M^{4(m+1)(p-1)} d_p^p$ (equal to $M^{10}$ at $m=4, p=3/2$), **even after optimizing the high-frequency cutoff $\Lambda_2$**, breaking logarithmic Grönwall closure on $\log M$ for every $p \in (1, 2)$.

---

## Theorem 4 — Sharp 3D Helicity–Energy Decay, Resistive Whistler Dispersion, and 2.5D Shear Energy Symmetry

Verified in `scripts/prove_theorem_4.py`:

1. **Sharp 3D helicity–energy decay on mean-free $\mathbb{T}^3$ (fundamental wavenumber $k_1 > 0$):** From $\frac{d}{dt}\|\mathbf{B}\|_2^2 = -2\eta\|\mathbf{J}\|_2^2 \le -2\eta k_1^2\|\mathbf{B}\|_2^2$ and $\frac{d H_m}{dt} = -2\eta\langle\mathbf{J}, \mathbf{B}\rangle$, Poincaré gives $|\langle\mathbf{J}, \mathbf{B}\rangle| \le k_1^{-1}\|\mathbf{J}\|_2^2 = -(2\eta k_1)^{-1}\frac{d}{dt}\|\mathbf{B}\|_2^2$, hence
   $$|H_m(t) - H_m(0)| \le \frac{1}{k_1}\big(\|\mathbf{B}_0\|_{L^2}^2 - \|\mathbf{B}(t)\|_{L^2}^2\big) \le \frac{\|\mathbf{B}_0\|_{L^2}^2}{k_1}\big(1 - e^{-2\eta k_1^2 t}\big),$$
   strictly tighter than the universal $\mathbb{R}^3$ Cauchy–Schwarz bound $\sqrt{2\eta t}\|\mathbf{B}_0\|_2^2$ for large $\eta k_1^2 t$, and **attained with exact equality** by the nonlinear ABC Beltrami solution $\mathbf{B}(t) = e^{-\eta k_1^2 t}\mathbf{B}_{\mathrm{ABC}}$ ($\nabla\times\mathbf{B}_{\mathrm{ABC}} = k_1\mathbf{B}_{\mathrm{ABC}}$, $\mathbf{J}\times\mathbf{B}\equiv 0$).
2. **Exact resistive whistler dispersion & RK4 stability:** Linearizing around uniform $\mathbf{B}_* = B_*\hat{\mathbf{e}}_z$ yields eigenvalues $-\eta|\mathbf{k}|^2 \pm i B_*|\mathbf{k}|^2\cos\theta$ (strictly skew-Hermitian Hall part, exact energy envelope $e^{-\eta|\mathbf{k}|^2 t}$), group velocity $|\mathbf{v}_g|^2 = B_*^2|\mathbf{k}|^2(1 + 3\cos^2\theta)$ (max speed $2|B_*||\mathbf{k}|$ parallel to $\mathbf{B}_*$), and exact RK4 imaginary stability limit $2\sqrt{2}$ (`15.71x` safety margin over $c_{\mathrm{CFL}} = 0.18$ in `arXiv:2607.18648` Eq. (6.2)).
3. **2.5D linearized shear energy symmetry:** Linearizing around $(a_*, b_*) = (y, 0)$ with split dissipation $(\alpha, \beta)$ gives a matrix in energy variables $(|\mathbf{k}|\hat a, \hat b)$ whose Hermitian part is exactly $\mathrm{diag}(-|\mathbf{k}|^\alpha, -|\mathbf{k}|^\beta)$ and whose Hall coupling is purely skew-Hermitian ($-i k_x|\mathbf{k}|$ on both off-diagonals).

---

## Numerical PDE Verification, ISO C++17 Cross-Check, and Primary-Source Audit

1. **Pseudospectral ETDRK4 $2\tfrac{1}{2}$D E-MHD solver (`scripts/emhd_25d_sim.py`, `data/results_sim_25d.json`):**
   - **Solver validation:** single-mode exact decay relative error `4.28e-15`; instantaneous inviscid energy cancellation defect `2.14e-16`; exact Theorem 1 $H^2\times H^1$ identity relative error `3.00e-16`; exact traceless norm errors `0.0` ($a$) and `1.03e-16` ($b$); ETDRK4 temporal convergence orders `4.016` and `4.013` ($\Delta t = 0.008, 0.004, 0.002$); spectral spatial convergence `3.88e-5` ($N=16$) to `2.30e-7` ($N=32$) vs $N=64$.
   - **Theorem 1B sub-threshold test ($\|\mathbf{J}_0\|_{L^2} = 0.90 \times 2\sqrt{2}\sqrt{\mu\nu} = 1.2728$, $\mu=\nu=0.5$, $N=32$):** $E_{2,1}(t)$ decays monotonically from `1.62` to `0.5553` (`max_J_ratio = 1.0`, `monotone_decay_verified = true`).
   - **Theorem 1A anisotropic full-resistivity runs ($\alpha=\beta=2$, $\varepsilon=3$, $N=64$, $t_{\mathrm{end}}=0.30$):**
     | $(\mu, \nu)$ | $\sqrt{\mu\nu}$ | $\max_t\|J\|_\infty/\|J\|_\infty(0)$ | $E_{2,1}(t_{\mathrm{end}})$ | $\int_0^T\|J^3\|_\infty^2\,dt$ | max traceless ratio ($\le 1$) | max $R_1$ ($\le 1$) | $\min \delta/\Delta x$ |
     | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
     | `(0.05, 0.05)` | `0.05` | `3.170` | `700.3` | `37.74` | `0.170` | `1.000` | `0.805` |
     | `(0.01, 0.25)` | `0.05` | `3.696` | `677.7` | `51.68` | `0.171` | `1.000` | `0.587` |
     | `(0.25, 0.01)` | `0.05` | `2.034` | `439.5` | `11.88` | `0.164` | `1.000` | `1.453` |
     | `(0.10, 0.10)` | `0.10` | `2.400` | `524.1` | `26.00` | `0.173` | `1.000` | `1.197` |
   - **Independent reproduction of `arXiv:2607.18648v1` Table 6.1 ($\alpha+\beta=2$, $\varepsilon=3$, $\mu=\nu=1$):**
     - $N=64$ sweep: `α=0.4 → 2.084` (gated), `α=0.7 → 1.609`, `α=1.0 → 1.199`, `α=1.3 → 1.000`, `α=1.6 → 1.000` (strictly monotone decreasing in $\alpha$).
     - $N=96$ endpoints: `α=0.4, β=1.6 → 2.973` (vs `3.0` reported, `0.89%` diff; energy balance rel. err `7.63e-7`); `α=1.6, β=0.4 → 1.000` (vs `1.0` reported, exact match; energy balance rel. err `1.91e-6`).
   - **Weinstein ground-state remark (`scripts/prove_theorem_1.py`):** $q_0 = 2.2062008628646312$, $\|Q\|_{L^2}^2 = 11.700832879539684$ (Pohozaev errors `5.43e-6` / `7.81e-6`), $C_{L,*}^4 = 0.1709280032$, giving remark threshold `4.83752682256950054 * sqrt(mu*nu)` vs elementary proved threshold `2.828427124746190097603377 * sqrt(mu*nu)`.
   - **2D Riesz-transform & $BMO$ separation witnesses:** exact quintic-cutoff radial Laplacian max `17.99513308484553309677456`, so $\|\partial_{xx}a_N\|_\infty / \|\Delta a_N\|_\infty$ grows linearly from `0.1111` ($N=1$) to `7.1130` ($N=64$); exact 1D ball mean oscillation of $\log|x|$ is `2/e = 0.7357588823428846431910475`.
   - **Axisymmetric vortex ring (`scripts/prove_theorem_2.py`):** $\psi = \Gamma = r^2 e^{-(r^2+z^2)}$ gives exact $H_m = \frac{\sqrt{2}\pi^{3/2}}{4}$, $E_0 = \frac{3\sqrt{2}\pi^{3/2}}{8}$, $H_m/E_0 = 2/3$, and $dH_m/dt = -2\eta\int\mathbf{J}\cdot\mathbf{B}\,dV$ with exact factor `4*pi` (not `2*pi`).
2. **Zero-warning ISO C++17 independent cross-check (`scripts/emhd_cpp_crosscheck.cpp`, `data/cpp_compare.json`):** Compiled with `g++ -std=c++17 -O2 -Wall -Wextra -Werror` (zero warnings), including 32-point composite Gauss–Legendre quadrature for the axisymmetric vortex ring. Max machine-precision relative error across all 19 checks: **`1.23e-14`** (`T1_snap_I_neg2QLa = 0.00e+00`, `T1_weinstein_Q2 = 1.21e-15`, `T2_vortex_ring_Hm_over_E0 = 2.66e-15`, `T4_beltrami_t5 = 0.00e+00`, `T4_rk4_imag_limit = 1.57e-16`, `T4_whistler_vg_err = 1.79e-16`, `T1_riesz_gap_max_lap = 1.60e-11`).
3. **Dynamic primary-source PDF & Crossref audit (`scripts/audit_literature.py`, `data/audit_report.json`):** `12` `checked_by_calculation` entries (zero hardcoded booleans, **`3` programmatically flagged**) and `21` `manual_reading_only` entries (16 PDFs with SHA-256 digests, 3 Crossref DOIs, and both prior accepted submissions `#3597` and `#13232`):
   - **`AUD-03` (printed typo in `arXiv:1305.4681v2`):** Chae & Lee (2014) Proposition 2 (p. 7) correctly derives $\gamma = \frac{2\beta}{\beta-3}$, whereas Proposition 3 Eqs. (3.1)–(3.2), Eqs. (3.5)–(3.6), and p. 10 print $\frac{2\beta}{2\beta-3}$, yielding $\frac{3}{\beta} + \frac{2}{\gamma} = 2 \ne 1$ (at $\beta = 6$). Visually confirmed on rendered PDF pp. 7 & 10.
   - **`AUD-06` (scope mismatch in `arXiv:2603.15986v2`):** Introduction p. 2 states $1 < \kappa < 2$, whereas Theorem 3.1 p. 4 allows $-\frac{1}{2} < s < \frac{1}{2}$ and $2-2s < \kappa < 2.5-s$, reaching $\kappa \in (2.8, 2.9)$ at $s = -0.4$. Visually confirmed on rendered PDF p. 4.
   - **`AUD-11` (card coverage):** Four relevant 2026 arXiv papers (`2603.20477`, `2605.20845`, `2606.19716`, `2604.07497`) are absent from the PC-845 card source list.
   - Unflagged checks confirm `arXiv:2607.18648v1` Eq. (6.3) (`3.0603` vs `3.06`), slope factor (`3.55` vs `~3.5`), Table 6.1 endpoints (`2.973` vs `3.0`, `1.000` vs `1.0`), `arXiv:2405.00324v1` Theorem 1.5 (`-2/7`), `arXiv:2405.14127v1` (`6/5`), `arXiv:2409.15847v1` Eq. (1.20) equivalence (`0.0`), `#3597` $\beta_{\min}(4) = 5$, and Theorem 1B monotone decay (`1.0`).
4. **Adversarial tamper & hygiene suite (`scripts/tamper_tests.py`, `scripts/check_hygiene.py`):** 36/36 tamper tests rejected, `-O`/`PYTHONOPTIMIZE=1` refused with literal `exit 2`, `PYC_COUNT=0`, `LEAK_HITS=0`, balanced Markdown math, and SHA-256 `manifest.json` verification.
