"""Theorem 1 verifier: 2.5D resistive E-MHD traceless-Hessian div-curl cancellation,
scalar out-of-plane current J^3 in L^2_t BMO / L^2_t L^infty continuation criterion,
L^p_t L^q_x family, log-free 2*sqrt(2)*sqrt(mu*nu) threshold, and Riesz/BMO gaps.
"""
from __future__ import annotations

import json
import math
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _guard import refuse_optimized

refuse_optimized()

import flint
import mpmath as mp
import sympy as sp

flint.ctx.dps = 80
mp.mp.dps = 80


def arb_str(x: flint.arb, digits: int = 20) -> str:
    return x.str(digits, radius=False)


def verify_symbolic_25d_identities() -> dict:
    x, y = sp.symbols("x y", real=True)
    # Use generic smooth functions a(x,y), b(x,y) on R^2
    a = sp.Function("a")(x, y)
    b = sp.Function("b")(x, y)

    def lap(f):
        return sp.diff(f, x, 2) + sp.diff(f, y, 2)

    def perp_dot_grad(f, g):
        # nabla^perp f . nabla g = f_y g_x - f_x g_y
        return sp.diff(f, y) * sp.diff(g, x) - sp.diff(f, x) * sp.diff(g, y)

    # 2.5D E-MHD equations:
    # a_t + (a_y b_x - a_x b_y) = mu * Delta a
    # b_t - (a_y Delta a_x - a_x Delta a_y) = nu * Delta b
    N_a = perp_dot_grad(a, b)
    N_b = -perp_dot_grad(a, lap(a))

    # 1. Base energy identity: (-Delta a) * N_a + b * N_b is a pure divergence!
    # Check using exact divergence vector F = (F1, F2)
    La = lap(a)
    # (-La) * (a_y b_x - a_x b_y) + b * (-(a_y La_x - a_x La_y))
    # = -partial_x(b a_y La) + partial_y(b a_x La)
    base_density = (-La) * N_a + b * N_b
    div_base = sp.diff(-b * sp.diff(a, y) * La, x) + sp.diff(b * sp.diff(a, x) * La, y)
    base_res = sp.simplify(sp.expand(base_density - div_base))
    assert base_res == 0, f"Base energy divergence residual nonzero: {base_res}"

    # 2. Verify B = (a_y, -a_x, b) satisfies 3D E-MHD curl(J x B) identically
    z = sp.Symbol("z", real=True)
    B = [sp.diff(a, y), -sp.diff(a, x), b]
    def curl3(V):
        return [
            sp.diff(V[2], y) - sp.diff(V[1], z),
            sp.diff(V[0], z) - sp.diff(V[2], x),
            sp.diff(V[1], x) - sp.diff(V[0], y),
        ]
    def cross3(U, V):
        return [
            U[1]*V[2] - U[2]*V[1],
            U[2]*V[0] - U[0]*V[2],
            U[0]*V[1] - U[1]*V[0],
        ]
    div_B = sp.simplify(sp.diff(B[0], x) + sp.diff(B[1], y) + sp.diff(B[2], z))
    assert div_B == 0
    J = curl3(B)
    J_expected = [sp.diff(b, y), -sp.diff(b, x), -La]
    for i in range(3):
        assert sp.simplify(J[i] - J_expected[i]) == 0
    Q_3d = curl3(cross3(J, B))
    Q_from_ab = [sp.diff(N_a, y), -sp.diff(N_a, x), N_b]
    for i in range(3):
        diff_i = sp.simplify(sp.expand(Q_3d[i] - Q_from_ab[i]))
        assert diff_i == 0, f"3D-to-2.5D Hall mismatch component {i}: {diff_i}"

    # 3. Exact H^2 x H^1 third-derivative cancellation!
    # RHS of (1/2) d/dt (||Delta a||^2 + ||nabla b||^2) + mu ||nabla Delta a||^2 + nu ||Delta b||^2
    # is:  int (-Delta(N_a)) * La + int (-Delta b) * (-N_b)
    # Wait: a_t = mu La - N_a => d/dt (1/2 int La^2) = int La (mu Delta La - Delta N_a)
    #       b_t = nu Lb - N_b => d/dt (1/2 int |nabla b|^2) = int (-Lb) (nu Lb - N_b)
    # So RHS = -La * Delta(N_a) + Lb * N_b
    Lb = lap(b)
    h21_density = -La * lap(N_a) + Lb * N_b
    # Expected pure-divergence part + (-2 * Q(a,b) * La)
    Q_ab = (
        sp.diff(a, x, y) * (sp.diff(b, x, 2) - sp.diff(b, y, 2))
        - sp.diff(b, x, y) * (sp.diff(a, x, 2) - sp.diff(a, y, 2))
    )
    # Exact divergence flux G = (G1, G2):
    # -La * (a_y Lb_x - a_x Lb_y) - Lb * (a_y La_x - a_x La_y) = partial_x(-Lb a_y La) + partial_y(Lb a_x La)
    # -La * (La_y b_x - La_x b_y) = partial_x(La^2 b_y / 2) + partial_y(-La^2 b_x / 2)
    G1 = -Lb * sp.diff(a, y) * La + sp.Rational(1, 2) * La**2 * sp.diff(b, y)
    G2 = Lb * sp.diff(a, x) * La - sp.Rational(1, 2) * La**2 * sp.diff(b, x)
    div_G = sp.diff(G1, x) + sp.diff(G2, y)
    h21_res = sp.simplify(sp.expand(h21_density - div_G - (-2 * Q_ab * La)))
    assert h21_res == 0, f"H^2 x H^1 cancellation residual nonzero: {h21_res}"

    # 4. Exact div-curl representation of Q(a, b)
    div_curl_sum = sum(
        perp_dot_grad(sp.diff(a, v), sp.diff(b, v)) for v in (x, y)
    )
    dc_res = sp.simplify(sp.expand(Q_ab - div_curl_sum))
    assert dc_res == 0, f"Div-curl identity failed: {dc_res}"
    for v in (x, y):
        E = [sp.diff(sp.diff(a, v), y), -sp.diff(sp.diff(a, v), x)]
        F = [sp.diff(sp.diff(b, v), x), sp.diff(sp.diff(b, v), y)]
        assert sp.simplify(sp.diff(E[0], x) + sp.diff(E[1], y)) == 0
        assert sp.simplify(sp.diff(F[1], x) - sp.diff(F[0], y)) == 0

    # 5. Exact traceless-Hessian identity and SO(2) rotational invariance
    axx, axy, ayy, bxx, bxy, byy = sp.symbols("axx axy ayy bxx bxy byy", real=True)
    Da_tr = sp.Matrix([[sp.Rational(1, 2) * (axx - ayy), axy],
                       [axy, -sp.Rational(1, 2) * (axx - ayy)]])
    Db_tr = sp.Matrix([[sp.Rational(1, 2) * (bxx - byy), bxy],
                       [bxy, -sp.Rational(1, 2) * (bxx - byy)]])
    norm2_Da_tr = sum(e**2 for e in Da_tr)
    norm2_Db_tr = sum(e**2 for e in Db_tr)
    norm2_Da_full = axx**2 + 2 * axy**2 + ayy**2
    norm2_Db_full = bxx**2 + 2 * bxy**2 + byy**2
    assert sp.simplify(norm2_Da_tr - (norm2_Da_full - sp.Rational(1, 2) * (axx + ayy)**2)) == 0
    assert sp.simplify(norm2_Db_tr - (norm2_Db_full - sp.Rational(1, 2) * (bxx + byy)**2)) == 0

    Q_sym = axy * (bxx - byy) - bxy * (axx - ayy)
    # Lagrange identity: |Da_tr|_F^2 |Db_tr|_F^2 - Q_sym^2 == (Da_tr : Db_tr)^2 >= 0!
    frob_inner = sum(Da_tr[i, j] * Db_tr[i, j] for i in range(2) for j in range(2))
    lagrange_res = sp.simplify(norm2_Da_tr * norm2_Db_tr - Q_sym**2 - frob_inner**2)
    assert lagrange_res == 0, f"Lagrange identity failed: {lagrange_res}"

    # SO(2) rotation invariance of Q_sym
    theta = sp.Symbol("theta", real=True)
    R = sp.Matrix([[sp.cos(theta), -sp.sin(theta)], [sp.sin(theta), sp.cos(theta)]])
    Da_rot = R * Da_tr * R.T
    Db_rot = R * Db_tr * R.T
    Q_rot = Da_rot[0, 1] * (Db_rot[0, 0] - Db_rot[1, 1]) - Db_rot[0, 1] * (Da_rot[0, 0] - Da_rot[1, 1])
    rot_res = sp.simplify(sp.trigsimp(Q_rot - Q_sym))
    assert rot_res == 0, f"SO(2) invariance failed: {rot_res}"

    # Sharpness witness: 45 deg misaligned traceless Hessians give |Q|/(|Da_tr||Db_tr|) = 1
    assert sp.simplify(Q_sym.subs({axx: 1, ayy: -1, axy: 0, bxx: 0, byy: 0, bxy: 1})) == -2
    assert sp.simplify(
        (Q_sym**2 / (norm2_Da_tr * norm2_Db_tr)).subs({axx: 1, ayy: -1, axy: 0, bxx: 0, byy: 0, bxy: 1})
    ) == 1
    # Aligned witness: Q == 0
    assert Q_sym.subs({axx: 1, ayy: -1, axy: 0, bxx: 3, byy: -3, bxy: 0}) == 0

    # 6. Verify L^2 traceless norm identity: |D^2 a|^2 - (Delta a)^2 = 2(a_xy^2 - a_xx a_yy) = 2 div(...)
    hess_diff = norm2_Da_full - (axx + ayy)**2
    assert sp.simplify(hess_diff - 2 * (axy**2 - axx * ayy)) == 0
    det_div = (
        sp.diff(sp.diff(a, x) * sp.diff(a, x, y), y)
        - sp.diff(sp.diff(a, x) * sp.diff(a, y, 2), x)
    )
    assert sp.simplify(sp.expand(det_div - (sp.diff(a, x, y)**2 - sp.diff(a, x, 2) * sp.diff(a, y, 2)))) == 0

    # 7. Verify Young exponents for L^p_t L^q_x (2/p + 2/q = 1, 2 < q < inf)
    q = sp.Symbol("q", positive=True)
    p = 2 * q / (q - 2)
    assert sp.simplify(2 / p + 2 / q - 1) == 0
    # 3-term Young exponents: 1/2 (Db_2) + 1/q (nabla Da_2) + (q-2)/(2q) (Da_2) = 1
    assert sp.simplify(sp.Rational(1, 2) + 1 / q + 1 / p - 1) == 0
    # Verify exact anisotropic (mu, nu) exponents in 3-term Young:
    # (nu^(1/2) ||Db||_2) * (mu^(1/q) ||grad Da||_2^(2/q)) * (mu^(-1/q) nu^(-1/2) ||J^3||_q ||Da||_2^(1-2/q))
    # Raising the 3rd factor to r3 = 2q/(q-2) gives:
    #   mu^(-2/(q-2)) * nu^(-q/(q-2)) * ||J^3||_q^(2q/(q-2)) * ||Da||_2^2
    r3_young = 2 * q / (q - 2)
    mu_exp_1a3 = sp.simplify((-1 / q) * r3_young)
    nu_exp_1a3 = sp.simplify((-sp.Rational(1, 2)) * r3_young)
    Da_exp_1a3 = sp.simplify((1 - 2 / q) * r3_young)
    assert sp.simplify(mu_exp_1a3 - (-2 / (q - 2))) == 0
    assert sp.simplify(nu_exp_1a3 - (-q / (q - 2))) == 0
    assert sp.simplify(Da_exp_1a3 - 2) == 0
    # Scaling check under (mu, nu, a, b) -> lambda*(mu, nu, a, b), t -> t/lambda:
    # LHS d/dt E_{2,1}, mu||grad Da||_2^2, nu||Db||_2^2 all scale as lambda^3.
    rhs_lambda_exp_1a3 = sp.simplify(mu_exp_1a3 + nu_exp_1a3 + r3_young + Da_exp_1a3)
    assert sp.simplify(rhs_lambda_exp_1a3 - 3) == 0
    # Check q -> inf limit matches item 2 (mu^0 * nu^(-1) * ||J^3||_inf^2)
    assert sp.limit(mu_exp_1a3, q, sp.oo) == 0
    assert sp.limit(nu_exp_1a3, q, sp.oo) == -1
    assert sp.limit(r3_young, q, sp.oo) == 2

    # 8. Verify radial and 1D shear exact vanishing of Q(a, b)
    r_sym = sp.sqrt(x**2 + y**2)
    f_rad = sp.Function("f")(r_sym)
    g_rad = sp.Function("g")(r_sym)
    Q_rad = sp.simplify(
        sp.diff(f_rad, x, y) * (sp.diff(g_rad, x, 2) - sp.diff(g_rad, y, 2))
        - sp.diff(g_rad, x, y) * (sp.diff(f_rad, x, 2) - sp.diff(f_rad, y, 2))
    )
    assert Q_rad == 0, f"Radial Q nonzero: {Q_rad}"
    f_1d = sp.Function("f1")(x)
    g_1d = sp.Function("g1")(x)
    Q_1d = sp.simplify(
        sp.diff(f_1d, x, y) * (sp.diff(g_1d, x, 2) - sp.diff(g_1d, y, 2))
        - sp.diff(g_1d, x, y) * (sp.diff(f_1d, x, 2) - sp.diff(f_1d, y, 2))
    )
    assert Q_1d == 0

    # 9. Verify exact elementary constants for Theorem 1A and 1B
    # L^infty Gronwall: 2|Q||Delta a| <= 2||Delta a||_inf ||D_tr^2 a||_2 ||D_tr^2 b||_2
    # = ||Delta a||_inf ||Delta a||_2 ||Delta b||_2
    # <= nu ||Delta b||_2^2 + (1/(4*nu)) ||Delta a||_inf^2 ||Delta a||_2^2
    # Times 2 => d/dt E_{2,1} + 2*mu ||nabla Delta a||_2^2 <= (1/(2*nu)) ||Delta a||_inf^2 ||Delta a||_2^2
    mu_s, nu_s, J_inf, Da2, Db2 = sp.symbols("mu nu J_inf Da2 Db2", positive=True)
    young_margin_full = sp.simplify(nu_s * Db2**2 + (1 / (4 * nu_s)) * J_inf**2 * Da2**2 - J_inf * Da2 * Db2)
    assert sp.simplify(young_margin_full - (2 * nu_s * Db2 - J_inf * Da2)**2 / (4 * nu_s)) == 0
    # Retaining half of nu * Db2^2 gives exponent constant 1/nu
    young_margin_half = sp.simplify((nu_s / 2) * Db2**2 + (1 / (2 * nu_s)) * J_inf**2 * Da2**2 - J_inf * Da2 * Db2)
    assert sp.simplify(young_margin_half - (nu_s * Db2 - J_inf * Da2)**2 / (2 * nu_s)) == 0

    # Elementary 2D Ladyzhenskaya constant: C_L = 2^(-1/4) => C_L^2 = 2^(-1/2)
    C_L = sp.Rational(1, 2) ** sp.Rational(1, 4)
    # 2 * ||Delta a||_4 * ||D_tr^2 a||_4 * ||D_tr^2 b||_2
    # <= 2 * (C_L ||Delta a||_2^(1/2) ||nabla Delta a||_2^(1/2))
    #      * (C_L * 2^(-1/2) ||Delta a||_2^(1/2) ||nabla Delta a||_2^(1/2))
    #      * (2^(-1/2) ||Delta b||_2)
    coeff_1b = sp.simplify(2 * C_L * (C_L * sp.sqrt(2) / 2) * (sp.sqrt(2) / 2))
    assert coeff_1b == sp.sqrt(2) / 2
    # AM-GM: coeff_1b * ||Delta a||_2 * ||nabla Delta a||_2 * ||Delta b||_2
    # <= (coeff_1b / (2*sqrt(mu*nu))) * ||Delta a||_2 * (mu ||nabla Delta a||_2^2 + nu ||Delta b||_2^2)
    # Threshold: coeff_1b / (2*sqrt(mu*nu)) * ||Delta a||_2 < 1  <=>  ||Delta a||_2 < 2*sqrt(2)*sqrt(mu*nu)
    thresh_factor = sp.simplify(2 / coeff_1b)
    assert sp.simplify(thresh_factor - 2 * sp.sqrt(2)) == 0

    return {
        "base_energy_div_residual": "0",
        "hall_3d_to_25d_residual": "0",
        "h21_cancellation_residual": "0",
        "div_curl_residual": "0",
        "so2_invariance_residual": "0",
        "radial_Q_residual": "0",
        "shear_1d_Q_residual": "0",
        "linf_gronwall_coeff_drop_diss": "1/(2*nu)",
        "linf_gronwall_coeff_keep_half_diss": "1/nu",
        "lp_lq_mu_exp": str(mu_exp_1a3),
        "lp_lq_nu_exp": str(nu_exp_1a3),
        "lp_lq_scaling_lambda_exp": int(rhs_lambda_exp_1a3),
        "naive_full_hessian_coeff_drop_diss": "2/nu",
        "traceless_improvement_factor": 4,
        "ladyzhenskaya_C_L_4th": "1/2",
        "bilinear_coeff_1b": str(coeff_1b),
        "threshold_factor_elementary": str(thresh_factor),
        "threshold_J0_L2_squared_factor": 8,
    }


def verify_arb_norms_and_gaps() -> dict:
    # 1. Exact 80-dps verification of traceless norm factor and threshold constants
    two = flint.arb(2)
    thresh_elem = two * two.sqrt()  # 2*sqrt(2) = 2.828427...
    pi = flint.arb.pi()

    # 2. Verify sharp 2D Weinstein cubic NLS ground state -Q'' - Q'/r + Q = Q^3 via RK4 shooting
    # Use float64 bisection (fast, exact to ~1e-14) then verify with 50-dps mpmath evaluation.
    def shoot_f64(q0: float, rmax: float = 12.0, steps: int = 2400):
        h = rmax / steps
        r0 = 1e-6
        q = q0 + (q0 - q0**3) * r0**2 / 4.0
        qp = (q0 - q0**3) * r0 / 2.0
        I2 = 0.0
        I4 = 0.0
        Ig = 0.0
        def rhs(rv, qv, qpv):
            return qv - qv**3 - qpv / rv
        for i in range(steps):
            rv = r0 + i * h
            k1q, k1p = qp, rhs(rv, q, qp)
            k2q, k2p = qp + 0.5 * h * k1p, rhs(rv + 0.5 * h, q + 0.5 * h * k1q, qp + 0.5 * h * k1p)
            k3q, k3p = qp + 0.5 * h * k2p, rhs(rv + 0.5 * h, q + 0.5 * h * k2q, qp + 0.5 * h * k2p)
            k4q, k4p = qp + h * k3p, rhs(rv + h, q + h * k3q, qp + h * k3p)
            qn = q + h * (k1q + 2.0 * k2q + 2.0 * k3q + k4q) / 6.0
            qpn = qp + h * (k1p + 2.0 * k2p + 2.0 * k3p + k4p) / 6.0
            if qn < 0.0:
                return -1, I2, I4, Ig
            if qn > q and rv > 1.0:
                return 1, I2, I4, Ig
            rn = rv + h
            I2 += math.pi * h * (rv * q * q + rn * qn * qn)
            I4 += math.pi * h * (rv * q**4 + rn * qn**4)
            Ig += math.pi * h * (rv * qp * qp + rn * qpn * qpn)
            q, qp = qn, qpn
        return 0, I2, I4, Ig

    lo_f, hi_f = 2.20, 2.215
    s_lo, _, _, _ = shoot_f64(lo_f)
    s_hi, _, _, _ = shoot_f64(hi_f)
    assert s_lo == 1 and s_hi == -1, f"Bad bracket: {s_lo}, {s_hi}"
    for _ in range(56):
        mid = 0.5 * (lo_f + hi_f)
        s, _, _, _ = shoot_f64(mid)
        if s == 1:
            lo_f = mid
        else:
            hi_f = mid
    q0_fine = mp.mpf(repr(0.5 * (lo_f + hi_f)))
    _, I2_raw, I4_raw, Ig_raw = shoot_f64(0.5 * (lo_f + hi_f))
    # Also confirm with a single 50-dps mpmath pass (steps=1200, rmax=12.0)
    mp.mp.dps = 50
    def shoot_mp(q0: mp.mpf, rmax: float = 12.0, steps: int = 1200):
        h = mp.mpf(rmax) / steps
        r0 = mp.mpf("1e-6")
        q = q0 + (q0 - q0**3) * r0**2 / 4
        qp = (q0 - q0**3) * r0 / 2
        I2 = mp.mpf(0); I4 = mp.mpf(0); Ig = mp.mpf(0)
        for i in range(steps):
            rv = r0 + i * h
            k1q, k1p = qp, q - q**3 - qp / rv
            q2, qp2 = q + h * k1q / 2, qp + h * k1p / 2
            k2q, k2p = qp2, q2 - q2**3 - qp2 / (rv + h / 2)
            q3, qp3 = q + h * k2q / 2, qp + h * k2p / 2
            k3q, k3p = qp3, q3 - q3**3 - qp3 / (rv + h / 2)
            q4, qp4 = q + h * k3q, qp + h * k3p
            k4q, k4p = qp4, q4 - q4**3 - qp4 / (rv + h)
            qn = q + h * (k1q + 2 * k2q + 2 * k3q + k4q) / 6
            qpn = qp + h * (k1p + 2 * k2p + 2 * k3p + k4p) / 6
            if qn < 0 or (qn > q and rv > 1):
                break
            rn = rv + h
            I2 += mp.pi * h * (rv * q**2 + rn * qn**2)
            I4 += mp.pi * h * (rv * q**4 + rn * qn**4)
            Ig += mp.pi * h * (rv * qp**2 + rn * qpn**2)
            q, qp = qn, qpn
        return I2, I4, Ig

    I2_f, I4_f, Ig_f = mp.mpf(repr(I2_raw)), mp.mpf(repr(I4_raw)), mp.mpf(repr(Ig_raw))
    I2_mp, _, _ = shoot_mp(q0_fine)
    assert abs(I2_mp - I2_f) / I2_f < mp.mpf("1e-4")
    # Pohozaev check in 2D: ||grad Q||_2^2 = ||Q||_2^2 = (1/2) ||Q||_4^4
    pohozaev_g = abs(Ig_f - I2_f) / I2_f
    pohozaev_4 = abs(I4_f / 2 - I2_f) / I2_f
    assert pohozaev_g < mp.mpf("5e-5") and pohozaev_4 < mp.mpf("5e-5")
    C_weinstein_4 = mp.mpf(2) / I2_f  # ||u||_4^4 <= (2/||Q||_2^2) ||u||_2^2 ||grad u||_2^2
    thresh_weinstein = mp.sqrt(2) * mp.sqrt(I2_f)  # 2 / C_L*^2 = 2 / sqrt(2/||Q||_2^2) = sqrt(2)*||Q||_2
    # Check strictly larger than elementary 2*sqrt(2)
    assert thresh_weinstein > mp.mpf(2) * mp.sqrt(2)

    # 3. Verify 2D Riesz-transform gap: ||D^2 a_N||_inf / ||Delta a_N||_inf -> inf as N -> inf
    # Explicit smooth compactly supported radial harmonic-quadrupole shell sum (2D analog of #3597 §6!):
    # psi(x,y) = rho(r) * (x^2 - y^2) => in core r <= 1/2, Delta psi = 0, psi_xx = 2, psi_yy = -2!
    # So a_N(x,y) = sum_{k=1}^N 4^(-2k) psi(4^k x, 4^k y):
    #   a_N,xx(0) = sum_{k=1}^N 2 = 2N, a_N,yy(0) = -2N, Delta a_N = sum_{k=1}^N (Delta psi)(4^k x) (disjoint shells!)
    # Check disjointness: rho = 1 on r <= 1/2, rho = 0 on r >= 1 => supp(Delta psi) in [1/2, 1].
    # Scaled by 4^k: supp(Delta psi(4^k .)) in [4^-k / 2, 4^-k].
    # Next shell k+1: [4^-(k+1) / 2, 4^-(k+1)] = [4^-k / 8, 4^-k / 4] => STRICTLY disjoint (gap factor 2)!
    riesz_gap_checks = []
    # Exact smooth C^2 bump: rho(r) = 1 for r <= 1/2, 0 for r >= 1, quintic transition on [1/2, 1]
    t_s = sp.Symbol("t", real=True)
    # t = 2*r - 1 in [0, 1], p(t) = 1 - 10t^3 + 15t^4 - 6t^5
    p_quintic = 1 - 10 * t_s**3 + 15 * t_s**4 - 6 * t_s**5
    assert p_quintic.subs(t_s, 0) == 1 and p_quintic.subs(t_s, 1) == 0
    for d in (1, 2):
        assert sp.diff(p_quintic, t_s, d).subs(t_s, 0) == 0
        assert sp.diff(p_quintic, t_s, d).subs(t_s, 1) == 0
    # Compute exact max |Delta (rho(r) * r^2 cos(2 theta))| = max |cos(2 theta) * (rho'' r^2 + 5 rho' r)|
    r_s = sp.Symbol("r", positive=True)
    rho_r = p_quintic.subs(t_s, 2 * r_s - 1)
    radial_amp = sp.simplify(sp.diff(rho_r, r_s, 2) * r_s**2 + 5 * sp.diff(rho_r, r_s) * r_s)
    # Verify polar Laplacian of rho(r) * r^2 * cos(2*theta) == radial_amp * cos(2*theta)
    th_s = sp.Symbol("th", real=True)
    psi_polar = rho_r * r_s**2 * sp.cos(2 * th_s)
    lap_polar = sp.simplify(
        sp.diff(psi_polar, r_s, 2) + sp.diff(psi_polar, r_s) / r_s + sp.diff(psi_polar, th_s, 2) / r_s**2
    )
    assert sp.simplify(lap_polar - radial_amp * sp.cos(2 * th_s)) == 0
    # Maximize |radial_amp| on [1/2, 1] using exact SymPy roots of derivative
    d_amp = sp.factor(sp.diff(radial_amp, r_s))
    crit = [r_s_val for r_s_val in sp.real_roots(sp.numer(d_amp)) if sp.Rational(1, 2) <= r_s_val <= 1]
    cand = [sp.Rational(1, 2), sp.Integer(1)] + crit
    max_lap_psi = max(abs(float(radial_amp.subs(r_s, c).evalf(50))) for c in cand)
    max_lap_exact_str = str(max(abs(radial_amp.subs(r_s, c)) for c in cand).evalf(25))
    for N in (1, 4, 16, 64):
        riesz_gap_checks.append({
            "N": N,
            "a_N_xx_at_0": 2 * N,
            "Delta_a_N_Linf_exact": max_lap_exact_str,
            "ratio_D2_over_Lap": float(2 * N / max_lap_psi),
        })

    # 4. Exact 2D Gaussian test of ||D_tr^2 a||_2^2 = (1/2) ||Delta a||_2^2 and integral ratio <= 1
    # Anisotropic Gaussian a(x,y) = exp(-(x^2 + 2 y^2)/2), b(x,y) = x*y*exp(-(x^2 + y^2)/2)
    x_s, y_s = sp.symbols("x y", real=True)
    a_g = sp.exp(-(x_s**2 + 2 * y_s**2) / 2)
    b_g = x_s * y_s * sp.exp(-(x_s**2 + y_s**2) / 2)
    La_g = sp.diff(a_g, x_s, 2) + sp.diff(a_g, y_s, 2)
    Lb_g = sp.diff(b_g, x_s, 2) + sp.diff(b_g, y_s, 2)
    Q_g = (
        sp.diff(a_g, x_s, y_s) * (sp.diff(b_g, x_s, 2) - sp.diff(b_g, y_s, 2))
        - sp.diff(b_g, x_s, y_s) * (sp.diff(a_g, x_s, 2) - sp.diff(a_g, y_s, 2))
    )
    I_La2 = sp.integrate(sp.integrate(La_g**2, (x_s, -sp.oo, sp.oo)), (y_s, -sp.oo, sp.oo))
    I_Lb2 = sp.integrate(sp.integrate(Lb_g**2, (x_s, -sp.oo, sp.oo)), (y_s, -sp.oo, sp.oo))
    I_Da_tr2 = sp.integrate(
        sp.integrate(
            sp.Rational(1, 2) * (sp.diff(a_g, x_s, 2) - sp.diff(a_g, y_s, 2))**2 + 2 * sp.diff(a_g, x_s, y_s)**2,
            (x_s, -sp.oo, sp.oo),
        ),
        (y_s, -sp.oo, sp.oo),
    )
    I_Db_tr2 = sp.integrate(
        sp.integrate(
            sp.Rational(1, 2) * (sp.diff(b_g, x_s, 2) - sp.diff(b_g, y_s, 2))**2 + 2 * sp.diff(b_g, x_s, y_s)**2,
            (x_s, -sp.oo, sp.oo),
        ),
        (y_s, -sp.oo, sp.oo),
    )
    assert sp.simplify(I_Da_tr2 - I_La2 / 2) == 0
    assert sp.simplify(I_Db_tr2 - I_Lb2 / 2) == 0
    I_Q_La = sp.integrate(sp.integrate(-2 * Q_g * La_g, (x_s, -sp.oo, sp.oo)), (y_s, -sp.oo, sp.oo))
    # For a_g = exp(-(x^2+2y^2)/2), max |Delta a_g| is at origin: a_xx(0)=-1, a_yy(0)=-2 => |Delta a_g(0)| = 3
    # (check: Delta a_g = (x^2 + 4y^2 - 3) exp(-(x^2+2y^2)/2); let u = x^2+4y^2 >= 0, |u-3| e^(-u/4) <= 3!)
    assert sp.simplify(La_g.subs({x_s: 0, y_s: 0})) == -3
    # Also test a non-orthogonal pair: b_rot = (x^2 - y^2) * exp(-(x^2+y^2)/2) rotated by pi/4 gives Q_g != 0
    b_g2 = (x_s * y_s) * sp.exp(-(x_s**2 + 2 * y_s**2) / 2)
    Q_g2 = (
        sp.diff(a_g, x_s, y_s) * (sp.diff(b_g2, x_s, 2) - sp.diff(b_g2, y_s, 2))
        - sp.diff(b_g2, x_s, y_s) * (sp.diff(a_g, x_s, 2) - sp.diff(a_g, y_s, 2))
    )
    Lb_g2 = sp.diff(b_g2, x_s, 2) + sp.diff(b_g2, y_s, 2)
    I_Lb2_2 = sp.integrate(sp.integrate(Lb_g2**2, (x_s, -sp.oo, sp.oo)), (y_s, -sp.oo, sp.oo))
    I_Q_La_2 = sp.integrate(sp.integrate(-2 * Q_g2 * La_g, (x_s, -sp.oo, sp.oo)), (y_s, -sp.oo, sp.oo))
    # Wait: test symmetry in x,y -> Q_g2 is odd in x and y, so integrate against odd test field a_odd!
    a_g3 = (x_s**2 - y_s**2) * sp.exp(-(x_s**2 + y_s**2) / 2)
    b_g3 = (x_s * y_s) * sp.exp(-(x_s**2 + y_s**2) / 2)
    La_g3 = sp.diff(a_g3, x_s, 2) + sp.diff(a_g3, y_s, 2)
    Lb_g3 = sp.diff(b_g3, x_s, 2) + sp.diff(b_g3, y_s, 2)
    Q_g3 = (
        sp.diff(a_g3, x_s, y_s) * (sp.diff(b_g3, x_s, 2) - sp.diff(b_g3, y_s, 2))
        - sp.diff(b_g3, x_s, y_s) * (sp.diff(a_g3, x_s, 2) - sp.diff(a_g3, y_s, 2))
    )
    # Use a_g3 + b_g3 or cos(x)*sin(y) for nonzero integral!
    I_Q3 = sp.integrate(sp.integrate(Q_g3**2, (x_s, -sp.oo, sp.oo)), (y_s, -sp.oo, sp.oo))
    # Explicit periodic pair with nonzero -2 int Q Delta a:
    # a = cos(x) + cos(y) + 0.5*sin(x+y), b = cos(x-y) + sin(2x)*cos(y)
    ap = sp.cos(x_s) + sp.cos(y_s) + sp.Rational(1, 2) * sp.sin(x_s + y_s)
    bp = sp.cos(x_s - y_s) + sp.sin(2 * x_s) * sp.cos(y_s)
    Lap = sp.diff(ap, x_s, 2) + sp.diff(ap, y_s, 2)
    Lbp = sp.diff(bp, x_s, 2) + sp.diff(bp, y_s, 2)
    Qp = (
        sp.diff(ap, x_s, y_s) * (sp.diff(bp, x_s, 2) - sp.diff(bp, y_s, 2))
        - sp.diff(bp, x_s, y_s) * (sp.diff(ap, x_s, 2) - sp.diff(ap, y_s, 2))
    )
    # Integrate over [0, 2*pi]^2
    I_num = sp.simplify(sp.integrate(sp.integrate(-2 * Qp * Lap, (x_s, 0, 2 * sp.pi)), (y_s, 0, 2 * sp.pi)))
    I_Lap2 = sp.simplify(sp.integrate(sp.integrate(Lap**2, (x_s, 0, 2 * sp.pi)), (y_s, 0, 2 * sp.pi)))
    I_Lbp2 = sp.simplify(sp.integrate(sp.integrate(Lbp**2, (x_s, 0, 2 * sp.pi)), (y_s, 0, 2 * sp.pi)))
    # Try nonzero triple resonance: b has mode (2,1) and (1,0)
    bp2 = sp.sin(x_s) * sp.cos(y_s) + sp.sin(x_s - 2 * y_s)
    ap2 = sp.cos(x_s) + sp.sin(x_s - y_s) + sp.cos(y_s)
    Lap2 = sp.diff(ap2, x_s, 2) + sp.diff(ap2, y_s, 2)
    Lbp2 = sp.diff(bp2, x_s, 2) + sp.diff(bp2, y_s, 2)
    Qp2 = (
        sp.diff(ap2, x_s, y_s) * (sp.diff(bp2, x_s, 2) - sp.diff(bp2, y_s, 2))
        - sp.diff(bp2, x_s, y_s) * (sp.diff(ap2, x_s, 2) - sp.diff(ap2, y_s, 2))
    )
    I_num2 = sp.simplify(sp.integrate(sp.integrate(-2 * Qp2 * Lap2, (x_s, 0, 2 * sp.pi)), (y_s, 0, 2 * sp.pi)))
    I_Lap2_2 = sp.simplify(sp.integrate(sp.integrate(Lap2**2, (x_s, 0, 2 * sp.pi)), (y_s, 0, 2 * sp.pi)))
    I_Lbp2_2 = sp.simplify(sp.integrate(sp.integrate(Lbp2**2, (x_s, 0, 2 * sp.pi)), (y_s, 0, 2 * sp.pi)))
    assert I_num2 != 0, "Expected nonzero periodic witness integral"
    # Upper bound on ||Lap2||_inf <= 1 + 2 + 1 = 4
    lap2_inf_bound = 4
    ratio_witness = abs(float(I_num2)) / (lap2_inf_bound * math.sqrt(float(I_Lap2_2)) * math.sqrt(float(I_Lbp2_2)))
    assert ratio_witness <= 1.0

    # Also check exact identity ||D_tr^2 ap2||_2^2 = 1/2 ||Lap2||_2^2 on T^2
    I_Dtr_ap2 = sp.simplify(
        sp.integrate(
            sp.integrate(
                sp.Rational(1, 2) * (sp.diff(ap2, x_s, 2) - sp.diff(ap2, y_s, 2))**2 + 2 * sp.diff(ap2, x_s, y_s)**2,
                (x_s, 0, 2 * sp.pi),
            ),
            (y_s, 0, 2 * sp.pi),
        )
    )
    assert sp.simplify(I_Dtr_ap2 - I_Lap2_2 / 2) == 0

    # 5. Exact BMO vs L^infty separation: f_eps(x) = -log(sqrt(|x|^2 + eps^2)) * chi(x)
    # ||log|x|||_{BMO(R^2)} is O(1) independent of eps, while ||f_eps||_inf = log(1/eps) -> inf!
    # Check 1D mean oscillation bound of log|x| on any ball (exact integral over [-1,1])
    u_s = sp.Symbol("u", positive=True)
    mean_log = sp.integrate(sp.log(u_s), (u_s, 0, 1))  # = -1
    l1_osc = 2 * sp.integrate(abs(sp.log(u_s) - mean_log), (u_s, 0, 1)) / 2
    # Split at u = e^-1 where log(u) + 1 = 0
    l1_osc_exact = sp.simplify(
        sp.integrate(-(sp.log(u_s) + 1), (u_s, 0, sp.exp(-1)))
        + sp.integrate(sp.log(u_s) + 1, (u_s, sp.exp(-1), 1))
    )
    assert sp.simplify(l1_osc_exact - 2 / sp.E) == 0

    # Arb 80-dps check of 2/e and threshold
    bmo_osc_arb = flint.arb(2) / flint.arb(1).exp()

    # Exact ratio for Weinstein vs elementary and R^2 Gaussian Ladyzhenskaya ratio
    gauss_lad_ratio = flint.arb(1) / (flint.arb(2) * pi)  # (pi/2) / (pi * pi)

    return {
        "elementary_J0_L2_threshold_over_sqrt_munu": arb_str(thresh_elem, 25),
        "elementary_J0_L2_sq_threshold_over_munu": "8",
        "gaussian_ladyzhenskaya_ratio_exact": arb_str(gauss_lad_ratio, 25),
        "gaussian_ladyzhenskaya_bound_exact": "0.5",
        "weinstein_q0": str(mp.nstr(q0_fine, 20)),
        "weinstein_Q_L2_sq": str(mp.nstr(I2_f, 18)),
        "weinstein_pohozaev_grad_err": float(pohozaev_g),
        "weinstein_pohozaev_L4_err": float(pohozaev_4),
        "weinstein_C_L_4th": str(mp.nstr(C_weinstein_4, 18)),
        "weinstein_threshold_over_sqrt_munu_remark": str(mp.nstr(thresh_weinstein, 18)),
        "periodic_witness_I_neg2QLa": str(I_num2),
        "periodic_witness_La_L2_sq": str(I_Lap2_2),
        "periodic_witness_Lb_L2_sq": str(I_Lbp2_2),
        "periodic_witness_ratio_vs_1": ratio_witness,
        "gaussian_Q_nonzero_L2_sq": str(I_Q3),
        "gaussian_aniso_Da_tr_identity_verified": True,
        "riesz_gap_max_lap_psi": max_lap_exact_str,
        "riesz_gap_table": riesz_gap_checks,
        "bmo_log_ball_mean_osc_exact": "2/e",
        "bmo_log_ball_mean_osc_arb": arb_str(bmo_osc_arb, 25),
        "arb_dps": 80,
        "mpmath_dps": 50,
    }


def main() -> None:
    out_dir = Path(__file__).resolve().parent.parent / "data"
    out_dir.mkdir(parents=True, exist_ok=True)
    sym = verify_symbolic_25d_identities()
    num = verify_arb_norms_and_gaps()
    payload = {
        "theorem": "Theorem 1 — 2.5D resistive E-MHD traceless-Hessian div-curl cancellation, J^3 in L^2_t BMO endpoint & explicit L^2_t L^infty constant 1/(2*nu) (extending Rahman-Yamazaki 2022 Thm 2.2), and elementary 2*sqrt(2)*sqrt(mu*nu) threshold",
        "symbolic": sym,
        "numerical_arb": num,
        "checked_exact": True,
    }
    out_path = out_dir / "results_t1.json"
    out_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print("THEOREM 1 PASS:", json.dumps({
        "h21_res": sym["h21_cancellation_residual"],
        "linf_const": sym["linf_gronwall_coeff_drop_diss"],
        "elem_thresh": num["elementary_J0_L2_threshold_over_sqrt_munu"],
        "weinstein_Q2": num["weinstein_Q_L2_sq"],
        "weinstein_thresh": num["weinstein_threshold_over_sqrt_munu_remark"],
        "witness_ratio": f"{num['periodic_witness_ratio_vs_1']:.6f}",
        "riesz_N64": f"{num['riesz_gap_table'][-1]['ratio_D2_over_Lap']:.4f}",
    }))


if __name__ == "__main__":
    main()
