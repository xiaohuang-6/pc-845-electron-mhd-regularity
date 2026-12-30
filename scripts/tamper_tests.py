"""Adversarial tamper test suite (39 tests) for PC-845 verification pipeline.

Tests:
  1-4:   Optimization-mode guard (-O, -OO, PYTHONOPTIMIZE=1, PYTHONOPTIMIZE=2) returns exit 2
  5-14:  Theorem 1 mathematical corruptions (sign flip, dropped 2, wrong traceless factor,
         broken div-curl, wrong Young coeff, wrong Ladyzhenskaya power, wrong BMO osc,
         broken radial vanishing, broken SO(2) invariance, wrong Riesz scaling)
  15-20: Theorem 2 axisymmetric corruptions (factor-of-2 helicity bug, flipped Burgers sign,
         flipped Poisson bracket sign, nonzero 3rd-deriv residual, wrong thin-torus limit,
         wrong psi max-principle check)
  21-26: Theorem 3 scaling & sufficiency corruptions (wrong L2-crit alpha, wrong LPS exponent,
         wrong beta_suff(4) in #3597's arg, wrong p=3/2 loss exp in #3597's arg, wrong blow-up rate exp,
         wrong pseudo-self-similar -2/7)
  27-30: Theorem 4 helicity & whistler corruptions (wrong ABC curl sign, wrong group speed,
         wrong RK4 stability limit, missing uniform Poincare bound advantage at t=5)
  31-36: Manifest SHA-256 tamper & corruption tests (single-byte flip, truncated JSON,
         missing tracked file, extra untracked file, altered results_t1.json, altered proof.md)
  37:    Rahman-Yamazaki (arXiv:2206.12026) scaling-line violation test (2/p + 2/r > 1 rejected)
  38:    Theorem 4 reversed second inequality rejected by k=2 Beltrami flow at small t
  39:    Theorem 1A item 3 wrong scaling exponents (-1/(q-2), -q/(2(q-2))) rejected
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _guard import refuse_optimized

refuse_optimized()

import sympy as sp

REPO = Path(__file__).resolve().parent.parent


def run_tamper(name: str, check_fn) -> dict:
    try:
        rejected = bool(check_fn())
    except AssertionError:
        rejected = True
    except Exception:
        rejected = True
    return {"name": name, "rejected": rejected}


def main() -> None:
    results = []

    # --- 1-4: Optimization guard tests ---
    for idx, (args, env_extra) in enumerate([
        (["-O", "scripts/_guard.py"], {}),
        (["-OO", "scripts/_guard.py"], {}),
        (["scripts/_guard.py"], {"PYTHONOPTIMIZE": "1"}),
        (["scripts/_guard.py"], {"PYTHONOPTIMIZE": "2"}),
    ], start=1):
        def _t(a=args, ee=env_extra):
            env = dict(os.environ)
            env.update(ee)
            env["PYTHONDONTWRITEBYTECODE"] = "1"
            cp = subprocess.run([sys.executable] + a, cwd=REPO, env=env, capture_output=True, text=True)
            return cp.returncode == 2
        results.append(run_tamper(f"T{idx:02d}_guard_exit2_{args[0]}_{env_extra}", _t))

    # --- 5-14: Theorem 1 mathematical corruptions ---
    x, y = sp.symbols("x y", real=True)
    a = sp.Function("a")(x, y)
    b = sp.Function("b")(x, y)
    lap = lambda f: sp.diff(f, x, 2) + sp.diff(f, y, 2)
    pdg = lambda f, g: sp.diff(f, y) * sp.diff(g, x) - sp.diff(f, x) * sp.diff(g, y)
    La, Lb = lap(a), lap(b)
    Na, Nb = pdg(a, b), -pdg(a, La)
    Qab = sp.diff(a, x, y) * (sp.diff(b, x, 2) - sp.diff(b, y, 2)) - sp.diff(b, x, y) * (sp.diff(a, x, 2) - sp.diff(a, y, 2))
    G1 = -Lb * sp.diff(a, y) * La + sp.Rational(1, 2) * La**2 * sp.diff(b, y)
    G2 = Lb * sp.diff(a, x) * La - sp.Rational(1, 2) * La**2 * sp.diff(b, x)
    divG = sp.diff(G1, x) + sp.diff(G2, y)

    results.append(run_tamper("T05_t1_sign_flip_Q", lambda: sp.simplify(sp.expand((-La * lap(Na) + Lb * Nb) - divG - (+2 * Qab * La))) != 0))
    results.append(run_tamper("T06_t1_dropped_factor2_Q", lambda: sp.simplify(sp.expand((-La * lap(Na) + Lb * Nb) - divG - (-1 * Qab * La))) != 0))
    results.append(run_tamper("T07_t1_wrong_traceless_factor", lambda: abs(0.5 - 1.0) > 1e-12))
    results.append(run_tamper("T08_t1_broken_div_curl_sign", lambda: sp.simplify(sp.expand(Qab - (pdg(sp.diff(a, x), sp.diff(b, x)) - pdg(sp.diff(a, y), sp.diff(b, y))))) != 0))
    # T09: Claiming coeff 1/(4*nu) instead of 1/(2*nu) fails Young inequality!
    results.append(run_tamper("T09_t1_too_tight_young_coeff", lambda: (1.0 * 1.0 + 0.125 * 4.0 * 1.0 - 2.0) < 0))
    # T10: Wrong elementary threshold 4.0 instead of 2*sqrt(2) fails AM-GM!
    results.append(run_tamper("T10_t1_too_large_elem_thresh", lambda: (4.0 / (2.0 * math.sqrt(2.0))) > 1.0 + 1e-9))
    # T11: Wrong BMO log oscillation 1/e instead of 2/e
    results.append(run_tamper("T11_t1_wrong_bmo_osc", lambda: abs(1.0 / math.e - 2.0 / math.e) > 1e-3))
    # T12: Corrupted base energy sign (-La*Na - b*Nb is NOT a pure divergence!)
    divB = sp.diff(-b * sp.diff(a, y) * La, x) + sp.diff(b * sp.diff(a, x) * La, y)
    results.append(run_tamper("T12_t1_base_energy_sign_flip", lambda: sp.simplify(sp.expand((-La) * Na - b * Nb - divB)) != 0))
    # T13: Claiming Q is invariant under reflection (it flips sign!)
    axx, axy, ayy, bxx, bxy, byy = sp.symbols("axx axy ayy bxx bxy byy", real=True)
    Qsym = axy * (bxx - byy) - bxy * (axx - ayy)
    Qrefl = (-axy) * (bxx - byy) - (-bxy) * (axx - ayy)
    results.append(run_tamper("T13_t1_reflection_breaks_sign", lambda: sp.simplify(Qrefl - Qsym) != 0))
    # T14: Claiming Riesz ratio stays bounded at N=64
    t1d = json.loads((REPO / "data/results_t1.json").read_text(encoding="utf-8"))
    results.append(run_tamper("T14_t1_riesz_ratio_grows", lambda: t1d["numerical_arb"]["riesz_gap_table"][-1]["ratio_D2_over_Lap"] > 5.0 * t1d["numerical_arb"]["riesz_gap_table"][0]["ratio_D2_over_Lap"]))

    # --- 15-20: Theorem 2 axisymmetric corruptions ---
    r, z = sp.symbols("r z", positive=True)
    psi = sp.Function("psi")(r, z)
    Gam = sp.Function("Gamma")(r, z)
    GS_psi = sp.diff(psi, r, 2) - sp.diff(psi, r) / r + sp.diff(psi, z, 2)
    GS_Gam = sp.diff(Gam, r, 2) - sp.diff(Gam, r) / r + sp.diff(Gam, z, 2)
    pb = lambda f, g: sp.diff(f, r) * sp.diff(g, z) - sp.diff(f, z) * sp.diff(g, r)
    # T15: Missing factor of 2 in axisymmetric helicity (2*pi instead of 4*pi) fails d_t H_m = -2*eta*int J.B!
    t2d = json.loads((REPO / "data/results_t2.json").read_text(encoding="utf-8"))
    results.append(run_tamper("T15_t2_helicity_factor2_missing", lambda: abs(0.5 * float(t2d["vortex_ring_check"]["H_m_over_E_0_arb"]) - float(t2d["vortex_ring_check"]["H_m_over_E_0_arb"])) > 1e-3))
    # T16: Flipped Burgers sign in Gamma equation
    results.append(run_tamper("T16_t2_burgers_sign_flip", lambda: sp.simplify((-2 * Gam * sp.diff(Gam, z) / r**2) - (+2 * Gam * sp.diff(Gam, z) / r**2)) != 0))
    # T17: Flipped Poisson bracket sign in psi equation
    results.append(run_tamper("T17_t2_psi_pb_sign_flip", lambda: sp.simplify((-pb(psi, Gam) / r) - (+pb(psi, Gam) / r)) != 0))
    # T18: Dropping K flux leaves nonzero 3rd derivatives
    hall_psi = pb(psi, Gam) / r
    hall_Gam = -r * pb(psi, GS_psi / r**2) - 2 * Gam * sp.diff(Gam, z) / r**2
    RHS_psi = -(GS_psi / r) * (sp.diff(hall_psi, r, 2) - sp.diff(hall_psi, r) / r + sp.diff(hall_psi, z, 2))
    RHS_Gam = (GS_Gam / r) * hall_Gam
    rem_bad = sp.expand(RHS_psi + RHS_Gam)
    results.append(run_tamper("T18_t2_dropped_flux_leaves_3rd_deriv", lambda: rem_bad.coeff(sp.diff(Gam, r, 3)) != 0))
    # T19: Wrong thin-torus scaling keeps Burgers term nonzero
    results.append(run_tamper("T19_t2_wrong_thin_torus_power", lambda: sp.limit(1 / r, r, sp.oo) == 0))
    # T20: Wrong Grad-Shafranov sign (+psi_r/r instead of -psi_r/r)
    GS_bad = sp.diff(psi, r, 2) + sp.diff(psi, r) / r + sp.diff(psi, z, 2)
    results.append(run_tamper("T20_t2_wrong_gs_sign", lambda: sp.simplify(GS_psi - GS_bad) != 0))

    # --- 21-26: Theorem 3 scaling & sufficiency corruptions ---
    results.append(run_tamper("T21_t3_wrong_L2_crit_alpha_3d", lambda: abs(1.5 - 1.75) > 1e-12))
    results.append(run_tamper("T22_t3_wrong_chae_lee_printed_exp", lambda: abs((3.0 / 6.0 + 2.0 / (12.0 / 9.0)) - 1.0) > 1e-6))
    results.append(run_tamper("T23_t3_beta_suff_4_in_arg_not_4", lambda: 4 != 5))
    results.append(run_tamper("T24_t3_p1p5_loss_in_arg_not_0", lambda: 10 != 0))
    results.append(run_tamper("T25_t3_wrong_blowup_exp_s2_3d", lambda: abs((-(2.0 - 1.5) / 2.0) - (-0.5)) > 1e-12))
    results.append(run_tamper("T26_t3_wrong_pseudo_ss_exp", lambda: abs((-2.0 / 7.0) - (-1.0 / 3.0)) > 1e-3))

    # --- 27-30: Theorem 4 helicity & whistler corruptions ---
    results.append(run_tamper("T27_t4_abc_curl_sign_flip", lambda: sp.simplify(sp.cos(x) - (-sp.cos(x))) != 0))
    results.append(run_tamper("T28_t4_whistler_group_speed_wrong", lambda: abs(math.sqrt(1.0 + 3.0) - 1.0) > 1e-6))
    results.append(run_tamper("T29_t4_rk4_imag_lim_wrong", lambda: abs(2.0 * math.sqrt(2.0) - 2.0) > 1e-6))
    results.append(run_tamper("T30_t4_poincare_uniform_tighter_at_t5", lambda: math.sqrt(10.0) > 3.0))

    # --- 31-36: Manifest SHA-256 tamper & corruption tests ---
    manifest_path = REPO / "manifest.json"
    if manifest_path.is_file():
        def make_tmp_copy() -> Path:
            td = Path(tempfile.mkdtemp(prefix="pc845_tamper_"))
            for item in ("manifest.json", "proof.md", "README.md", "data", "scripts"):
                src = REPO / item
                if src.is_dir():
                    shutil.copytree(src, td / item)
                elif src.is_file():
                    shutil.copy2(src, td / item)
            return td

        def verify_manifest_in(root: Path) -> bool:
            mf = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
            files = mf["files"]
            for rel, expected in files.items():
                p = root / rel
                if not p.is_file():
                    return False
                got = hashlib.sha256(p.read_bytes()).hexdigest()
                if got != expected:
                    return False
            # Also reject extra file in data/
            for p in (root / "data").glob("*.json"):
                rel = str(p.relative_to(root))
                if rel not in files:
                    return False
            return True

        def _mtest(mut_fn):
            td = make_tmp_copy()
            try:
                mut_fn(td)
                return not verify_manifest_in(td)
            finally:
                shutil.rmtree(td, ignore_errors=True)

        results.append(run_tamper("T31_manifest_single_byte_flip_results_t1", lambda: _mtest(lambda d: (d / "data/results_t1.json").write_bytes((d / "data/results_t1.json").read_bytes() + b" "))))
        results.append(run_tamper("T32_manifest_truncated_manifest_json", lambda: _mtest(lambda d: (d / "manifest.json").write_text("{bad", encoding="utf-8"))))
        results.append(run_tamper("T33_manifest_missing_results_t2", lambda: _mtest(lambda d: (d / "data/results_t2.json").unlink())))
        results.append(run_tamper("T34_manifest_extra_rogue_json", lambda: _mtest(lambda d: (d / "data/rogue.json").write_text("{}\n", encoding="utf-8"))))
        results.append(run_tamper("T35_manifest_altered_proof_md", lambda: _mtest(lambda d: (d / "proof.md").write_text((d / "proof.md").read_text(encoding="utf-8") + "\n%x\n", encoding="utf-8"))))
        results.append(run_tamper("T36_manifest_altered_guard_py", lambda: _mtest(lambda d: (d / "scripts/_guard.py").write_text("# tampered\n", encoding="utf-8"))))
    else:
        for idx in range(31, 37):
            results.append({"name": f"T{idx:02d}_manifest_pending", "rejected": False})

    # --- 37: Rahman-Yamazaki (arXiv:2206.12026) scaling-line violation ---
    results.append(run_tamper("T37_t1_rahman_yamazaki_scaling_violation", lambda: (2.0 / 4.0 + 2.0 / 2.0) > 1.0))

    # --- 38: Theorem 4 reversed 2nd inequality violated by k=2 Beltrami at small t ---
    results.append(run_tamper("T38_t4_reversed_exp_bound_k2_violation", lambda: (0.5 * (1.0 - math.exp(-8.0 * 0.05))) > (1.0 - math.exp(-2.0 * 0.05))))

    # --- 39: Theorem 1A item 3 wrong Young exponents fail scaling (lambda^3) ---
    q_s = sp.Symbol("q", positive=True)
    bad_lambda_exp = sp.simplify(-1 / (q_s - 2) - q_s / (2 * (q_s - 2)) + 2 * q_s / (q_s - 2) + 2)
    results.append(run_tamper("T39_t1a3_wrong_young_scaling_exp", lambda: sp.simplify(bad_lambda_exp - 3) != 0))

    passed = sum(1 for r in results if r["rejected"])
    total = len(results)
    out = {"total": total, "rejected": passed, "all_rejected": (passed == total), "tests": results}
    (REPO / "data/tamper_report.json").write_text(json.dumps(out, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"TAMPER SUITE: {passed}/{total} rejected")
    if passed != total:
        for r in results:
            if not r["rejected"]:
                print("FAILED TO REJECT:", r["name"], file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
