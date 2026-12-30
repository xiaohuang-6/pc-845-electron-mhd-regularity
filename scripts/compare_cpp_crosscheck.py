"""Compare independent zero-dependency ISO C++17 cross-check against Python/SymPy/Arb/NumPy outputs."""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _guard import refuse_optimized

refuse_optimized()

import sympy as sp


def rel_err(a: float, b: float) -> float:
    return abs(a - b) / max(abs(b), 1e-30)


def abs_or_rel_err(a: float, b: float, scale: float = 1.0) -> float:
    return abs(a - b) / max(abs(b), scale)


def main() -> None:
    data = Path(__file__).resolve().parent.parent / "data"
    cpp = json.loads((data / "cpp_crosscheck.json").read_text(encoding="utf-8"))
    t1 = json.loads((data / "results_t1.json").read_text(encoding="utf-8"))
    t2 = json.loads((data / "results_t2.json").read_text(encoding="utf-8"))
    t4 = json.loads((data / "results_t4.json").read_text(encoding="utf-8"))
    sim = json.loads((data / "results_sim_25d.json").read_text(encoding="utf-8"))

    t1n = t1["numerical_arb"]
    snap_py = sim["cpp_rhs_snapshot_N16"]
    snap_cpp = cpp["snap_N16"]

    errs = {
        "T1_elementary_threshold": rel_err(cpp["elementary_J0_threshold"], float(t1n["elementary_J0_L2_threshold_over_sqrt_munu"])),
        "T1_bmo_log_mean_osc": rel_err(cpp["bmo_log_mean_osc"], float(t1n["bmo_log_ball_mean_osc_arb"])),
        "T1_riesz_gap_max_lap": rel_err(cpp["riesz_gap_max_lap"], float(t1n["riesz_gap_max_lap_psi"])),
        "T1_weinstein_Q2": rel_err(cpp["weinstein_Q_L2_sq"], float(t1n["weinstein_Q_L2_sq"])),
        "T1_weinstein_threshold": rel_err(cpp["weinstein_threshold"], float(t1n["weinstein_threshold_over_sqrt_munu_remark"])),
        "T1_snap_I_neg2QLa": rel_err(snap_cpp["I_neg2QLa"], snap_py["I_neg2QLa"]),
        "T1_snap_La_L2sq": rel_err(snap_cpp["La_L2sq"], snap_py["La_L2sq"]),
        "T1_snap_Lb_L2sq": rel_err(snap_cpp["Lb_L2sq"], snap_py["Lb_L2sq"]),
        "T1_snap_Da_tr_L2sq": rel_err(snap_cpp["Da_tr_L2sq"], snap_py["Da_tr_L2sq"]),
        "T1_snap_Db_tr_L2sq": rel_err(snap_cpp["Db_tr_L2sq"], snap_py["Db_tr_L2sq"]),
        "T1_snap_E_mag": rel_err(snap_cpp["E_mag"], snap_py["E_mag"]),
        "T1_snap_na_00": rel_err(snap_cpp["na_00"], snap_py["na_00"]),
        "T1_snap_nb_00": abs_or_rel_err(snap_cpp["nb_00"], snap_py["nb_00"], 1.0),
        "T1_snap_na_35": rel_err(snap_cpp["na_35"], snap_py["na_35"]),
        "T1_snap_nb_35": rel_err(snap_cpp["nb_35"], snap_py["nb_35"]),
        "T2_vortex_ring_Hm_over_E0": rel_err(cpp["axisym_vortex_ring_Hm_over_E0"], float(t2["vortex_ring_check"]["H_m_over_E_0_arb"])),
        "T4_beltrami_t5": rel_err(cpp["beltrami_exact_t5"], float(t4["beltrami_abc"]["helicity_bound_table"][-1]["beltrami_exact_and_poincare_bound"])),
        "T4_rk4_imag_limit": rel_err(cpp["rk4_imag_stability_limit"], float(t4["whistler_dispersion"]["rk4_imag_stability_limit_arb"])),
        "T4_whistler_vg_err": cpp["whistler_vg_err"],
    }

    tols = {
        "T1_elementary_threshold": 1e-14,
        "T1_bmo_log_mean_osc": 1e-14,
        "T1_riesz_gap_max_lap": 1e-10,
        "T1_weinstein_Q2": 1e-4,
        "T1_weinstein_threshold": 1e-4,
        "T1_snap_I_neg2QLa": 1e-12,
        "T1_snap_La_L2sq": 1e-12,
        "T1_snap_Lb_L2sq": 1e-12,
        "T1_snap_Da_tr_L2sq": 1e-12,
        "T1_snap_Db_tr_L2sq": 1e-12,
        "T1_snap_E_mag": 1e-12,
        "T1_snap_na_00": 1e-12,
        "T1_snap_nb_00": 1e-12,
        "T1_snap_na_35": 1e-12,
        "T1_snap_nb_35": 1e-12,
        "T2_vortex_ring_Hm_over_E0": 1e-10,
        "T4_beltrami_t5": 1e-14,
        "T4_rk4_imag_limit": 1e-14,
        "T4_whistler_vg_err": 1e-14,
    }
    for k, v in errs.items():
        assert v <= tols[k], f"C++ cross-check FAILED for {k}: err={v:.3e} > tol={tols[k]:.3e}"

    summary = {
        "max_machine_prec_err": max(
            errs[k] for k in errs if k not in ("T1_riesz_gap_max_lap", "T1_weinstein_Q2", "T1_weinstein_threshold", "T2_vortex_ring_Hm_over_E0")
        ),
        "all_rel_errs": errs,
        "tolerances": tols,
        "all_passed": True,
    }
    (data / "cpp_compare.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print("CPP COMPARE PASS:", json.dumps({
        "max_mach_err": f"{summary['max_machine_prec_err']:.2e}",
        "snap_I_neg2QLa": f"{errs['T1_snap_I_neg2QLa']:.2e}",
        "T2_vr": f"{errs['T2_vortex_ring_Hm_over_E0']:.2e}",
        "T1_wein_Q2": f"{errs['T1_weinstein_Q2']:.2e}",
    }))


if __name__ == "__main__":
    main()
