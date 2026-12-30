#!/usr/bin/env bash
set -euo pipefail

# Refuse optimized Python execution with literal exit 2
if [[ "${PYTHONOPTIMIZE:-}" != "" && "${PYTHONOPTIMIZE:-}" != "0" ]]; then
  echo "ERROR: PYTHONOPTIMIZE=${PYTHONOPTIMIZE} refused" >&2
  exit 2
fi
for arg in "$@"; do
  if [[ "$arg" == "-O" || "$arg" == "-OO" ]]; then
    echo "ERROR: optimized flag $arg refused" >&2
    exit 2
  fi
done

export PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export BLIS_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export FLINT_NUM_THREADS=1

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"

PYTHON="${PYTHON:-python3}"
CXX="${CXX:-g++}"

echo "[1/9] Guard check (-O and PYTHONOPTIMIZE=1 must exit 2)"
set +e
"$PYTHON" -B -O scripts/_guard.py >/dev/null 2>&1
rc_o=$?
PYTHONOPTIMIZE=1 "$PYTHON" -B scripts/_guard.py >/dev/null 2>&1
rc_env=$?
set -e
if [[ $rc_o -ne 2 || $rc_env -ne 2 ]]; then
  echo "ERROR: guard failed (rc_o=$rc_o, rc_env=$rc_env)" >&2
  exit 1
fi

echo "[2/9] Theorem 1 (SymPy + 80-dps Arb + Weinstein shooting + Riesz/BMO gaps)"
"$PYTHON" -B scripts/prove_theorem_1.py

echo "[3/9] Theorem 2 (3D axisymmetric reduction + helicity factor-2 + H^2xH^1 commutator)"
"$PYTHON" -B scripts/prove_theorem_2.py

echo "[4/9] Theorem 3 (Critical scaling atlas + blow-up rates + moving-radius sufficiency)"
"$PYTHON" -B scripts/prove_theorem_3.py

echo "[5/9] Theorem 4 (Helicity-energy bound + whistler dispersion + 2.5D shear spectrum)"
"$PYTHON" -B scripts/prove_theorem_4.py

echo "[6/9] Pseudospectral ETDRK4 2.5D E-MHD PDE simulation"
"$PYTHON" -B scripts/emhd_25d_sim.py

echo "[7/9] Zero-warning ISO C++17 independent cross-check"
"$CXX" -std=c++17 -O2 -Wall -Wextra -Werror scripts/emhd_cpp_crosscheck.cpp -o scripts/emhd_cpp_crosscheck
./scripts/emhd_cpp_crosscheck data/cpp_crosscheck.json
rm -f scripts/emhd_cpp_crosscheck
"$PYTHON" -B scripts/compare_cpp_crosscheck.py

echo "[8/9] Dynamic primary-source literature audit"
"$PYTHON" -B scripts/audit_literature.py

echo "[9/9] Manifest check, 37-test tamper suite, and hygiene gate"
if [[ "${BUILD_MANIFEST:-0}" == "1" ]]; then
  "$PYTHON" -B scripts/check_hygiene.py --build-manifest
fi
"$PYTHON" -B scripts/tamper_tests.py
"$PYTHON" -B scripts/check_hygiene.py

echo "ALL PC-845 VERIFICATION GATES PASSED."
