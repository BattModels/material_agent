#!/bin/bash
# Rebuild venv_driver -- the venv the DRIVER (invoke.py) runs on, on EL9.
#
#   bash el9_migration/build_venv_driver.sh
#
# WHY A SEPARATE VENV FROM venv_el9
# ---------------------------------
# venv2 died in the EL8 -> EL9 migration (2026-11-27): its interpreter was the
# Python/3.11.3-GCCcore-12.3.0 module, which Rocky 9 does not carry.
#
# venv_el9 is the venv the VASP jobs use on the compute nodes (run_queue.sh
# sources it). It CANNOT run the driver: uv built it with setuptools 84.0.0,
# and setuptools removed pkg_resources in 81, which autocat==2022.8.5 imports
# at module level. So `import src.planNexe2` fails outright:
#
#     ModuleNotFoundError: No module named 'pkg_resources'
#       autocat/data/lattice_parameters/__init__.py:2
#
# Do NOT "fix" that by changing venv_el9 -- jobs in flight depend on it, and a
# job that dies from an environment fault is latched to `failed` permanently.
#
# venv_driver is therefore venv_el9's exact package set with ONE deviation:
# setuptools 65.5.0 instead of 84.0.0. That is the version venv2 actually ran
# (its site-packages still holds setuptools-65.5.0.dist-info) and it satisfies
# the `setuptools<81` constraint already declared in pyproject.toml.
#
# NOTE: repo-root requirements.txt pins setuptools==84.0.0 and will rebuild the
# BROKEN environment. Use venv_driver-requirements.txt, next to this script.
#
# VERIFY AFTERWARDS
# -----------------
#   ./venv_driver/bin/python3 el9_migration/el9_dryrun.py
# checks every load path invoke.py uses -- imports, both pickles, both SQLite
# databases, the LangGraph checkpoint -- read-only. Expect 7/7.
set -euo pipefail
cd "$(dirname "$0")/.."
ROOT=$(pwd)
REQS="$ROOT/el9_migration/venv_driver-requirements.txt"
UV="${UV:-$HOME/.local/bin/uv}"

[ -x "$UV" ]   || { echo "uv not found at $UV (override with UV=...)"; exit 1; }
[ -f "$REQS" ] || { echo "missing $REQS"; exit 1; }
[ -x "$ROOT/venv_el9/bin/python3" ] || {
  echo "venv_el9 missing -- it supplies the base CPython 3.11.13"; exit 1; }

if [ -d "$ROOT/venv_driver" ]; then
  echo "venv_driver already exists. Remove it first if you mean to rebuild:"
  echo "    rm -rf $ROOT/venv_driver"
  exit 1
fi

echo "=== creating venv_driver on venv_el9's CPython ==="
"$UV" venv --python "$ROOT/venv_el9/bin/python3" "$ROOT/venv_driver"

echo "=== installing $(grep -c '==' "$REQS") pins + $(grep -c '^-e ' "$REQS") editables ==="
"$UV" pip install --python "$ROOT/venv_driver/bin/python3" -r "$REQS"

echo
echo "=== verifying the one thing that matters ==="
"$ROOT/venv_driver/bin/python3" - <<'PY'
import importlib.metadata as md, warnings
warnings.filterwarnings("ignore")
print("  setuptools", md.version("setuptools"))
import pkg_resources  # noqa: F401  -- the whole point
print("  pkg_resources imports OK")
import src.planNexe2  # noqa: F401  -- the module that failed on venv_el9
print("  src.planNexe2 imports OK")
PY
echo
echo "Done. Driver command (by path, no module load, no activate):"
echo "    ./venv_driver/bin/python3 invoke.py"
