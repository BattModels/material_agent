"""EL9 dry run: exercise every load path invoke.py uses, READ-ONLY.

Run with cwd = project root:
    cd .../material_agent
    ./venv_el9/bin/python3 /path/to/el9_dryrun.py

Mutates nothing: pickles are opened for reading, both SQLite databases are
opened through mode=ro URIs, and no init/reconcile function is called.

Two fidelity details, both learned the hard way:
  * sys.path[0] is the SCRIPT's directory, not the cwd, so the project root is
    inserted explicitly or `import src.*` fails.
  * the checkpoint serde must match invoke.py:769-780 exactly -- the rows are
    pickle-typed, so a default JsonPlusSerializer raises
    NotImplementedError("Unknown serialization type: pickle").
"""
import os
import pickle
import sqlite3
import sys
import time
import traceback

# invoke.py runs with the project root as cwd and imports `src.*` from there.
sys.path.insert(0, os.getcwd())

RUN = "production_run_27-05-2026_fork_28_09_2026"
EXPLOG_PKL = os.path.join(RUN, "vasp_calcs", "explog.pkl")
CANVAS_PKL = os.path.join(RUN, "canvas.pickle")
CKPT_DB = os.path.join(RUN, "checkpoints.sqlite")
ART_DB = os.path.join(RUN, "artifacts.sqlite")

results = []


def step(name):
    def deco(fn):
        print(f"\n--- {name} ---", flush=True)
        t = time.time()
        try:
            msg = fn()
            print(f"  PASS  ({time.time()-t:.1f}s)  {msg}", flush=True)
            results.append((name, True, msg))
        except Exception as e:
            print(f"  FAIL  ({time.time()-t:.1f}s)  {type(e).__name__}: {e}",
                  flush=True)
            traceback.print_exc()
            results.append((name, False, f"{type(e).__name__}: {e}"))
        return fn
    return deco


def build_serde():
    """Exactly invoke.py:769-780."""
    from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
    try:
        return JsonPlusSerializer(
            pickle_fallback=True,
            allowed_msgpack_modules=[
                ("src.myCANVAS",),
                ("src.planNexe2",),
                ("src.tools",),
            ],
        )
    except TypeError:
        return JsonPlusSerializer(pickle_fallback=True)


print("python  :", sys.version.replace("\n", " "))
print("cwd     :", os.getcwd())
print("path[0] :", sys.path[0])


@step("1. interpreter + core libs")
def _():
    import numpy, pandas, h5py, yaml
    return (f"numpy {numpy.__version__}, pandas {pandas.__version__}, "
            f"h5py {h5py.__version__}, pyyaml {yaml.__version__}")


@step("2. invoke.py's own import chain (src.* + domain pkg)")
def _():
    from src.planNexe2 import create_planning_graph                   # noqa
    from src.utils import load_config, initialize_database            # noqa
    from src.myCANVAS import CANVAS                                   # noqa
    from src.history_log import write_history                         # noqa
    from src.explog_mode_guard import check_or_record_explog_mode     # noqa
    from src.explog_restore import restore_explog                     # noqa
    from src import var                                               # noqa
    from src.disposition_reconcile import reconcile_dispositions      # noqa
    from src.aq_gnome_candidate_sync import sync_reduced_formula      # noqa
    from gnome_dreams_oer_screening.explog.explog import EXPLOG       # noqa
    from langgraph.checkpoint.sqlite import SqliteSaver               # noqa
    return "all module-level imports of invoke.py resolved"


@step("3. config load")
def _():
    # invoke.py:518 -- load_config(path) takes an explicit path
    from src.utils import load_config
    from src import var
    load_config(os.path.join("./config", "default.yaml"))
    wd = var.OTHER_GLOBAL_VARIABLES.get("WORKING_DIR")
    n = len(var.OTHER_GLOBAL_VARIABLES)
    return f"config loaded, {n} globals set, WORKING_DIR={wd}"


@step("4. unpickle explog.pkl")
def _():
    with open(EXPLOG_PKL, "rb") as fh:
        obj = pickle.load(fh)
    extra = ""
    if isinstance(obj, dict):
        extra = f", top-level keys={len(obj)}: {sorted(map(str, obj))[:6]}"
    return f"type={type(obj).__name__}{extra}"


@step("5. unpickle canvas.pickle")
def _():
    with open(CANVAS_PKL, "rb") as fh:
        obj = pickle.load(fh)
    return (f"type={type(obj).__name__}, "
            f"keys={len(obj) if hasattr(obj,'__len__') else '?'}")


@step("6. artifacts.sqlite read (mode=ro)")
def _():
    con = sqlite3.connect(f"file:{ART_DB}?mode=ro", uri=True)
    try:
        tabs = [r[0] for r in con.execute(
            "SELECT name FROM sqlite_master WHERE type='table'")]
        c = con.execute(f'SELECT COUNT(*) FROM "{tabs[0]}"').fetchone()[0]
        return f"tables={len(tabs)}, {tabs[0]}={c} rows"
    finally:
        con.close()


@step("7. LangGraph checkpoint deserialize, invoke.py's serde (mode=ro)")
def _():
    from langgraph.checkpoint.sqlite import SqliteSaver
    serde = build_serde()
    con = sqlite3.connect(f"file:{CKPT_DB}?mode=ro", uri=True,
                          check_same_thread=False)
    try:
        saver = SqliteSaver(con, serde=serde)
        n = con.execute("SELECT COUNT(*) FROM checkpoints").fetchone()[0]
        thread_id = con.execute(
            "SELECT thread_id FROM checkpoints ORDER BY rowid DESC LIMIT 1"
        ).fetchone()[0]
        tup = saver.get_tuple(
            {"configurable": {"thread_id": thread_id, "checkpoint_ns": ""}})
        if tup is None:
            return (f"{n} rows; serde built and loaded, but no head for "
                    f"ns='' on thread {thread_id!r}")
        ch = tup.checkpoint
        keys = sorted(ch.get("channel_values", {}).keys())
        step_no = tup.metadata.get("step") if tup.metadata else None
        nxt = getattr(tup, "pending_writes", None)
        return (f"{n} rows; HEAD DESERIALIZED ok, step={step_no}, "
                f"{len(keys)} channels {keys[:6]}, "
                f"pending_writes={0 if not nxt else len(nxt)}")
    finally:
        con.close()


print("\n" + "=" * 62)
ok = sum(1 for _, p, _ in results if p)
for name, passed, _ in results:
    print(f"  {'PASS' if passed else 'FAIL'}  {name}")
print(f"\n{ok}/{len(results)} passed")
print("VERDICT:", "SAFE to start on venv_el9" if ok == len(results)
      else "DO NOT START -- see failures above")
sys.exit(0 if ok == len(results) else 1)
