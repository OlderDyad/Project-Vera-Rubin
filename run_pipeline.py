"""
run_pipeline.py
================
Master run script for Project Vera Rubin — Gravitational Lens Discovery Pipeline.
Runs all four analysis modules in sequence and prints a consolidated summary.

Usage:
    python run_pipeline.py                    # full pipeline run
    python run_pipeline.py --survey-only      # discovery only, skip analysis
    python run_pipeline.py --analysis-only    # analysis only, skip discovery
    python run_pipeline.py --seeds seeds/castles_wide_seeds.csv

Modules executed in order:
    1. rubin_survey_v3.py   — ZDCF gravitational lens discovery
    2. h0_pipeline.py       — H0 cosmography (5 modules)
    3. anisotropy_monitor.py — Cosmological tensions (3 modules)
    4. mstep_comparison.py  — Bansal & Huterer 2025 scenario comparison
"""

import argparse
import sqlite3
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

# ── Configuration ─────────────────────────────────────────────────────────────

DB_PATH      = Path("outputs/survey_v3/survey_results.db")
SURVEY_WORKERS = 4

# ── Run modes ─────────────────────────────────────────────────────────────────
# Each mode sets seeds, survey settings, and resume behavior automatically.
# Override with --seeds, --workers, --resume if needed.

RUN_MODES = {
    "ztf": {
        "label":   "ZTF Maintenance — wide-separation CASTLES targets",
        "seeds":   "seeds/castles_wide_seeds.csv",
        "resume":  True,    # skip already-processed seeds
        "note":    "Weekly run. ZTF settings. Known-lens validation.",
    },
    "rubin": {
        "label":   "Rubin Compact — sub-arcsecond galaxy lenses",
        "seeds":   "seeds/compact_lenses.csv",
        "resume":  False,   # always re-query Rubin TAP for fresh photometry
        "settings": "rubin",
        "note":    "Run when RSP alerts resume. Rubin settings.",
    },
    "full": {
        "label":   "Full Survey — all known lenses under Rubin settings",
        "seeds":   "seeds/all_lenses.csv",
        "resume":  False,
        "note":    "Comprehensive run. Requires Rubin settings active.",
    },
}

DEFAULT_MODE = "ztf"
SURVEY_SEEDS = RUN_MODES[DEFAULT_MODE]["seeds"]

MODULES = {
    "survey":     "rubin_survey_v3.py",
    "h0":         "h0_pipeline.py",
    "anisotropy": "anisotropy_monitor.py",
    "mstep":      "mstep_comparison.py",
    "candidates": "candidate_manager.py",
    "rung7":      "rung7_crossmatch.py",
}

# ── Utilities ──────────────────────────────────────────────────────────────────

try:
    from science_gate import bench_line
except Exception:
    def bench_line():
        return "Validation bench: status unavailable"


def header(title):
    width = 62
    print()
    print("╔" + "═"*width + "╗")
    print(f"║  {title:<{width-2}}║")
    print("╚" + "═"*width + "╝")

def section(title):
    print()
    print(f"  ┌─ {title} {'─'*(55-len(title))}┐")

def ok(msg):   print(f"  ✓ {msg}")
def warn(msg): print(f"  ⚠ {msg}")
def fail(msg): print(f"  ✗ {msg}")

def check_prerequisites():
    """Verify all required files exist before running."""
    section("PREREQUISITE CHECK")
    all_ok = True
    checks = [
        (MODULES["survey"],     "Survey engine"),
        (MODULES["h0"],         "H0 pipeline"),
        (MODULES["anisotropy"], "Anisotropy monitor"),
        (MODULES["mstep"],      "Mstep comparison"),
        ("lc_utils.py",         "ZDCF utilities"),
        (SURVEY_SEEDS,          "CASTLES seed catalog"),
    ]
    for path, label in checks:
        if Path(path).exists():
            ok(f"{label} ({path})")
        else:
            warn(f"{label} not found: {path}")
            if path in MODULES.values():
                all_ok = False
    print()
    return all_ok

def db_snapshot():
    """Read current database state."""
    if not DB_PATH.exists():
        return {"candidates": 0, "h0_estimates": 0,
                "anisotropy": 0, "mstep": 0}
    conn = sqlite3.connect(DB_PATH)
    def count(table):
        try:
            return conn.execute(
                f"SELECT COUNT(*) FROM {table}").fetchone()[0]
        except Exception:
            return 0
    snap = {
        "candidates":  count("candidates"),
        "h0_estimates": count("h0_estimates"),
        "anisotropy":  count("anisotropy_detections"),
        "mstep":       count("mstep_comparison"),
    }
    conn.close()
    return snap

def run_module(script, extra_args=None, label=None):
    """Run a Python module as a subprocess, stream output, return success."""
    label = label or script
    section(f"RUNNING: {label.upper()}")
    cmd = [sys.executable, script] + (extra_args or [])
    print(f"  $ {' '.join(cmd)}")
    print()

    t0 = time.time()
    try:
        result = subprocess.run(
            cmd,
            capture_output=False,   # stream directly to terminal
            text=True,
            timeout=600             # 10 minute timeout per module
        )
        elapsed = time.time() - t0
        if result.returncode == 0:
            ok(f"{label} completed in {elapsed:.1f}s")
            return True
        else:
            fail(f"{label} exited with code {result.returncode}")
            return False
    except subprocess.TimeoutExpired:
        fail(f"{label} timed out after 600s")
        return False
    except FileNotFoundError:
        fail(f"{label} not found — check working directory")
        return False
    except Exception as e:
        fail(f"{label} error: {e}")
        return False

def print_consolidated_summary(before, after, results):
    """Print final summary across all modules."""
    header("CONSOLIDATED PIPELINE SUMMARY")

    # Database delta
    print()
    print("  DATABASE CHANGES THIS RUN:")
    print(f"  {'Table':<25} {'Before':>8} {'After':>8} {'New':>8}")
    print(f"  {'─'*25} {'─'*8} {'─'*8} {'─'*8}")
    tables = [
        ("candidates",        "Lens candidates"),
        ("h0_estimates",      "H0 estimates"),
        ("anisotropy_detections", "Anisotropy tags"),
        ("mstep_comparison",  "Mstep comparisons"),
    ]
    for key, label in tables:
        b = before.get(key, 0)
        a = after.get(key, 0)
        new = a - b
        marker = " ◄ NEW" if new > 0 else ""
        print(f"  {label:<25} {b:>8} {a:>8} {new:>8}{marker}")

    # Module results
    print()
    print("  MODULE STATUS:")
    icons = {True: "✓", False: "✗"}
    for module, success in results.items():
        status = "OK" if success else "FAILED"
        print(f"    {icons[success]} {module:<20} {status}")

    # Current science state
    conn = None
    if DB_PATH.exists():
        conn = sqlite3.connect(DB_PATH)

    print()
    print("  CURRENT SCIENCE STATE:")
    print(f"  {bench_line()}")
    if conn:
        try:
            rows = conn.execute("""
                SELECT anchor, lag_days, score, rungs
                FROM candidates ORDER BY score DESC LIMIT 5
            """).fetchall()
            if rows:
                print(f"  Top candidates (by score):")
                print(f"  {'Anchor':<20} {'Lag(d)':>8} {'Score':>7} {'Rungs':>6}")
                print(f"  {'─'*20} {'─'*8} {'─'*7} {'─'*6}")
                for anchor, lag, score, rungs in rows:
                    print(f"  {anchor:<20} {abs(lag or 0):>8.1f} "
                          f"{score:>7.3f} {rungs:>6}")
        except Exception:
            pass

        try:
            try:
                h0_rows = conn.execute("""
                    SELECT lens, H0_estimate, H0_uncertainty, z_lens,
                           COALESCE(delay_uncertain, 0)
                    FROM h0_estimates ORDER BY z_lens
                """).fetchall()
            except Exception:   # older table without delay_uncertain
                h0_rows = [r + (0,) for r in conn.execute("""
                    SELECT lens, H0_estimate, H0_uncertainty, z_lens
                    FROM h0_estimates ORDER BY z_lens
                """).fetchall()]
            if h0_rows:
                print()
                print(f"  H0-equivalents (delay-recovery test — not independent H0):")
                print(f"  {'Lens':<20} {'z_L':>6} {'H0':>8} {'±':>6}")
                print(f"  {'─'*20} {'─'*6} {'─'*8} {'─'*6}")
                for lens, h0, err, zl, unc in h0_rows:
                    flag = "  (delay unconstrained — excluded)" if unc else ""
                    print(f"  {lens:<20} {zl:>6.3f} {h0:>8.1f} {err:>6.1f}{flag}")

                # Combined — only lenses whose delay passes the precision cut
                import numpy as np
                used = [r for r in h0_rows if not r[4]] or h0_rows
                weights = [1/r[2]**2 for r in used]
                W = sum(weights)
                H0c = sum(w*r[1] for w, r in zip(weights, used)) / W
                sc  = 1.0 / np.sqrt(W)
                print(f"  {'COMBINED':<20} {'—':>6} {H0c:>8.1f} {sc:>6.1f}"
                      f"  ({len(used)} lens{'es' if len(used) != 1 else ''})")
        except Exception:
            pass

        try:
            mstep = conn.execute("""
                SELECT best_scenario FROM mstep_comparison
                ORDER BY id DESC LIMIT 1
            """).fetchone()
            if mstep:
                print()
                print(f"  Lowest-χ² scenario: {mstep[0]}  "
                      f"(bookkeeping only — not a result)")
        except Exception:
            pass

        # Discovery candidates from Rung 7
        try:
            cat = sqlite3.connect("outputs/candidate_catalog.db")
            disc = cat.execute(
                "SELECT pair_id, anchor, score FROM candidate_catalog "
                "WHERE is_new_system=1 ORDER BY score DESC"
            ).fetchall()
            cat.close()
            print()
            if disc:
                print("  ★★★ DISCOVERY CANDIDATES ★★★")
                for pid, anchor, score in disc:
                    print(f"    ★ {anchor:<20} score={score:.3f}  {pid[:35]}")
            else:
                print("  Discovery candidates: 0 (awaiting Rubin alerts)")
        except Exception:
            pass

        conn.close()

    # Pending
    print()
    print("  PENDING EXTERNAL ITEMS:")
    pending = [
        ("ANTARES MR !1",  "Broker filter — awaiting team review"),
        ("Rubin alerts",   "COSMOS DDF generating alerts — more fields coming"),
        ("New discovery",  "First unknown system from pipeline"),
    ]
    for item, note in pending:
        print(f"    ⧖ {item:<18} {note}")

    # Next milestone
    print()
    print("  NEXT SCIENCE MILESTONE:")
    print("    1. Methods: recover published delays with honest errors")
    print("       on dense light curves (python validation_bench.py).")
    print("    2. Discovery: Rubin alert-pair candidates + Gaia/imaging")
    print("       cross-checks, then spectroscopic confirmation.")
    print()
    print(f"  Run completed: "
          f"{datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}")
    print()

# ── Main ───────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Project Vera Rubin — Master Pipeline Runner",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Run modes (--mode):
  ztf    Weekly ZTF maintenance. Wide CASTLES targets. --resume on.
         python run_pipeline.py --mode ztf
  rubin  Rubin compact lenses. Sub-arcsecond galaxy lenses.
         python run_pipeline.py --mode rubin
  full   All known lenses. Requires all_lenses.csv seed file.
         python run_pipeline.py --mode full

Override any mode setting with explicit flags:
  python run_pipeline.py --mode rubin --workers 8
  python run_pipeline.py --mode ztf --seeds seeds/custom.csv
        """)
    parser.add_argument("--mode",          default=DEFAULT_MODE,
                        choices=list(RUN_MODES.keys()),
                        help="Run mode: ztf / rubin / full (default: ztf)")
    parser.add_argument("--seeds",         default=None,
                        help="Override seed file for this mode")
    parser.add_argument("--workers",       type=int, default=SURVEY_WORKERS)
    parser.add_argument("--survey-only",   action="store_true")
    parser.add_argument("--analysis-only", action="store_true")
    parser.add_argument("--resume",        default=None, action="store_true",
                        help="Override resume setting for this mode")
    args = parser.parse_args()

    # Apply mode defaults, then override with explicit flags
    mode = RUN_MODES[args.mode]
    if args.seeds is None:
        args.seeds = mode["seeds"]
    if args.resume is None:
        args.resume = mode["resume"]

    header("PROJECT VERA RUBIN — GRAVITATIONAL LENS DISCOVERY PIPELINE")
    print()
    print("  Published: McKnight 2026, RNAAS AAS75139")
    print("  Repo:      https://github.com/OlderDyad/Project-Vera-Rubin")
    print(f"  Time:      "
          f"{datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}")
    print()
    print(f"  MODE:      {args.mode.upper()} — {mode['label']}")
    print(f"  Seeds:     {args.seeds}")
    print(f"  Resume:    {args.resume}  |  Workers: {args.workers}")
    print(f"  Note:      {mode['note']}")

    # Prerequisites
    if not check_prerequisites():
        fail("Missing required files — aborting.")
        sys.exit(1)

    # DB snapshot before
    before = db_snapshot()

    results = {}
    run_survey   = not args.analysis_only
    run_analysis = not args.survey_only

    # ── Module 1: Discovery Survey ───────────────────────────────────────────
    if run_survey:
        if args.mode == "full":
            # Full mode: two phases with different settings
            # Phase 1: wide-separation lenses with ZTF settings
            section("FULL MODE: PHASE 1 — ZTF WIDE LENSES")
            r1 = run_module(MODULES["survey"],
                ["--seeds",    "seeds/castles_wide_seeds.csv",
                 "--workers",  str(args.workers),
                 "--settings", "ztf",
                 "--resume"],
                label="Survey Phase 1: ZTF wide lenses")

            # Phase 2: compact lenses with Rubin settings
            section("FULL MODE: PHASE 2 — RUBIN COMPACT LENSES")
            r2 = run_module(MODULES["survey"],
                ["--seeds",    "seeds/compact_lenses.csv",
                 "--workers",  str(args.workers),
                 "--settings", "rubin"],
                label="Survey Phase 2: Rubin compact lenses")

            results["Survey (rubin_survey_v3)"] = r1 and r2
        else:
            # Standard single-phase run
            survey_args = [
                "--seeds",    args.seeds,
                "--workers",  str(args.workers),
                "--settings", mode.get("settings", "ztf"),
            ]
            if args.resume:
                survey_args.append("--resume")
            results["Survey (rubin_survey_v3)"] = run_module(
                MODULES["survey"], survey_args, label="ZDCF Discovery Survey")
            
    else:
        ok("Survey skipped (--analysis-only)")

    # ── Module 1b: Validation bench (known delays, ZTF DR light curves) ──
    if run_analysis:
        results["Validation bench"] = run_module(
            "validation_bench.py", label="Validation Bench")

    # ── Module 2: H0 Pipeline ────────────────────────────────────────────────
    if run_analysis:
        results["H0 pipeline"] = run_module(
            MODULES["h0"], label="H0 Cosmography Pipeline")
    else:
        ok("H0 pipeline skipped (--survey-only)")

    # ── Module 3: Anisotropy Monitor ─────────────────────────────────────────
    if run_analysis:
        results["Anisotropy monitor"] = run_module(
            MODULES["anisotropy"], label="Anisotropy Monitor")
    else:
        ok("Anisotropy monitor skipped (--survey-only)")

    # ── Module 4: Mstep Comparison ───────────────────────────────────────────
    if run_analysis:
        results["Mstep comparison"] = run_module(
            MODULES["mstep"], label="Mstep Scenario Comparison")
    else:
        ok("Mstep comparison skipped (--survey-only)")

    # ── Module 5: Candidate Manager ──────────────────────────────────────────
    results["Candidate manager"] = run_module(
        MODULES["candidates"], [], label="Candidate Manager")

    # ── Module 6: Rung 7 Cross-Catalog Verification ───────────────────────────
    if run_survey:
        results["Rung 7 cross-match"] = run_module(
            MODULES["rung7"], label="Rung 7 Cross-Catalog Verification")
    else:
        ok("Rung 7 skipped (--analysis-only)")

    # DB snapshot after
    after = db_snapshot()

    # Consolidated summary
    print_consolidated_summary(before, after, results)

    # Exit code: 0 if all succeeded, 1 if any failed
    if all(results.values()):
        ok("All modules completed successfully.")
        sys.exit(0)
    else:
        failed = [k for k, v in results.items() if not v]
        fail(f"Failed modules: {', '.join(failed)}")
        sys.exit(1)

if __name__ == "__main__":
    main()