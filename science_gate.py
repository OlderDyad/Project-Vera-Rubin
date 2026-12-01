"""
science_gate.py
───────────────
Shared honesty gate for interpretive output.

The scaling "H0" (H0_ref × Δt_published / Δt_measured) reuses the published
lens model, so it measures delay recovery, not the Hubble constant. Until
the pipeline produces an independent H0 (its own lens model + validated
delays), interpretive statements — tension with Planck/SH0ES, cosmological
scenario preferences, H0 sky maps — are suppressed by default.

Override (for exploration only):  set VERA_INTERPRET=1
    PowerShell:  $env:VERA_INTERPRET = "1"
"""

import os

BENCH_CSV = os.path.join("outputs", "validation", "validation_bench.csv")

SCALING_NOTE = ("H0-equivalent = H0_ref × Δt_published/Δt_measured reuses the "
                "published lens model: it tests delay recovery, not H0.")


def interpretation_enabled() -> bool:
    return os.environ.get("VERA_INTERPRET", "0") == "1"


def gated_notice(what: str, indent: str = "  ") -> None:
    print(f"{indent}[gated] {what} suppressed — inputs are H0-equivalents from")
    print(f"{indent}        the scaling method, not independent H0 measurements.")
    print(f"{indent}        (set VERA_INTERPRET=1 to show anyway)")


def bench_summary():
    """Latest validation_bench.py result, or None if it hasn't been run."""
    if not os.path.exists(BENCH_CSV):
        return None
    try:
        import pandas as pd
        d = pd.read_csv(BENCH_CSV)
        out = {"run_utc": str(d["run_utc"].iloc[0]) if "run_utc" in d else "?"}
        for mode in ("blind", "windowed"):
            s = d[d["mode"] == mode]
            good = s[s["passed"].astype(bool) & (s["precision"].astype(float) <= 0.10)]
            out[mode] = (int(s["passed"].astype(bool).sum()), len(s), len(good))
        return out
    except Exception:
        return None


def bench_line() -> str:
    b = bench_summary()
    if b is None:
        return "Validation bench: not run yet (python validation_bench.py)"
    bp, bn, bg = b["blind"]
    return (f"Validation bench: {bp}/{bn} known delays recovered blind "
            f"({bg} with σ/Δt ≤ 10%)  [{b['run_utc']}]")
