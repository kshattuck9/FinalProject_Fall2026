
"""Verify comparable serial/parallel results and summarize timings."""
import json
from pathlib import Path
import sys
import numpy as np

files = list(dict.fromkeys(Path(x) for x in sys.argv[1:]))
if not files:
    raise SystemExit("Usage: compare_batches.py results/hpc/*.json")
runs = [json.loads(path.read_text()) for path in files]
serial = [r for r in runs if r["workers"] == 1]
if not serial:
    raise SystemExit("At least one serial (1-worker) run is required.")
baseline = serial[0]
for path, trial in zip(files, runs):
    assert trial["count"] == baseline["count"]
    assert len(trial["results"]) == len(baseline["results"])
    for a, b in zip(baseline["results"], trial["results"]):
        assert (a["T"], a["seed"], a["status"]) == (
            b["T"], b["seed"], b["status"]
        )
        if "q" in a:
            assert np.allclose(
                a["q"], b["q"], rtol=1e-8, atol=1e-10
            )
    print(path, "matched all cases")
times = {}
for trial in runs:
    workers = trial["workers"]
    times.setdefault(workers, []).append(trial["elapsed_seconds"])
medians = {
    workers: float(np.median(values))
    for workers, values in times.items()
}
if 1 not in medians:
    raise SystemExit("Missing serial timing baseline.")
serial_time = medians[1]
print("\nHPC PERFORMANCE SUMMARY")
print("-" * 55)
print(f"{'Workers':>8} {'Median time (s)':>18} "
      f"{'Speedup':>12} {'Efficiency':>12}")
for workers in sorted(medians):
    speedup = serial_time / medians[workers]
    efficiency = speedup / workers
    print(f"{workers:>8} {medians[workers]:>18.3f} "
          f"{speedup:>12.3f} {efficiency:>11.1%}")
print("\nRepetitions per worker configuration:")
for workers in sorted(times):
    print(f"{workers} workers: {len(times[workers])}")
