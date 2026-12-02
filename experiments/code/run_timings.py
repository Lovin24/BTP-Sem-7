# run_timings.py
# Time and peak memory of the four programs. Every measurement is done in a new process
# (time_one.py), on one thread. The results are added to ../results/timings.csv, and the
# measurements that are already in this file are skipped, so it can be run in several times.
#
#   python run_timings.py real            the real leaderboards
#   python run_timings.py synthetic       the random leaderboards (scaling study)
#   python run_timings.py real 150        stop after about 150 seconds

import csv
import json
import os
import subprocess
import sys
import time
import leaderboards
import synthetic

HERE = os.path.dirname(os.path.abspath(__file__))
FILE = os.path.join(leaderboards.RESULTS, "timings.csv")
TIME_LIMIT = 120                      # seconds, for one run
METHODS = ["closed_python", "closed_numpy", "ours_python", "ours_numpy"]
# sizes of the random leaderboards: 16, 23, 32, 45, 64, ... (a factor sqrt(2) between two sizes)
SIZES = [round(2 ** (k / 2)) for k in range(8, 45)]

ENV = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")


def one_run(method, kind, arg):
    try:
        out = subprocess.run([sys.executable, os.path.join(HERE, "time_one.py"), method, kind, str(arg)],
                             capture_output=True, text=True, timeout=TIME_LIMIT, env=ENV, cwd=HERE)
    except subprocess.TimeoutExpired:
        return {"status": "time limit"}
    if out.returncode != 0:
        return {"status": "out of memory" if "MemoryError" in out.stderr else "error"}
    return json.loads(out.stdout.strip().splitlines()[-1])


def measure(method, kind, arg):
    # best of 5 runs when a run is short, of 3 when it takes a few seconds, 1 run when it is long
    res = one_run(method, kind, arg)
    runs = 1
    if res["status"] == "ok":
        wanted = 5 if res["seconds"] < 2 else 3 if res["seconds"] < 20 else 1
        while runs < wanted:
            other = one_run(method, kind, arg)
            runs += 1
            if other["status"] == "ok":
                res["seconds"] = min(res["seconds"], other["seconds"])
                res["extra_peak_mb"] = max(res["extra_peak_mb"], other["extra_peak_mb"])
    return [kind, arg, res.get("n", ""), method, res["status"], res.get("seconds", ""),
            res.get("extra_peak_mb", ""), runs, res.get("w", "")]


if __name__ == "__main__":
    what = sys.argv[1]
    budget = float(sys.argv[2]) if len(sys.argv) > 2 else 1e9
    begin = time.time()
    done = set()
    failed = set()                      # (kind, method) that already hit the time or memory limit
    if os.path.exists(FILE):
        for row in csv.DictReader(open(FILE)):
            done.add((row["kind"], row["leaderboard"], row["method"]))
            if row["status"] != "ok" and row["kind"] != "real":
                failed.add((row["kind"], row["method"]))
    else:
        with open(FILE, "w", newline="") as f:
            csv.writer(f).writerow(["kind", "leaderboard", "n", "method", "status", "seconds",
                                    "extra_peak_mb", "runs", "w"])
    if what == "real":
        jobs = [("real", name, m) for name in leaderboards.names() for m in METHODS]
    else:
        # uniform leaderboards: all the sizes and the four programs
        # other kinds: one size out of four (16, 64, 256, ... up to about a million), NumPy programs only
        jobs = [(kind, n, m) for k, n in zip(range(8, 45), SIZES) for kind in synthetic.KINDS for m in METHODS
                if kind == "uniform" or (m.endswith("numpy") and k % 4 == 0 and k <= 40)]
    for kind, arg, method in jobs:
        if (kind, str(arg), method) in done:
            continue
        if (kind, method) in failed:
            continue                    # a bigger leaderboard can only be worse
        if time.time() - begin > budget:
            print("stopped, run again to continue")
            break
        row = measure(method, kind, arg)
        with open(FILE, "a", newline="") as f:
            csv.writer(f).writerow(row)
        print(row, flush=True)
        if row[4] != "ok" and kind != "real":
            failed.add((kind, method))
