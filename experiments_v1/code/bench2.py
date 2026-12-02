# Benchmark run on the authors' hardware-independent code paths, one fresh process per (method, n),
# so that time AND peak memory (resident set size) are measured, not estimated.
#   python bench2.py            -> runs everything, writes ../data/bench_local.json
#   python bench2.py one M n    -> internal: runs method M on n methods, prints one json line
import json, os, resource, subprocess, sys, time, warnings, platform
import numpy as np
warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)


def rss_mib():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0     # Linux: KiB -> MiB


def run_one(method, n):
    import fastopt as fo
    import utils as u
    import authors_impl as au
    rng = np.random.default_rng(1000 + n)               # same leaderboard for every method
    pr, re = fo.random_leaderboard(n, rng)

    def py_counter(s):
        return u.count_inversions(-np.arange(len(s), dtype=float), -s.astype(float))

    def ours_vec():
        p, r, _ = u.clean(pr, re)
        return fo.bisection(p, r)

    def ours_py():
        p, r, _ = u.clean(pr, re)
        return fo.bisection(p, r, counter=py_counter)

    def cf_vec():
        p, r, _ = u.clean(pr, re)
        return fo.closed_form(p, r)

    f = dict(authors=lambda: au.authors_pipeline(pr, re), cf_vec=cf_vec, ours_py=ours_py, ours_vec=ours_vec)[method]
    base = rss_mib()
    runs = 3 if n <= 3000 else 1
    best = np.inf
    for _ in range(runs):
        t = time.perf_counter(); bsq = f(); t = time.perf_counter() - t
        best = min(best, t)
    peak = rss_mib()
    # quality of the returned beta: number of pairs on which F_beta disagrees with Pr, out of m
    p, r, _ = u.clean(pr, re)
    m = fo.inversions(1 / p, 1 / r)
    A = fo.inversions(1 / p, 1 / fo.f_beta_sq(p, r, bsq))
    print(json.dumps(dict(method=method, n=n, time=best, beta_sq=bsq, m=m, A=A,
                          rss_base=base, rss_peak=peak, mem=peak - base)))


def main():
    sizes = [16, 100, 300, 1000, 3000, 10000, 20000, 30000, 100000, 300000, 1000000]
    limits = dict(authors=10000, cf_vec=20000, ours_py=100000, ours_vec=1000000)
    out = os.path.join(HERE, "..", "data", "bench_local.json")
    rows = []
    info = dict(cpu=open("/proc/cpuinfo").read().split("model name")[1].split("\n")[0].strip(": \t"),
                cores=os.cpu_count(), ram_gib=os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 2 ** 30,
                python=platform.python_version(), numpy=np.__version__)
    for n in sizes:
        for method in ["authors", "cf_vec", "ours_py", "ours_vec"]:
            if n > limits[method]:
                continue
            try:
                res = subprocess.run([sys.executable, __file__, "one", method, str(n)], capture_output=True,
                                     text=True, timeout=1800)
                line = [l for l in res.stdout.splitlines() if l.startswith("{")]
                row = json.loads(line[-1]) if line else dict(method=method, n=n, error=res.stderr[-300:])
            except subprocess.TimeoutExpired:
                row = dict(method=method, n=n, error="timeout")
            rows.append(row)
            print(row, flush=True)
            json.dump(dict(info=info, rows=rows), open(out, "w"), indent=1)


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "one":
        run_one(sys.argv[2], int(sys.argv[3]))
    else:
        main()
