# time_one.py
# Runs ONE method on ONE leaderboard and prints the time and the extra peak memory as json.
# It is called in a new process for every measurement by run_timings.py.
#
#   python time_one.py <method> real <leaderboard name>
#   python time_one.py <method> <synthetic kind> <n>
# method: closed_python, closed_numpy, ours_python, ours_numpy

import json
import resource
import sys
import time
import numpy as np
import leaderboards
import synthetic
from methods import prepare, closed_form_python, closed_form_numpy, binary_search_python, binary_search_numpy

MEMORY_LIMIT = 3 * 1024 ** 3        # the machine has 3.8 GiB, a run that asks for more than 3 GiB is stopped


def memory_kb(key):
    # VmRSS: memory used now, VmHWM: highest memory used so far (Linux)
    for line in open("/proc/self/status"):
        if line.startswith(key):
            return int(line.split()[1])


method, kind, arg = sys.argv[1], sys.argv[2], sys.argv[3]
if kind == "real":
    p, r = leaderboards.load(arg)
else:
    p, r = synthetic.make(kind, int(arg))
u, v = prepare(p, r)
if method.endswith("python"):
    u, v = u.tolist(), v.tolist()
function = {"closed_python": closed_form_python, "closed_numpy": closed_form_numpy,
            "ours_python": binary_search_python, "ours_numpy": binary_search_numpy}[method]

resource.setrlimit(resource.RLIMIT_AS, (MEMORY_LIMIT, MEMORY_LIMIT))
before = memory_kb("VmRSS")
start = time.perf_counter()
try:
    w = function(u, v)
    status = "ok"
except MemoryError:
    w = None
    status = "out of memory"
seconds = time.perf_counter() - start
peak = memory_kb("VmHWM")
print(json.dumps({"n": len(u), "status": status, "w": w, "seconds": seconds,
                  "extra_peak_mb": max(peak - before, 0) / 1024}))
