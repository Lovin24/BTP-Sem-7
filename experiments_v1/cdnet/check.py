# consistency check: within each video, TP+FN and TP+FP+FN+TN must be the same for every method
import csv, glob, collections, sys
P = collections.defaultdict(dict); T = collections.defaultdict(dict)
for f in sorted(glob.glob("raw/*.csv")):
    mid = f.split("/")[-1][:-4]
    for r in csv.DictReader(open(f)):
        tp, fp, fn, tn = (int(r[k]) for k in ("TP", "FP", "FN", "TN"))
        P[r["video"]][mid] = tp + fn; T[r["video"]][mid] = tp + fp + fn + tn
bad = 0
for v in P:
    for d, name in [(P[v], "pos"), (T[v], "tot")]:
        vals = collections.Counter(d.values()); ref = vals.most_common(1)[0][0]
        for mid, x in d.items():
            if x != ref:
                bad += 1; print("MISMATCH", v, name, mid, x, ref)
print(len(glob.glob("raw/*.csv")), "methods,", len(P), "videos,", bad, "mismatches")
