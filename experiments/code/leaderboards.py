# leaderboards.py
# Turns the downloaded files (../data/raw) into leaderboards: one csv per leaderboard in
# ../data/leaderboards with the columns id, tp, fp, fn (one row per method).
#
#   python leaderboards.py        builds all the leaderboards that have been downloaded

import csv
import glob
import gzip
import json
import os
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
RAW = os.path.join(HERE, "..", "data", "raw")
OUT = os.path.join(HERE, "..", "data", "leaderboards")
RESULTS = os.path.join(HERE, "..", "results")


def write(name, ids, tp, fp, fn):
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, name + ".csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["id", "tp", "fp", "fn"])
        for row in zip(ids, tp, fp, fn):
            w.writerow(row)


def load(name):
    # precision and recall of every method of a leaderboard
    data = np.genfromtxt(os.path.join(OUT, name + ".csv"), delimiter=",", skip_header=1, usecols=(1, 2, 3))
    data = data.reshape(-1, 3)
    tp, fp, fn = data[:, 0], data[:, 1], data[:, 2]
    with np.errstate(divide="ignore", invalid="ignore"):
        p = np.where(tp > 0, tp / (tp + fp), 0.0)
        r = np.where(tp > 0, tp / (tp + fn), 0.0)
    return p, r


def names():
    with open(os.path.join(RESULTS, "leaderboards.csv"), encoding="utf-8") as f:
        return [row["name"] for row in csv.DictReader(f)]


# ------------------------------------------------------------------ the four sources

def build_cada(info):
    path = os.path.join(RAW, "cada", "CADA-RRE.json")
    if not os.path.exists(path):
        return
    data = json.load(open(path))
    ids = list(data.keys())
    write("CADA-RRE", ids, [data[k]["num_tp"] for k in ids], [data[k]["num_fp"] for k in ids],
          [data[k]["num_fn"] for k in ids])
    info.append(["CADA-RRE", "grand-challenge.org", len(ids)])


def build_mot(info):
    for path in sorted(glob.glob(os.path.join(RAW, "motchallenge", "*_results.csv"))):
        name = os.path.basename(path).replace("_results.csv", "")
        with open(path, encoding="utf-8", newline="") as f:
            rows = [row for row in csv.DictReader(f) if row["sequence"] == "OVERALL"]   # whole test set
        # the TP column is empty (0) for many old entries, and the GT column sometimes holds the number
        # of tracks instead of the number of boxes. so we use TP = (number of ground-truth boxes) - FN,
        # the number of boxes being the largest GT value of the file. this gives back the published
        # recall and precision of every entry (checked below)
        boxes = max(float(row["GT"]) for row in rows)
        ids, tp, fp, fn = [], [], [], []
        for row in rows:
            t = int(boxes - float(row["FN"]))
            assert abs(100 * t / boxes - float(row["Rcll"])) < 0.01
            assert abs(100 * t / (t + float(row["FP"])) - float(row["Prcn"])) < 0.01
            ids.append(row["method_id"] + ":" + row["short_name"] + ":" + row["detector"])
            tp.append(t)
            fp.append(int(float(row["FP"])))
            fn.append(int(float(row["FN"])))
        write(name, ids, tp, fp, fn)
        info.append([name, "motchallenge.net", len(ids)])


def build_cdnet(info):
    folder = os.path.join(RAW, "cdnet2014", "methods")
    videos = {}
    for path in sorted(glob.glob(os.path.join(folder, "*.csv"))):
        mid = os.path.basename(path)[:-4]
        with open(path, encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                videos.setdefault(row["video"], []).append([mid, int(row["TP"]), int(row["FP"]), int(row["FN"])])
    for video in videos:
        rows = videos[video]
        write("CDnet2014-" + video, [x[0] for x in rows], [x[1] for x in rows], [x[2] for x in rows],
              [x[3] for x in rows])
        info.append(["CDnet2014-" + video, "changedetection.net", len(rows)])


def read_openml(folder, function):
    # run id -> the value for each of the two classes, and the value averaged over the classes
    per_class, mean = {}, {}
    for path in sorted(glob.glob(os.path.join(folder, function + "_*.json.gz"))):
        with gzip.open(path, "rt", encoding="utf-8") as f:
            for e in json.load(f)["evaluations"]["evaluation"]:
                a = e.get("array_data")
                if isinstance(a, str):
                    try:
                        a = json.loads(a)
                    except ValueError:
                        a = None
                if not isinstance(a, list) or len(a) != 2:
                    continue
                try:
                    per_class[e["run_id"]] = (float(a[0]), float(a[1]))
                    mean[e["run_id"]] = float(e["value"])
                except (TypeError, ValueError):
                    continue
    return per_class, mean


def build_openml(info):
    for folder in sorted(glob.glob(os.path.join(RAW, "openml", "task_*"))):
        if not os.path.exists(os.path.join(folder, "done.txt")):
            continue
        task = json.load(open(os.path.join(folder, "task.json")))["task"]
        dataset = task["task_name"].split(": ")[1].split(" (")[0]
        q = {x["name"]: x["value"] for x in
             json.load(open(os.path.join(folder, "data_qualities.json")))["data_qualities"]["quality"]}
        n_min = int(float(q["MinorityClassSize"]))
        n_maj = int(float(q["MajorityClassSize"]))
        recall, accuracy = read_openml(folder, "recall")
        precision, _ = read_openml(folder, "precision")
        runs = sorted(set(recall) & set(precision))
        rec = np.array([recall[k] for k in runs])
        pre = np.array([precision[k] for k in runs])
        acc = np.array([accuracy[k] for k in runs])
        # which of the two classes is the minority one? the recall averaged over the classes
        # (weighted by their sizes) must be equal to the stored value
        n = n_min + n_maj
        err0 = np.nanmedian(np.abs((n_min * rec[:, 0] + n_maj * rec[:, 1]) / n - acc))
        err1 = np.nanmedian(np.abs((n_maj * rec[:, 0] + n_min * rec[:, 1]) / n - acc))
        pos = 0 if err0 < err1 else 1                     # the positive class is the minority class
        # the stored values have 6 decimals. we go back to the counts and keep only the runs
        # for which the counts give exactly the stored recall and precision
        tp = np.rint(rec[:, pos] * n_min)
        tn = np.rint(rec[:, 1 - pos] * n_maj)
        fn = n_min - tp
        fp = n_maj - tn
        ok = np.isfinite(tp) & np.isfinite(tn)
        ok &= np.abs(tp / n_min - rec[:, pos]) < 1e-6
        ok &= np.abs(tn / n_maj - rec[:, 1 - pos]) < 1e-6
        with np.errstate(divide="ignore", invalid="ignore"):
            p = np.where(tp + fp > 0, tp / (tp + fp), 0.0)
        ok &= (np.abs(p - pre[:, pos]) < 1e-6) | (tp + fp == 0)
        ok = np.where(np.isnan(ok), False, ok).astype(bool)
        name = "OpenML-" + dataset
        runs = np.array(runs)[ok]
        write(name, runs, tp[ok].astype(int), fp[ok].astype(int), fn[ok].astype(int))
        info.append([name, "openml.org", int(ok.sum())])
        print(name, ": task", task["task_id"], "positives", n_min, "negatives", n_maj, "positive class index", pos,
              "| runs with both scores", len(ok), "| kept", int(ok.sum()), "| dropped", int((~ok).sum()))


if __name__ == "__main__":
    info = []
    build_cada(info)
    build_cdnet(info)
    build_mot(info)
    build_openml(info)
    os.makedirs(RESULTS, exist_ok=True)
    with open(os.path.join(RESULTS, "leaderboards.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["name", "source", "entries"])
        w.writerows(info)
    print(len(info), "leaderboards")
