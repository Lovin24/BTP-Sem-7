# download_data.py
# Downloads the published results that we use, into ../data/raw/ . Nothing is computed here.
# Only the Python standard library is needed.
#
#   python download_data.py            (downloads everything that is still missing)
#   python download_data.py openml     (only one source: cada, mot, cdnet or openml)
#
# It can be stopped and started again, files that are already there are skipped.

import csv
import gzip
import html
import json
import os
import re
import sys
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor

RAW = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", "raw")

# OpenML tasks (all are binary classification, 10-fold cross-validation on a fixed split)
OPENML_TASKS = [7592, 3904, 9977, 14965, 3954, 219]
# adult, jm1, nomao, bank-marketing, MagicTelescope, electricity

MOT_BENCHMARKS = ["MOT15", "MOT16", "MOT17", "MOT20"]


def get(url, tries=6):
    # returns (status, bytes). waits and tries again when the server is busy
    for k in range(tries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (student research project)"})
            with urllib.request.urlopen(req, timeout=180) as f:
                return 200, f.read()
        except urllib.error.HTTPError as e:
            if e.code in (404, 412):
                return e.code, e.read()
            print("   HTTP", e.code, "retrying", url)
        except Exception as e:
            print("   ", type(e).__name__, "retrying", url)
        time.sleep(5 * (k + 1))
    return 0, b""


def save(path, data):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path + ".tmp", "wb") as f:
        f.write(data)
    os.replace(path + ".tmp", path)


# ------------------------------------------------------------------ CADA-RRE (base paper's repository)

def download_cada():
    path = os.path.join(RAW, "cada", "CADA-RRE.json")
    if os.path.exists(path):
        return
    url = "https://raw.githubusercontent.com/pierard/cvpr-2026-optimal-tradeoff-precision-recall/main/data/CADA-RRE.json"
    status, data = get(url)
    if status == 200:
        save(path, data)
        print("CADA-RRE saved")
    else:
        print("CADA-RRE: download FAILED")


# ------------------------------------------------------------------ MOTChallenge archive

def download_mot():
    for name in MOT_BENCHMARKS:
        path = os.path.join(RAW, "motchallenge", name + "_results.csv")
        if os.path.exists(path):
            continue
        status, data = get("https://motchallenge.net/results/%s/%s_results.csv" % (name, name))
        if status == 200:
            save(path, data)
            print(name, "saved,", len(data), "bytes")
        else:
            print(name, ": download FAILED")


# ------------------------------------------------------------------ CDnet 2014 (changedetection.net)

def text_of(cell):
    return html.unescape(re.sub(r"<[^>]+>", "", cell)).strip()


def download_cdnet():
    folder = os.path.join(RAW, "cdnet2014")
    page = os.path.join(folder, "results2014.html")
    if not os.path.exists(page):
        status, data = get("https://changedetection.net/results2014")
        if status != 200:
            status, data = get("http://changedetection.net/results2014")
        if status != 200:
            print("CDnet 2014: the results page could not be downloaded")
            return
        save(page, data)
    text = open(page, encoding="utf-8", errors="replace").read()
    methods = {}
    for mid, name in re.findall(r'href="[^"]*/method/(\d+)/?"[^>]*>(.*?)</a>', text, flags=re.S):
        methods.setdefault(mid, text_of(name))
    print("CDnet 2014:", len(methods), "methods listed")
    with open(os.path.join(folder, "methods.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["id", "name"])
        for mid in methods:
            w.writerow([mid, methods[mid]])
    for mid in methods:
        out = os.path.join(folder, "methods", mid + ".csv")
        if os.path.exists(out):
            continue
        status, data = get("https://changedetection.net/method/%s/" % mid)
        if status != 200:
            print("   method", mid, "FAILED")
            continue
        save(os.path.join(folder, "html", mid + ".html"), data)
        page_text = data.decode("utf-8", errors="replace")
        rows = []
        for tr in re.findall(r"<tr[^>]*>(.*?)</tr>", page_text, flags=re.S):
            cells = [text_of(c) for c in re.findall(r"<t[dh][^>]*>(.*?)</t[dh]>", tr, flags=re.S)]
            if len(cells) >= 5 and all(re.fullmatch(r"\d+", c.replace(",", "")) for c in cells[1:5]):
                rows.append([cells[0]] + [c.replace(",", "") for c in cells[1:5]])
        os.makedirs(os.path.dirname(out), exist_ok=True)
        with open(out, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["video", "TP", "FP", "FN", "TN"])
            w.writerows(rows)
        print("   method", mid, ":", len(rows), "videos")
        time.sleep(1)


# ------------------------------------------------------------------ OpenML

API = "https://www.openml.org/api/v1/json/"


def openml_page(task, function, offset):
    # one page of 1000 stored evaluations. returns the number of evaluations in the page
    path = os.path.join(RAW, "openml", "task_%d" % task, "%s_%07d.json.gz" % (function, offset))
    if os.path.exists(path):
        with gzip.open(path, "rt", encoding="utf-8") as f:
            return len(json.load(f)["evaluations"]["evaluation"])
    url = API + "evaluation/list/function/%s/task/%d/limit/1000/offset/%d" % (function, task, offset)
    status, data = get(url)
    if status == 412 and b"No results" in data:
        return 0                                  # we are past the last run
    if status != 200:
        return -1
    n = len(json.loads(data)["evaluations"]["evaluation"])
    save(path, gzip.compress(data))
    return n


def download_openml():
    for task in OPENML_TASKS:
        folder = os.path.join(RAW, "openml", "task_%d" % task)
        if os.path.exists(os.path.join(folder, "done.txt")):
            continue
        status, data = get(API + "task/%d" % task)
        if status != 200:
            print("OpenML task", task, "FAILED")
            continue
        save(os.path.join(folder, "task.json"), data)
        info = json.loads(data)["task"]
        did = [x for x in info["input"] if x["name"] == "source_data"][0]["data_set"]["data_set_id"]
        for what in ["qualities", "features"]:
            status, data = get(API + "data/%s/%s" % (what, did))
            if status == 200:
                save(os.path.join(folder, "data_%s.json" % what), data)
        print("OpenML task", task, info["task_name"])
        ok = True
        for function in ["recall", "precision"]:
            offset = 0
            total = 0
            while True:
                offsets = [offset + 1000 * k for k in range(4)]      # 4 pages at a time
                with ThreadPoolExecutor(4) as pool:
                    counts = list(pool.map(lambda o: openml_page(task, function, o), offsets))
                if -1 in counts:
                    ok = False
                    print("   some pages FAILED, run the script again later to get them")
                    break
                total += sum(counts)
                print("   %s: %d evaluations" % (function, total), flush=True)
                if min(counts) < 1000:
                    break
                offset += 4000
            if not ok:
                break
        if ok:
            save(os.path.join(folder, "done.txt"), time.strftime("%Y-%m-%d %H:%M:%S").encode())


if __name__ == "__main__":
    what = sys.argv[1:] or ["cada", "mot", "openml"]      # cdnet is skipped (changedetection.net is not reachable)
    if "cada" in what:
        download_cada()
    if "mot" in what:
        download_mot()
    if "cdnet" in what:
        download_cdnet()
    if "openml" in what:
        download_openml()
    print("finished. accessed on", time.strftime("%Y-%m-%d"))
