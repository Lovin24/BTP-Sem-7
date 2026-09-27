"""Helpers to create results/<YYYY-MM-DD>_<name>/ run folders with config + raw outputs."""
import datetime
import json
import platform
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def git_hash():
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT,
                                       stderr=subprocess.DEVNULL, text=True).strip()
    except Exception:
        return "no-commit"


def new_run(name, config):
    d = ROOT / "results" / f"{datetime.date.today().isoformat()}_{name}"
    d.mkdir(parents=True, exist_ok=True)
    cfg = dict(config, run_name=name, git_commit_at_start=git_hash(),
               python=sys.version.split()[0], platform=platform.platform(),
               started=datetime.datetime.now().isoformat(timespec="seconds"))
    save_json(d / "config.json", cfg)
    return d


def save_json(path, obj):
    with open(path, "w", encoding="utf8") as f:
        json.dump(obj, f, indent=2, default=float)
