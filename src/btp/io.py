"""Data loading."""
import json

import numpy as np


def load_leaderboard_json(path):
    """Upstream JSON format {id: {num_tn, num_fp, num_fn, num_tp, url}} -> (ids, tn, fp, fn, tp)."""
    with open(path, encoding="utf8") as f:
        data = json.load(f)
    ids = list(data.keys())

    def get(k):
        return np.asarray([data[i][k] for i in ids], dtype=float)

    return ids, get("num_tn"), get("num_fp"), get("num_fn"), get("num_tp")
