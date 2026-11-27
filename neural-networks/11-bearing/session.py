import importlib
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import bearing_pipeline as bp

FS = 25600
DATA = Path("data/XJTU-SY_Bearing_Datasets")
OUT = Path("outputs")


def start():
    importlib.reload(bp)
    OUT.mkdir(exist_ok=True)
    inv = bp.list_bearings(DATA)
    inv["split"] = bp.split_bearings(inv)
    audit = bp.load_audit(inv, OUT / "audit.parquet")
    stats = bp.load_stats(inv, OUT / "stats.parquet")
    stats["life"] = stats["file"] / stats.groupby("bearing")["file"].transform("max")
    cv_peers = bp.peer_cv(stats, inv)
    print(f"bearings: {len(inv)}, recordings: {len(stats)}, cv_peers: {cv_peers:.4f}")
    return inv, audit, stats, cv_peers