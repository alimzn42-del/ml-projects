from pathlib import Path

import numpy as np
import pandas as pd


def list_bearings(root):
    rows = []
    for folder in sorted(Path(root).rglob("Bearing*_*")):
        if folder.is_dir():
            nums = sorted(int(f.stem) for f in folder.glob("*.csv"))
            rows.append({"condition": folder.parent.name, "bearing": folder.name,
                         "n_files": len(nums), "first": nums[0], "last": nums[-1],
                         "gaps": nums[-1] - nums[0] + 1 - len(nums), "path": str(folder)})
    return pd.DataFrame(rows)


def longest_run(x):
    change = np.flatnonzero(np.diff(x) != 0)
    edges = np.concatenate(([-1], change, [len(x) - 1]))
    return int(np.diff(edges).max())


def audit_file(path):
    df = pd.read_csv(path)
    row = {"file": int(Path(path).stem), "n_rows": len(df), "columns": "|".join(df.columns)}
    for i, col in enumerate(df.columns):
        x = df[col].to_numpy(dtype=float)
        ok = x[~np.isnan(x)]
        row[f"nan_{i}"] = int(np.isnan(x).sum())
        row[f"run_{i}"] = longest_run(ok)
        row[f"at_max_{i}"] = int((ok == ok.max()).sum())
        row[f"at_min_{i}"] = int((ok == ok.min()).sum())
        row[f"mean_{i}"] = float(ok.mean())
        row[f"std_{i}"] = float(ok.std())
    return row


def audit_bearing(folder):
    files = sorted(Path(folder).glob("*.csv"), key=lambda f: int(f.stem))
    return pd.DataFrame([audit_file(f) for f in files])


def load_audit(inv, cache):
    cache = Path(cache)
    if cache.exists():
        return pd.read_parquet(cache)
    parts = [audit_bearing(p).assign(bearing=b) for b, p in zip(inv["bearing"], inv["path"])]
    audit = pd.concat(parts, ignore_index=True)
    audit.to_parquet(cache, index=False)
    return audit
def band_energy(x, n_bands=50):
    x = x - x.mean()
    power = np.abs(np.fft.rfft(x)) ** 2
    power = power[1:]
    edges = np.linspace(0, len(power), n_bands + 1).astype(int)
    return np.add.reduceat(power, edges[:-1])


def load_bands(folder, cache, n_bands=50):
    cache = Path(cache)
    if cache.exists():
        return np.load(cache)
    files = sorted(Path(folder).glob("*.csv"), key=lambda f: int(f.stem))
    out = np.empty((len(files), 2, n_bands))
    for i, f in enumerate(files):
        df = pd.read_csv(f)
        for c in range(2):
            out[i, c] = band_energy(df.iloc[:, c].to_numpy(dtype=float), n_bands)
    np.save(cache, out)
    return out

def rms(x):
    return float(np.sqrt(np.mean(x ** 2)))


def kurtosis(x):
    z = x - x.mean()
    return float(np.mean(z ** 4) / np.mean(z ** 2) ** 2)

def load_stats(inv, cache):
    cache = Path(cache)
    if cache.exists():
        return pd.read_parquet(cache)
    rows = []
    for b, p in zip(inv["bearing"], inv["path"]):
        files = sorted(Path(p).glob("*.csv"), key=lambda f: int(f.stem))
        for f in files:
            df = pd.read_csv(f)
            h = df.iloc[:, 0].to_numpy(dtype=float)
            v = df.iloc[:, 1].to_numpy(dtype=float)
            rows.append({"bearing": b, "file": int(f.stem),
                         "rms_h": rms(h), "rms_v": rms(v),
                         "kurt_h": kurtosis(h), "kurt_v": kurtosis(v)})
    stats = pd.DataFrame(rows)
    stats.to_parquet(cache, index=False)
    return stats




def split_bearings(inv, seed=42):
    rng = np.random.default_rng(seed)
    split = {}
    for _, g in inv.groupby("condition"):
        names = rng.permutation(g["bearing"].to_numpy())
        split[names[0]] = "test"
        split[names[1]] = "val"
        split.update({b: "train" for b in names[2:]})
    return inv["bearing"].map(split)

def find_onset(x, n_base, k=3.0, win=10, hold=10, cv=None, factor=None):
    s = pd.Series(x).rolling(win, min_periods=1).mean().to_numpy()
    mu = x[:n_base].mean()
    if factor is not None:
        thr = factor * mu
    else:
        sigma = x[:n_base].std() if cv is None else cv * mu
        thr = mu + k * sigma
    above = s > thr
    for t in range(n_base, len(x) - hold + 1):
        if above[t:t + hold].all():
            return t
    return len(x) - 1

def bearing_features(st, bands50, n_base, n_bands=10):
    n = len(st)
    bands = bands50.reshape(n, 2, n_bands, -1).sum(axis=3)
    out = {"bearing": st["bearing"].to_numpy(), "file": st["file"].to_numpy()}
    for c, s in enumerate(["h", "v"]):
        for name in ["rms", "kurt"]:
            x = st[f"{name}_{s}"].to_numpy()
            out[f"{name}_{s}"] = x
            out[f"{name}_{s}_rel"] = x / x[:n_base].mean()
        for k in range(n_bands):
            e = bands[:, c, k]
            out[f"b{k + 1}_{s}"] = 10 * np.log10(e)
            out[f"b{k + 1}_{s}_rel"] = 10 * np.log10(e / e[:n_base].mean())
    return pd.DataFrame(out)


def add_labels(feat, onset_warn, onset_big):
    n = len(feat)
    t = np.arange(1, n + 1)
    feat = feat.copy()
    feat["life"] = t / n
    feat["warn"] = (t >= onset_warn).astype(int)
    span = max(n - onset_big, 1)
    feat["rul"] = np.clip((n - t) / span, 0, 1)
    return feat

def peer_cv(stats, inv):
    cvs = []
    for b in inv.loc[inv["split"] == "train", "bearing"]:
        g = stats[stats["bearing"] == b].sort_values("file")
        n_base = max(5, len(g) // 10)
        for col in ["rms_h", "rms_v"]:
            base = g[col].to_numpy()[:n_base]
            cvs.append(base.std() / base.mean())
    return float(np.mean(cvs))

def feature_columns(df):
    skip = {"bearing", "file", "life", "warn", "rul", "condition", "split"}
    return [c for c in df.columns if c not in skip]


def bearing_weights(bearings):
    counts = bearings.map(bearings.value_counts())
    return (1.0 / counts).to_numpy()


def rul_report(df, pred):
    out = df[["bearing", "rul"]].copy()
    out["err"] = pred - out["rul"].to_numpy()
    rows = []
    for b, g in out.groupby("bearing"):
        rows.append({"bearing": b, "n": len(g),
                     "rmse": float(np.sqrt(np.mean(g["err"] ** 2))),
                     "too_optimistic": float((g["err"] > 0.1).mean())})
    return pd.DataFrame(rows)