#!/usr/bin/env python3
"""
Analyse frozen-backbone CT slice embeddings produced by probe_frozen_prior.py.

Answers "what does a 2D prior already know about CT, with zero CT training?"
via three measurements (Section 5.2):

 (a) Representation geometry / collapse
     - participation ratio of the slice-embedding covariance spectrum
       (= effective number of dimensions actually used), absolute and / D
     - mean cosine between slices of the SAME volume vs DIFFERENT volumes
     A frozen random ViT maps every slice to nearly the same point; if so, the
     attention pooler downstream has nothing to weight, which would explain the
     near-chance floor of the random arm in the data-scaling study.

 (b) Cross-patient anatomical correspondence  (no labels, no training)
     For each query slice, retrieve the nearest slice among slices of OTHER
     patients and measure |z_query - z_match| in normalised craniocaudal
     position. Chance for uniform z is E|U-U'| = 1/3.

 (c) z-position readout: ridge regression from frozen features to normalised z,
     trained and tested on DISJOINT volumes. R^2 / MAE.

Every metric is computed on two readouts (native pooled, mean-patch) and in two
normalisations (raw L2, and mean-centred then L2 — centring removes a trivial
shared offset and is the standard anisotropy control).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


# ---------------------------------------------------------------- utilities
def l2(x: np.ndarray) -> np.ndarray:
    return x / (np.linalg.norm(x, axis=-1, keepdims=True) + 1e-8)


def participation_ratio(x: np.ndarray) -> float:
    """Effective dimensionality: (sum eig)^2 / sum(eig^2) of the covariance."""
    xc = x - x.mean(0, keepdims=True)
    cov = (xc.T @ xc) / max(len(xc) - 1, 1)
    ev = np.linalg.eigvalsh(cov.astype(np.float64))
    ev = np.clip(ev, 0, None)
    if ev.sum() <= 0:
        return 0.0
    return float(ev.sum() ** 2 / (ev ** 2).sum())


def geometry(feat: np.ndarray) -> dict:
    """feat: (V, S, D) already normalised."""
    V, S, D = feat.shape
    flat = feat.reshape(V * S, D)
    pr = participation_ratio(flat)
    # intra-volume: mean cosine between distinct slices of the same volume
    intra = []
    for v in range(V):
        g = feat[v] @ feat[v].T
        intra.append((g.sum() - np.trace(g)) / (S * (S - 1)))
    # inter-volume: mean cosine between slices of different volumes (subsample)
    rng = np.random.default_rng(0)
    ia = rng.integers(0, V, 20000); ib = rng.integers(0, V, 20000)
    sa = rng.integers(0, S, 20000); sb = rng.integers(0, S, 20000)
    keep = ia != ib
    inter = float((feat[ia[keep], sa[keep]] * feat[ib[keep], sb[keep]]).sum(-1).mean())
    return dict(participation_ratio=pr, pr_over_dim=pr / D,
                cos_intra_volume=float(np.mean(intra)), cos_inter_volume=inter)


def z_correspondence(feat: np.ndarray, z: np.ndarray) -> dict:
    """Nearest slice among OTHER volumes; report |dz| (chance = 1/3)."""
    V, S, D = feat.shape
    flat = feat.reshape(V * S, D)
    zf = z.reshape(V * S)
    vol_id = np.repeat(np.arange(V), S)
    sim = flat @ flat.T
    # mask out every slice from the query's own volume
    same = vol_id[:, None] == vol_id[None, :]
    sim[same] = -np.inf
    nn = sim.argmax(1)
    dz = np.abs(zf - zf[nn])
    return dict(mean_abs_dz=float(dz.mean()),
                median_abs_dz=float(np.median(dz)),
                frac_within_0p05=float((dz <= 0.05).mean()),
                frac_within_0p10=float((dz <= 0.10).mean()))


def z_regression(feat: np.ndarray, z: np.ndarray, seed: int = 0) -> dict:
    """Ridge from features to normalised z, train/test split by VOLUME."""
    V, S, D = feat.shape
    rng = np.random.default_rng(seed)
    perm = rng.permutation(V)
    ntr = int(0.7 * V)
    tr, te = perm[:ntr], perm[ntr:]
    Xtr = feat[tr].reshape(-1, D).astype(np.float64)
    Xte = feat[te].reshape(-1, D).astype(np.float64)
    ytr = z[tr].reshape(-1).astype(np.float64)
    yte = z[te].reshape(-1).astype(np.float64)
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
    Xtr = (Xtr - mu) / sd
    Xte = (Xte - mu) / sd
    best = None
    for lam in (1e1, 1e2, 1e3, 1e4, 1e5):
        A = Xtr.T @ Xtr + lam * np.eye(D)
        w = np.linalg.solve(A, Xtr.T @ (ytr - ytr.mean()))
        pred = Xte @ w + ytr.mean()
        ss_res = ((yte - pred) ** 2).sum()
        ss_tot = ((yte - yte.mean()) ** 2).sum()
        r2 = 1 - ss_res / ss_tot
        mae = float(np.abs(yte - pred).mean())
        if best is None or r2 > best["r2"]:
            best = dict(r2=float(r2), mae=mae, lam=lam)
    return best


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--in-dir", default="outputs/frozen_prior_probe")
    ap.add_argument("--out", default="outputs/frozen_prior_probe/results.json")
    args = ap.parse_args()

    in_dir = Path(args.in_dir)
    files = sorted(in_dir.glob("*.npz"))
    results = {}
    for f in files:
        d = np.load(f, allow_pickle=True)
        tag = f.stem
        z = d["z"]
        res = {"backbone": str(d["backbone"]), "random": bool(d["random"]),
               "img_size": int(d["img_size"]),
               "n_volumes": int(z.shape[0]), "n_slices": int(z.shape[1])}
        for readout in ("pooled", "meanpatch"):
            x = d[readout].astype(np.float32)
            for norm in ("raw", "centered"):
                f_ = x - x.reshape(-1, x.shape[-1]).mean(0) if norm == "centered" else x
                f_ = l2(f_)
                key = f"{readout}/{norm}"
                res[key] = {**geometry(f_), **z_correspondence(f_, z),
                            **{f"zreg_{k}": v for k, v in z_regression(f_, z).items()}}
        results[tag] = res
        print(f"analysed {tag}", flush=True)

    Path(args.out).write_text(json.dumps(results, indent=1))

    # ------------------------------------------------------------ report
    order = sorted(results, key=lambda t: results[t]["pooled/centered"]["mean_abs_dz"])
    print("\n" + "=" * 108)
    print("FROZEN 2D PRIOR ON CT-RATE — no CT training of any kind")
    print("=" * 108)
    hdr = (f"{'backbone':<26s}{'eff.dim':>9s}{'cos_intra':>11s}{'cos_inter':>11s}"
           f"{'|dz| NN':>10s}{'<0.05':>8s}{'z R2':>8s}")
    for readout in ("pooled", "meanpatch"):
        print(f"\n--- readout: {readout} (mean-centred + L2) "
              f"{'-' * 40}\n{hdr}")
        for tag in order:
            r = results[tag][f"{readout}/centered"]
            print(f"{tag:<26s}{r['participation_ratio']:>9.1f}"
                  f"{r['cos_intra_volume']:>11.3f}{r['cos_inter_volume']:>11.3f}"
                  f"{r['mean_abs_dz']:>10.3f}{r['frac_within_0p05']:>8.3f}"
                  f"{r['zreg_r2']:>8.3f}")
    print(f"\nchance |dz| for uniform z = 0.333;  chance frac<0.05 = 0.098;  chance z R2 = 0.0")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
