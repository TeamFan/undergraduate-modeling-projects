"""Artefact-level contrasts, classification margins and weathering benchmarks."""
import itertools
import math

import numpy as np
import pandas as pd

from composition import (RES, OX, MAJOR, bh, calibrate, closure, clr, clr_inv,
                         load, predict_calibrated)


def points_by_object(d):
    """Average log ratios over ordinary sampling sites on each artefact."""
    x = d[d.kind == "regular"].copy()
    z = pd.DataFrame(clr(x[OX].to_numpy()), columns=OX)
    z["id"] = x.id.to_numpy()
    z["weathered"] = x.weathered.to_numpy()
    g = z.groupby(["id", "weathered"])[OX].mean().reset_index()
    assert g.id.is_unique
    return g[OX].to_numpy(), g.weathered.to_numpy(bool)


def centre_test(x, labels, rng):
    """Exact label enumeration for small samples, random permutations otherwise."""
    n, k = len(x), int(labels.sum())
    grand = x.sum(axis=0)
    def distances(indices):
        weather = x[indices].sum(axis=1)
        return np.linalg.norm(weather / k - (grand - weather) / (n - k), axis=1)
    observed = distances(np.flatnonzero(labels)[None, :])[0]
    exact = math.comb(n, k) < 100000
    if exact:
        sets = np.array(list(itertools.combinations(range(n), k)))
    else:
        sets = rng.random((50000, n)).argsort(axis=1)[:, :k]
    hits = (distances(sets) >= observed - 1e-10).sum()
    p = hits / len(sets) if exact else (1 + hits) / (1 + len(sets))
    return dict(n=n, weathered=k, distance=observed, exact=exact, samples=len(sets), p=p)


def residual_pairs(x, groups, pairs):
    # Refit the binary status effect separately for each resample.
    mats = []
    for ids in groups:
        z = x[ids]
        z -= z.mean(axis=1, keepdims=True)
        mats.append(z.transpose(0, 2, 1) @ z)
    v = sum(mats)
    std = np.sqrt(np.maximum(0, np.diagonal(v, axis1=1, axis2=2)))
    i, j = pairs
    with np.errstate(invalid="ignore", divide="ignore"):
        return v[:, i, j] / (std[:, i] * std[:, j])


def fisher_difference(r1, r2, n1, n2):
    """Compare two partial correlations after fitting one binary covariate."""
    def transform(r):
        return np.arctanh(np.clip(r, -1 + 1e-14, 1 - 1e-14))

    return (transform(r1) - transform(r2)) / np.sqrt(1 / (n1 - 4) + 1 / (n2 - 4))


def site_intervals(d, z, rng, size=2000):
    """Resample sites within type and status, refitting both status means."""
    names = ["Fe2O3-CuO", "SiO2-Fe2O3", "CaO-CuO", "CaO-SrO"]
    pairs = np.array([[OX.index(x) for x in pair.split("-")] for pair in names]).T
    rows = []
    for ty in ["high-K", "Pb-Ba"]:
        groups = [np.flatnonzero((d.type == ty) & (d.weathered == w)) for w in (False, True)]
        r = residual_pairs(z, [ix[None, :] for ix in groups], pairs)[0]
        b = residual_pairs(z, [rng.choice(ix, (size, len(ix))) for ix in groups], pairs)
        lo, hi = np.nanpercentile(b, [2.5, 97.5], axis=0)
        for j, name in enumerate(names):
            rows.append(dict(pair=name, type=ty, r=r[j], ci_low=lo[j], ci_high=hi[j]))
    return pd.DataFrame(rows)


def associations(d, rng, size=10000):
    cols = [j for j, name in enumerate(OX) if (d[name] > 0).mean() >= 0.5]
    pairs = np.triu_indices(len(cols), 1)
    tab = pd.DataFrame({"pair": [OX[cols[a]] + "-" + OX[cols[b]] for a, b in zip(*pairs)]})
    ns, bs, centres = [], [], []
    for ty in ["high-K", "Pb-Ba"]:
        x, w = points_by_object(d[d.type == ty])
        centres.append(dict(type=ty, **centre_test(x, w, rng)))
        x = x[:, cols]
        groups = [np.flatnonzero(~w), np.flatnonzero(w)]
        r = residual_pairs(x, [ix[None, :] for ix in groups], pairs)[0]
        tab["r_" + ty] = r
        ns.append(len(w))
        b = residual_pairs(x, [rng.choice(ix, (size, len(ix))) for ix in groups], pairs)
        bs.append(b)
    stat = fisher_difference(tab["r_high-K"], tab["r_Pb-Ba"], *ns)
    tab["p_approx"] = [math.erfc(abs(t) / np.sqrt(2)) for t in stat]
    tab["q_bh"] = bh(tab.p_approx.to_numpy())
    tab["difference"] = tab["r_high-K"] - tab["r_Pb-Ba"]
    diff = bs[0] - bs[1]
    tab["replications"] = np.isfinite(diff).sum(0)
    tab["lo"], tab["hi"] = np.nanpercentile(diff, [2.5, 97.5], axis=0)
    tab.sort_values("p_approx").to_csv(RES / "q4_ordinary_sites.csv", index=False)
    pd.DataFrame(centres).to_csv(RES / "q1_ordinary_sites.csv", index=False)


def boundaries(d, unknown, rng):
    score = (d.PbO + d.BaO).to_numpy()
    y = (d.type == "Pb-Ba").to_numpy()
    rows = []
    for i in sorted(d.id.unique()):
        test = (d.id == i).to_numpy()
        cut = (score[~test & ~y].max() + score[~test & y].min()) / 2
        margin = (score[test] - cut) * (2 * y[test].astype(int) - 1)
        rows.append(dict(id=i, n=test.sum(), threshold=cut, margin=margin.min(),
                         errors=((score[test] > cut) != y[test]).sum()))
    pd.DataFrame(rows).to_csv(RES / "q2_heldout_margin.csv", index=False)
    cut = (score[~y].max() + score[y].min()) / 2
    rows = []
    for _, r in unknown.iterrows():
        oxides = np.array([r.PbO, r.BaO])
        z = rng.standard_normal((100000, 2))
        for sigma in [0.05, 0.10, 0.20, 0.40]:
            p = (np.exp(sigma * z) * oxides).sum(1) > cut
            rows.append(dict(id=r.id, log_sd=sigma, threshold=cut, trials=len(p),
                             disagreement=(p != (oxides.sum() > cut)).mean()))
    pd.DataFrame(rows).to_csv(RES / "q3_threshold_sensitivity.csv", index=False)


def benchmark(d):
    rows = []
    mi = [OX.index(k) for k in MAJOR]
    for obj in sorted(set(d.loc[d.weathered, "id"]) & set(d.loc[~d.weathered, "id"])):
        test = d[d.id == obj]
        train = d[(d.id != obj) & (d.type == test.type.iloc[0])]
        raw = train.loc[~train.weathered, OX].to_numpy()
        u, w = clr(raw), clr(train.loc[train.weathered, OX].to_numpy())
        target = closure(test.loc[~test.weathered, OX].to_numpy().mean(0, keepdims=True))
        x = test.loc[test.weathered, OX].to_numpy()
        methods = {
            "unweathered mean": closure(raw).mean(0, keepdims=True),
            "unweathered centre": clr_inv(u.mean(0, keepdims=True)),
            "median shift": clr_inv(clr(x) + np.median(u, 0) - np.median(w, 0)),
            "calibrated": clr_inv(predict_calibrated(clr(x), calibrate(u, w))),
        }
        for model, pred in methods.items():
            err = np.abs(pred - target)
            rows.append(dict(id=obj, model=model, mae=err[:, mi].mean(), mae_all=err.mean(),
                             aitchison=np.linalg.norm(clr(pred) - clr(target), axis=1).mean()))
    pd.DataFrame(rows).to_csv(RES / "q1_location_benchmarks.csv", index=False)


def reference_ranges(V):
    raw = V[OX].to_numpy(float)
    w_all = V.weathered.to_numpy(bool)
    Z = clr(raw)
    shift = {}
    for ty in ["high-K", "Pb-Ba"]:
        mask = (V.type == ty).to_numpy()
        shift[ty] = Z[mask & ~w_all].mean(0) - Z[mask & w_all].mean(0)
    # plausibility: share of predicted major-oxide values inside the range of the unweathered points of the type
    rows = []
    for ty in ["high-K", "Pb-Ba"]:
        m = (V.type == ty).to_numpy()
        control = closure(raw[m & ~w_all])
        lo_, hi_ = control.min(0), control.max(0)
        X = raw[m & w_all]
        Zt = Z[m & w_all]
        cal = calibrate(Z[m & ~w_all], Z[m & w_all])
        add = closure(np.clip(X + raw[m & ~w_all].mean(0) - X.mean(0), 0, None))
        preds = {"no correction": closure(X), "additive shift (wt%)": add,
                 "clr median shift": clr_inv(Zt + np.median(Z[m & ~w_all], 0) - np.median(Zt, 0)),
                 "clr mean shift": clr_inv(Zt + shift[ty]), "calibrated clr shift": clr_inv(predict_calibrated(Zt, cal))}
        jj = [OX.index(o) for o in MAJOR]
        for name, P in preds.items():
            inside = (P[:, jj] >= lo_[jj] - 1e-9) & (P[:, jj] <= hi_[jj] + 1e-9)
            rows.append({"type": ty, "model": name, "n_points": len(P), "share_values_in_range": float(inside.mean()),
                         "points_all_in_range": int(inside.all(1).sum())})
    pd.DataFrame(rows).to_csv(RES / "q1_correction_plausibility.csv", index=False)


def robust_reconstructions(d, rng):
    """Sample all sites of each selected object together and refit median shifts."""
    rows = []
    for ty, df in d.groupby("type"):
        w = df.weathered.to_numpy(bool)
        x = clr(df[OX].to_numpy())
        ids, labels = np.unique(df.id.to_numpy(), return_inverse=True)
        groups = [np.flatnonzero(labels == j) for j in range(len(ids))]
        delta = np.median(x[~w], 0) - np.median(x[w], 0)
        shifts = []
        while len(shifts) < 2500:
            ii = np.concatenate([groups[i] for i in rng.integers(len(ids), size=len(ids))])
            status = w[ii]
            if status.any() and not status.all():
                shifts.append(np.median(x[ii[~status]], 0) - np.median(x[ii[status]], 0))
        for point, z in zip(df.loc[w, "point_en"], x[w]):
            values = clr_inv(z[None] + delta)[0]
            lo, hi = np.percentile(clr_inv(z[None] + np.stack(shifts)), [5, 95], axis=0)
            for j, ox in enumerate(OX):
                rows.append(dict(point=point, type=ty, oxide=ox, median_shift=values[j],
                                 lo=lo[j], hi=hi[j]))
    pd.DataFrame(rows).to_csv(RES / "q1_median_reconstructions.csv", index=False)


def analyse():
    _, pts, unk = load()
    d = pts[pts.valid].reset_index(drop=True)
    associations(d, np.random.default_rng(10261))
    boundaries(d, unk, np.random.default_rng(10262))
    benchmark(d)
    reference_ranges(d)
    robust_reconstructions(d, np.random.default_rng(10263))


if __name__ == "__main__":
    analyse()
