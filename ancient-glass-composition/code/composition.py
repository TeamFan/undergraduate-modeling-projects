"""Glass workbook, compositional transforms and multiplicity adjustment."""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results"
OX = ["SiO2", "Na2O", "K2O", "CaO", "MgO", "Al2O3", "Fe2O3", "CuO", "PbO", "BaO", "P2O5", "SrO", "SnO2", "SO2"]
DELTA = 0.005  # replacement value (% by weight) for "not detected", half the 0.01 reporting step
MAJOR = ["SiO2", "CaO", "Al2O3", "CuO", "PbO", "BaO", "P2O5"]  # used to score the weathering correction
TYPE = {"高钾": "high-K", "铅钡": "Pb-Ba"}
WEATHER = {"无风化": False, "风化": True}
COLOR = {"蓝绿": "blue-green", "浅蓝": "light blue", "紫": "purple", "深绿": "dark green", "深蓝": "dark blue",
         "浅绿": "light green", "黑": "black", "绿": "green"}


# ------------------------------------------------------------------ data
def load():
    x = pd.read_excel(ROOT / "data" / "attachment.xlsx", sheet_name=None)
    s1, s2, s3 = x.values()
    art = s1.copy()
    art.columns = ["id", "decoration", "type", "color", "weathered"]
    art["type"] = art["type"].map(TYPE)
    art["weathered"] = art["weathered"].map(WEATHER)
    art["color"] = art["color"].map(COLOR)

    pts = s2.copy()
    pts.columns = ["point"] + OX
    pts[OX] = pts[OX].fillna(0.0)
    pts["id"] = pts["point"].str.extract(r"^(\d+)")[0].astype(int)
    pts["kind"] = np.select([pts.point.str.contains("未风化点"), pts.point.str.contains("严重风化点")],
                            ["unweathered spot", "severely weathered spot"], "regular")
    pts = pts.merge(art[["id", "type", "weathered", "decoration", "color"]], on="id", how="left")
    pts.loc[pts.kind == "unweathered spot", "weathered"] = False
    pts.loc[pts.kind == "severely weathered spot", "weathered"] = True
    pts["total"] = pts[OX].sum(1)
    pts["valid"] = pts.total.between(85, 105)
    pts["point_en"] = pts.point.str.replace("部位", "-part").str.replace("未风化点", "-unweathered").str.replace(
        "严重风化点", "-severe")

    unk = s3.copy()
    unk.columns = ["id", "weathered"] + OX
    unk[OX] = unk[OX].fillna(0.0)
    unk["weathered"] = unk["weathered"].map(WEATHER)
    unk["total"] = unk[OX].sum(1)
    return art, pts, unk


def closure(X):
    X = np.asarray(X, float)
    return 100 * X / X.sum(1, keepdims=True)


def clr(X, delta=None):
    X = closure(np.where(np.asarray(X, float) <= 0, DELTA if delta is None else delta, X))
    L = np.log(X)
    return L - L.mean(1, keepdims=True)


def clr_inv(Z):
    E = np.exp(Z)
    return closure(E)


def calibrate(Zu, Zw):
    """Calibrated weathering correction in clr coordinates.

    If clr(w) = clr(u) - Delta + e, with the weathering noise e independent of the unweathered state u, the best
    linear predictor of clr(u) given clr(w) is mu_u + S_u (S_u + S_e)^+ (clr(w) - mu_w).  With separate
    coordinate regressions the gain of part j is b_j = var_u,j / var_w,j, capped at 1 (b = 1 gives the plain shift).
    """
    vu = Zu.var(0, ddof=1)
    vw = Zw.var(0, ddof=1)
    b = np.where(vw > 0.0, np.minimum(1.0, vu / np.where(vw > 0.0, vw, 1.0)), 1.0)
    return Zu.mean(0), Zw.mean(0), b


def predict_calibrated(Zw, params):
    mu_u, mu_w, b = params
    return mu_u + b * (Zw - mu_w)


def aitchison(a, b):
    return float(np.linalg.norm(clr(a[None]) - clr(b[None])))


def holm(p):
    p = np.asarray(p)
    order = np.argsort(p)
    adj = np.empty_like(p)
    m = len(p)
    run = 0
    for r, i in enumerate(order):
        run = max(run, (m - r) * p[i])
        adj[i] = min(run, 1.0)
    return adj


def bh(p):
    p = np.asarray(p)
    m = len(p)
    order = np.argsort(p)
    adj = np.empty_like(p)
    prev = 1.0
    for r in range(m - 1, -1, -1):
        i = order[r]
        prev = min(prev, p[i] * m / (r + 1))
        adj[i] = prev
    return adj
