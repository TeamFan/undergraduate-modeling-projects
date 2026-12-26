"""Run the four depot and routing experiments from the three workbooks."""
import argparse
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd

import exact
from further_analysis import comparisons, q1_landscape
from model import (distance_matrix, fit_loss_curve, genetic_algorithm, haversine, load_data,
                   total_distance, vertex_condition, weber_point)

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results"
# English names for the 21 prefecture-level units (attachment order)
EN = {"成都市": "Chengdu", "自贡市": "Zigong", "攀枝花市": "Panzhihua", "泸州市": "Luzhou",
      "德阳市": "Deyang", "绵阳市": "Mianyang", "广元市": "Guangyuan", "遂宁市": "Suining",
      "内江市": "Neijiang", "乐山市": "Leshan", "南充市": "Nanchong", "眉山市": "Meishan",
      "宜宾市": "Yibin", "广安市": "Guang'an", "达州市": "Dazhou", "雅安市": "Ya'an",
      "巴中市": "Bazhong", "资阳市": "Ziyang", "阿坝州": "Aba", "甘孜州": "Garze", "凉山州": "Liangshan"}


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def main(tables_only=False):
    cities, loss_table = load_data()
    cities["name_en"] = cities["city"].map(EN)
    q = cities["demand"].to_numpy(float)
    out = {"n_cities": int(len(cities)), "total_demand_kg": float(q.sum())}

    # ------------------------------------------------------------ problem 1
    log("Problem 1: spherical Weber point")
    f = lambda p: total_distance(p, cities)
    centroid = cities[["lon", "lat"]].mean().to_numpy()
    weber, f_weber = weber_point(cities)
    ga_runs = []
    histories = []
    for seed in range(20):
        x, fx, hist = genetic_algorithm(f, seed)
        ga_runs.append({"seed": seed, "lon": x[0], "lat": x[1], "total_km": fx,
                        "offset_km": float(haversine(x[0], x[1], weber[0], weber[1]))})
        histories.append(hist)
    ga = pd.DataFrame(ga_runs)
    ga.to_csv(RES / "q1_ga_runs.csv", index=False)
    nearest = int(np.argmin(haversine(weber[0], weber[1], cities["lon"], cities["lat"])))
    gnorm, wk = vertex_condition(nearest, cities)
    out["q1"] = {
        "centroid": {"lon": centroid[0], "lat": centroid[1], "total_km": f(centroid)},
        "weber": {"lon": weber[0], "lat": weber[1], "total_km": f_weber},
        "weber_coincides_with": cities.loc[nearest, "name_en"],
        "weber_to_city_km": float(haversine(weber[0], weber[1], cities.loc[nearest, "lon"], cities.loc[nearest, "lat"])),
        "vertex_condition_norm": gnorm,
        "vertex_condition_weight": wk,
        "centroid_excess_km": f(centroid) - f_weber,
        "centroid_to_weber_km": float(haversine(*centroid, *weber)),
        "ga_runs": len(ga),
        "ga_total_mean": float(ga.total_km.mean()),
        "ga_total_std": float(ga.total_km.std(ddof=1)),
        "ga_total_max": float(ga.total_km.max()),
        "ga_offset_mean_km": float(ga.offset_km.mean()),
        "ga_offset_max_km": float(ga.offset_km.max()),
    }
    # base = hospital site at the Weber point
    base = cities.loc[nearest, ["lon", "lat"]].to_numpy(float)
    D = distance_matrix(base, cities)

    # ------------------------------------------------------------ loss curve
    c, p, maxdev = fit_loss_curve(loss_table)
    out["loss_fit"] = {"c": c, "p": p, "max_abs_dev": maxdev}

    fit_error = np.abs(.12*(loss_table.minutes.to_numpy()/300)**3-loss_table.rate.to_numpy())
    assert fit_error.max() <= .00005
    out["loss_fit"]["cubic_max_abs_dev"] = float(fit_error.max())
    weighted, _ = weber_point(cities, q)
    landscape = q1_landscape(cities, nearest, base)
    main_result, _ = exact.run(cities, base, weighted)
    out["q2"] = dict(tsp_km=main_result["tsp_km"], **main_result["shortest"])
    out["q3"] = main_result
    (RES/"results.json").write_text(json.dumps(out,indent=2,default=float)+"\n")
    checks = dict(q1=landscape, q2=comparisons(cities, base, D, main_result["shortest"]))
    (RES/"further_analysis.json").write_text(json.dumps(checks,indent=2,default=float)+"\n")
    if not tables_only:
        from figures import render
        render(cities, loss_table, np.array(histories))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--tables-only", action="store_true", help="skip figure rendering")
    main(parser.parse_args().tables_only)
