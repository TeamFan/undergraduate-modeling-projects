"""Render the report plots with the same coordinates and flight plans as the tables."""
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from further_analysis import destination
from model import total_distance

RES = Path(__file__).resolve().parent.parent / "results"
OUTPUT = RES / "figures"
PREAMBLE = r"""\documentclass[border=4pt]{standalone}
\usepackage[T1]{fontenc}
\usepackage{lmodern}
\usepackage{pgfplots}
\usetikzlibrary{shapes.geometric}
\definecolor{sea}{HTML}{12609B}
\definecolor{fire}{HTML}{BE4819}
\definecolor{jade}{HTML}{00775C}
\pgfplotsset{compat=1.18,axis lines*=left,tick align=outside,grid=major,
grid style={gray!15},tick label style={font=\small},scaled ticks=false,
legend style={font=\small,draw=none,fill=white,cells={anchor=west}}}
\begin{document}\begin{tikzpicture}
"""
PALETTE = ["sea", "fire", "jade", "violet", "teal", "magenta", "brown",
           "black!65", "blue", "orange!80!black"]


def save(name, options, elements):
    OUTPUT.mkdir(parents=True, exist_ok=True)
    source = PREAMBLE + r"\begin{axis}[" + options + "]\n" + "\n".join(elements)
    source += r"\end{axis}\end{tikzpicture}\end{document}"
    with TemporaryDirectory() as tmp:
        path = Path(tmp)
        (path / "plot.tex").write_text(source, encoding="utf-8")
        out = subprocess.run(["pdflatex", "-halt-on-error", "-interaction=nonstopmode", "plot.tex"],
                             cwd=path, capture_output=True, text=True)
        if out.returncode:
            raise RuntimeError(out.stdout[-1500:])
        (OUTPUT / (name+".pdf")).write_bytes((path / "plot.pdf").read_bytes())
        subprocess.run(["pdftoppm", "-r", "200", "-singlefile", "-png", "plot.pdf",
                        str(OUTPUT / name)], cwd=path, check=True)


def plot(style, xy, legend=None):
    pts = " ".join(f"({x:.8f},{y:.8f})" for x,y in xy)
    if legend is None:
        style += ",forget plot"
    cmd = r"\addplot[" + style + "] coordinates {" + pts + "};"
    return cmd if legend is None else cmd + r"\addlegendentry{" + legend + "}"


def label(xy, text, style):
    x,y = xy
    return rf"\node[{style}] at (axis cs:{x:.8f},{y:.8f}) {{{text}}};"


def route_map(name, cities, plan=None):
    pts = dict(zip(cities.name_en, cities[["lon","lat"]].to_numpy()))
    base = pts["Ziyang"]
    elements = []
    if plan:
        for i, (r,d) in enumerate(zip(plan["routes"],plan["route_km"])):
            style = PALETTE[i]+",thick,"+("solid","dashed","dashdotted","dotted")[i % 4]
            elements.append(plot(style, [base]+[pts[j] for j in r]+[base],
                                 f"H{i+1} ({d:.0f} km)"))
    for i,(city,xy) in enumerate(pts.items(),1):
        if city == "Ziyang":
            continue
        elements.append(label(xy, str(i), r"circle,font=\scriptsize\bfseries,inner sep=1pt,"
                              "fill=white,draw=black!55,minimum size=11pt"))
    elements.append(plot("only marks,mark=star,mark size=5pt,very thick,fire",[base],"Ziyang"))
    if not plan:
        elements.append(plot("only marks,mark=x,very thick,sea,mark size=5pt",
                             [np.mean(list(pts.values()),axis=0)],"Mean"))
    save(name, r"width=12cm,height=11.8cm,xmin=101.35,xmax=107.9,ymin=26.2,ymax=32.85,"
         r"xlabel={Longitude ($^\circ$E)},ylabel={Latitude ($^\circ$N)},"
         r"legend pos=south east,legend columns=2,column sep=4pt", elements)


def contours(cities, landscape):
    base = cities.loc[cities.name_en == "Ziyang",["lon","lat"]].to_numpy()[0]
    bearings = np.linspace(0., 2*np.pi,181)
    elements = []
    for level, idx in zip([5,25,50,100,200,400], [136,33,94,161,64,11]):
        lo, hi = np.zeros(len(bearings)), np.full(len(bearings),200.)
        for _ in range(34):
            dist = (lo+hi)/2
            pts = np.column_stack(destination(*base,bearings,dist))
            above = total_distance(pts,cities)-total_distance(base,cities) > level
            lo,hi = np.where(above,lo,dist),np.where(above,dist,hi)
        elements.append(plot("sea,thick",pts))
        elements.append(label(pts[idx],str(level),r"font=\small,fill=white,inner sep=1pt"))
    phi = np.radians(landscape["cheapest_direction_bearing_deg"])
    elements.append(plot("fire,very thick,-stealth",[base,destination(*base,phi,40)]))
    elements.append(plot("only marks,fire,mark=*",[base]))
    save("q1_contours", r"width=12cm,height=10cm,xmin=103.3,xmax=105.95,xtick distance=.5,ymin=29.05,ymax=31.31,"
         r"xlabel={Longitude ($^\circ$E)},ylabel={Latitude ($^\circ$N)}",elements)


def render(cities, loss_table, histories):
    a = json.loads((RES/"results.json").read_text())
    joint = json.loads((RES/"results_q4.json").read_text())
    landscape = json.loads((RES/"further_analysis.json").read_text())["q1"]
    route_map("q1_location",cities)
    contours(cities,landscape)
    for name,key in [("q2_routes","shortest"),("q3_routes_compromise","compromise"),
                     ("q3_routes_minloss","lowest_loss")]:
        route_map(name,cities,a["q3"][key])
    excess = histories - a["q1"]["weber"]["total_km"]
    save("q1_ga_convergence", r"width=11.5cm,height=9.8cm,xlabel={Generation},"
         r"ylabel={Excess distance (km)},ymode=log,xmin=0,xmax=200,legend pos=north east",[
        plot("sea,thick",enumerate(excess.mean(0)),"Mean over 20 seeds"),
        plot("fire,dashed,thick",enumerate(excess.max(0)),"Worst seed")])
    save("q3_loss_curve", r"width=11cm,height=7.5cm,xmin=0,xmax=480,ymin=0,ymax=50,"
         r"xlabel={Minutes on board},ylabel={Loss rate (\%)},legend pos=north west",[
        plot("fire,thick",[(t,12*(t/300)**3) for t in range(0,481,5)],"Cubic law"),
        plot("only marks,mark=*,sea,mark size=1.6pt",zip(loss_table.minutes,100*loss_table.rate),
             "Attachment 3"),
        plot("gray,dashed",[(300,0),(300,50)])])
    f = pd.read_csv(RES/"q3_tradeoff.csv")
    p = f.loc[f.ideal_distance.idxmin()]
    common = r"width=15.4cm,height=7.7cm,xlabel={Total flight distance (km)},ylabel={Loss (kg)},"
    save("q3_tradeoff",common+"ymode=log,legend pos=north east,xmin=2500,xmax=5250",[
        plot("sea,thick,mark=*,mark size=1.45pt",zip(f.distance_km,f.loss_kg),"Efficient plans"),
        plot("only marks,mark=square*,mark size=3pt,fire",[(p.distance_km,p.loss_kg)],"Compromise")])
    tab = pd.read_csv(RES/"q4_joint.csv")
    items = [plot("only marks,mark=*,mark size=1.3pt,black!35",zip(tab.distance_km,tab.loss_kg),
                  "Candidate plans")]
    for key,t,col in [("winner","Chengdu","fire,mark=square*"),("local","Local search","jade,mark=*"),
                      ("runner_up","Grid candidate","sea,mark=triangle*")]:
        plan = joint[key]
        items.append(plot("only marks,mark size=3pt,"+col,[(plan["distance_km"],plan["loss_kg"])],t))
    save("q4_candidates",common+"legend pos=south west",items)
