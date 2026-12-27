"""Shortest covers, efficient distance-loss pairs and comparative depot choice."""
import json
import math
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from location import location_bounds
from model import FLEET, PAYLOAD, RANGE, SPEED, distance_matrix, haversine, total_distance

HERE = Path(__file__).resolve().parent
RES = HERE.parent / "results"
BUDGETS = (0, .05, .10, .15, .20, .25, .30, .35, .40, .50, .75, 1.0)
TOL = 1.e-7


def compile_engine(target):
    subprocess.run([os.environ.get("CXX", "c++"), "-std=c++17", "-O3",
                    str(HERE / "routes.cpp"), "-o", str(target)], check=True)


class Instance:
    """Distances, local handover and independent reconstruction of all reported plans."""

    def __init__(self, cities, location, exponent=3.0, plateau=False, fleet=FLEET):
        self.fleet = fleet
        d = distance_matrix(location, cities)
        ix = np.flatnonzero(d[0, 1:] > 1.e-9)
        self.names = cities.name_en.to_numpy()[ix].tolist()
        self.q = cities.demand.to_numpy(float)[ix]
        ids = np.r_[ix + 1, 0]
        self.d = d[np.ix_(ids, ids)]
        self.p = exponent
        self.plateau = plateau
        self.direct = float(np.sum(self.q * self.rate(self.d[-1, :-1])))

    def rate(self, distance):
        t = distance / (5*SPEED)
        return .12 * (np.minimum(t, 1.) if self.plateau else t)**self.p

    def configure(self, engine):
        n = len(self.names)
        engine.send(f"{n} {self.fleet} {RANGE} {PAYLOAD} 0.12 {self.p} {5*SPEED} {int(self.plateau)}")
        engine.send(" ".join(map(str, self.q)))
        engine.send(" ".join(map(str, self.d.ravel())))

    def evaluate(self, routes, limit=RANGE, capacity=PAYLOAD, wait=0.):
        if not 1 <= len(routes) <= self.fleet or any(not path for path in routes):
            raise ValueError("invalid number of flights")
        if sorted(i for path in routes for i in path) != list(range(len(self.names))):
            raise ValueError("missing or repeated destination")
        records, legs, losses, loads, lengths = [], [], [], [], []
        for h, path in enumerate(routes, 1):
            carried = float(sum(self.q[path]))
            loads.append(carried)
            elapsed, previous = 0., -1
            for stops,j in enumerate(path + [-1]):
                km = float(self.d[previous, j])
                legs.append(km)
                elapsed += km
                quantity = float(self.q[j]) if j != -1 else 0.
                exposure = elapsed + stops*wait
                loss = quantity * self.rate(exposure)
                losses.append(loss)
                records.append(dict(helicopter=h, hospital=self.names[j] if j != -1 else "(return)",
                                    leg_km=km, cumulative_km=elapsed, arrival_min=exposure*60/SPEED,
                                    demand_kg=quantity, on_board_before_kg=carried, loss_kg=loss))
                carried -= quantity
                previous = j
            lengths.append(elapsed)
        if max(loads) > capacity or max(lengths) > limit + TOL:
            raise ValueError("resource violation")
        return dict(distance_km=math.fsum(legs), loss_kg=math.fsum(losses), helicopters=len(routes),
                    route_km=lengths, route_load_kg=loads,
                    max_arrival_min=max(r["arrival_min"] for r in records if r["demand_kg"]),
                    routes=[[self.names[j] for j in r] for r in routes]), records

    def indices(self, plan):
        return [[self.names.index(j) for j in r] for r in plan["routes"]]


class Engine:
    def __init__(self, executable, instance):
        self.executable = executable
        self.instance = instance

    def __enter__(self):
        self.process = subprocess.Popen([str(self.executable)], stdin=subprocess.PIPE,
                                        stdout=subprocess.PIPE, text=True)
        self.instance.configure(self)
        return self

    def __exit__(self, exc, *_):
        self.process.stdin.close()
        self.process.stdout.close()
        if self.process.wait() != 0 and exc is None:
            raise RuntimeError("route search failed")

    def send(self, message):
        print(message, file=self.process.stdin, flush=True)

    def read(self):
        value = self.process.stdout.readline()
        if not value:
            raise RuntimeError("route search stopped before returning a solution")
        return value

    def plan(self, task):
        a, b, paths = self.read().split(maxsplit=2)
        limits = list(map(float, task.split()[2:4])) if task.startswith("fleet") else []
        if task.startswith("slack"):
            if float(a)<0:
                return None
            cap, deadline = map(float, task.split()[1:])
            routes = json.loads(paths)
            if float(a)>1e30:
                plan, _ = self.instance.evaluate(routes)
                assert all(len(r)==1 for r in routes) and plan["distance_km"]<=cap+TOL
                return dict(stop_min=math.inf, **plan)
            plan, _ = self.instance.evaluate(routes, wait=float(a))
            np.testing.assert_allclose([plan["max_arrival_min"]*SPEED/60, plan["distance_km"]],
                                       [deadline, float(b)], rtol=0, atol=TOL)
            assert plan["distance_km"] <= cap + TOL
            return dict(stop_min=float(a)*60/SPEED, **plan)
        wait = float(task.split()[3]) if task.startswith("timed") else 0.
        plan, _ = self.instance.evaluate(json.loads(paths), *limits, wait=wait)
        if task.startswith("timed") and plan["max_arrival_min"]*SPEED/60 > float(task.split()[4])+TOL:
            raise ValueError("delivery beyond time budget")
        if task.startswith("distance"):
            plan["tsp_km"] = float(a)
        if task.startswith(("distance", "fleet")):
            np.testing.assert_allclose(float(b), plan["distance_km"], atol=TOL, rtol=0)
        else:
            np.testing.assert_allclose([float(a), float(b)], [plan["distance_km"], plan["loss_kg"]],
                                       atol=TOL, rtol=0)
            cap, ceiling = map(float, task.split()[1:3])
            if (cap > 0 and plan["distance_km"] > cap+TOL) or plan["loss_kg"] > ceiling+TOL:
                raise ValueError("box violation")
        return plan

    def solve(self, task):
        self.send(task)
        if task.startswith("box"):
            return [self.plan(task) for _ in range(int(self.read()))]
        return self.plan(task)


def pareto(plans):
    """Tie tolerance absorbs summation-order differences for reversed cycles."""
    out = []
    for p in sorted(plans, key=lambda v: (round(v["distance_km"], 7), v["loss_kg"], v["routes"])):
        if not out or p["loss_kg"] < out[-1]["loss_kg"] - 1.e-9:
            out.append(p)
    return out


def front(engine, d0):
    """Cover the attainable frontier in overlapping rectangles with feasible corners."""
    free = engine.solve(f"loss 0 {engine.instance.direct + 0.5}")
    witness = engine.solve(f"loss {d0} 6000")
    plans = [witness, free]
    for eps in BUDGETS[1:] + (float("inf"),):
        cap = min(d0*(1+eps), free["distance_km"])
        box = engine.solve(f"box {cap} {witness['loss_kg']+TOL}")
        if not box:
            raise RuntimeError("previous witness missing from a larger distance budget")
        plans.extend(box)
        witness = min(box, key=lambda p: p["loss_kg"])
        if cap >= free["distance_km"]:
            break
    f = pareto(plans)
    for i, p in enumerate(f, 1):
        p["plan"] = i
        p["excess_distance"] = p["distance_km"] / d0 - 1
        p["ideal_distance"] = score(p, f[0], f[-1])
    return f


def score(plan, fastest, lowest):
    x = (plan["distance_km"] - fastest["distance_km"]) / (lowest["distance_km"] - fastest["distance_km"])
    y = (plan["loss_kg"] - lowest["loss_kg"]) / (fastest["loss_kg"] - lowest["loss_kg"])
    return math.hypot(x, y)


def fleet_table(engine):
    # The ceilings restrict the search, and each successful call returns an
    # explicit feasible witness below the ceiling. A missing witness raises.
    rows = []
    for k in range(2, 11):
        p = engine.solve(f"fleet {k} 2000 12000 {2700+180*(k-2)}")
        assert p["helicopters"] == k
        rows.append(dict(k=k, distance_km=p["distance_km"], longest_route_km=max(p["route_km"]),
                         routes=json.dumps(p["routes"])))
    pd.DataFrame(rows).to_csv(RES / "q2_fleet_size.csv", index=False)
    rows = []
    for limit, cap in ([(r, 12000) for r in (980,1000,1200,1500,1750,2000,2600)] +
                       [(2000,q) for q in (2000,3000,4000,6000,8000)]):
        ceiling = 3700 if cap == 2000 or limit == 980 else 3200
        p = engine.solve(f"fleet 0 {limit} {cap} {ceiling}")
        rows.append(dict(range_km=limit, payload_kg=cap, distance_km=p["distance_km"],
                         helicopters=p["helicopters"], longest_route_km=max(p["route_km"]),
                         max_load_kg=max(p["route_load_kg"]), routes=json.dumps(p["routes"])))
    pd.DataFrame(rows).to_csv(RES / "q2_range_payload.csv", index=False)


def export_table(plans, name):
    rows = []
    for p in plans:
        rows.append({k: json.dumps(v) if isinstance(v, list) else v for k,v in p.items()})
    pd.DataFrame(rows).to_csv(RES / name, index=False)


def detail(instance, plan, filename):
    _, rows = instance.evaluate(instance.indices(plan))
    pd.DataFrame(rows).to_csv(RES / filename, index=False)


def tradeoff(cities, base, executable):
    inst = Instance(cities, base)
    with Engine(executable, inst) as solver:
        distance = solver.solve("distance")
        fleet_table(solver)
        f = front(solver, distance["distance_km"])
    first, last = f[0], f[-1]
    if distance["tsp_km"] <= RANGE:
        raise ValueError("one helicopter is feasible")
    chosen = min(f, key=lambda p:p["ideal_distance"])
    export_table(f, "q3_tradeoff.csv")
    samples = []
    for eps in BUDGETS:
        q = min((p for p in f if p["excess_distance"] <= eps+1.e-10), key=lambda p:p["loss_kg"])
        samples.append(dict(eps=eps, **q))
    export_table(samples, "q3_pareto.csv")
    detail(inst, first, "q2_route_detail.csv")
    detail(inst, chosen, "q3_knee_route_detail.csv")
    weights = []
    for w in np.arange(1,20)/20:
        def linear(p):
            x = (p["distance_km"]-first["distance_km"])/(last["distance_km"]-first["distance_km"])
            y = (p["loss_kg"]-last["loss_kg"])/(first["loss_kg"]-last["loss_kg"])
            return (1-w)*x + w*y
        winner = min(f, key=linear)
        weights.append(dict(loss_weight=w, **winner))
    export_table(weights, "q3_weight_choice.csv")
    speed = [dict(speed_kmh=v, q2_loss_kg=first["loss_kg"]*(SPEED/v)**3,
                  compromise_kg=chosen["loss_kg"]*(SPEED/v)**3,
                  minloss_kg=last["loss_kg"]*(SPEED/v)**3)
             for v in [200.,255.,300.,400.]]
    pd.DataFrame(speed).to_csv(RES / "q3_speed_sensitivity.csv", index=False)
    alt = []
    for exponent in [2,3,4]:
        g = Instance(cities, base, exponent)
        values = [g.evaluate(g.indices(v))[0]["loss_kg"] for v in f]
        for v, val in zip(f, values):
            alt.append(dict(exponent=exponent, plan=v["plan"], loss_kg=val,
                            distance_km=v["distance_km"], reoptimised=False))
        cap = chosen["distance_km"]
        with Engine(executable, g) as solver:
            w = solver.solve(f"loss {cap} {values[chosen['plan']-1]+TOL}")
        alt.append(dict(exponent=exponent, reoptimised=True, **w))
    export_table(alt, "q3_loss_law.csv")
    return dict(tsp_km=distance["tsp_km"], shortest=first, compromise=chosen, lowest_loss=last,
                direct_flight_lower_bound_kg=inst.direct, efficient_pairs=len(f))


def site_coordinates(cities, base, weighted):
    yield "Ziyang", base
    yield "demand-weighted Weber", weighted
    for city in cities.itertuples():
        if city.name_en != "Ziyang":
            yield city.name_en, [city.lon, city.lat]
    for x in np.arange(104.,105.01,.25):
        for y in np.arange(29.75,30.76,.25):
            yield f"grid {x:.2f}E {y:.2f}N", [x,y]


def refine(cities, routes, start, finish, executable):
    """Move the depot for fixed sequences, then reoptimise all routes at that site."""
    xy = cities[["lon","lat"]].to_numpy(float)
    names = list(cities.name_en)
    q = cities.demand.to_numpy(float)
    paths = [[names.index(s) for s in r] for r in routes]
    assert sorted(i for r in paths for i in r) == list(range(len(q)))
    d = distance_matrix(xy[0],cities)[1:,1:]
    pieces = [(r, np.cumsum([0.] + [d[i,j] for i,j in zip(r,r[1:])])) for r in paths]

    def objective(z):
        km, loss = 0., 0.
        depot = haversine(*z, xy[:,0], xy[:,1])
        for r, a in pieces:
            arrival = a + depot[r[0]]
            length = arrival[-1]+depot[r[-1]]
            if length > RANGE:
                return np.inf
            km += length
            loss += .12*np.sum(q[r]*(arrival/(5*SPEED))**3)
        return score(dict(distance_km=km,loss_kg=loss),start,finish)

    z = np.array([104.25,30.75])
    step = .1
    moves = np.array([(i,j) for i in (-1,0,1) for j in (-1,0,1)])
    while step > 1.e-8:
        valid = [v for v in z+step*moves if 104. <= v[0] <= 104.5 and 30.5 <= v[1] <= 30.75]
        nxt = min(valid, key=objective)
        if objective(nxt) >= objective(z):
            step *= .5
        else:
            z = nxt
    inst = Instance(cities,z)
    r = objective(z)
    cap = start["distance_km"] + r*(finish["distance_km"]-start["distance_km"])
    ceiling = finish["loss_kg"] + r*(start["loss_kg"]-finish["loss_kg"])
    with Engine(executable,inst) as solver:
        shortest = solver.solve("distance")
        least = solver.solve(f"loss 0 {inst.direct+0.5}")
        assert shortest["distance_km"] >= start["distance_km"] and least["loss_kg"] >= finish["loss_kg"]
        candidates = solver.solve(f"box {cap+TOL} {ceiling+TOL}")
    win = min(candidates, key=lambda p: score(p,start,finish))
    detail(inst,win,"q4_local_route_detail.csv")
    return dict(lon=float(z[0]),lat=float(z[1]),fixed_order_score=r,score=score(win,start,finish),
                min_route_km=shortest["distance_km"], min_loss_kg=least["loss_kg"], **win)


def weight_interval(plans, start, finish, outer):
    """Exact lower envelope around w=1/2 for (1-w)x^2+w*y^2."""
    assert .55*plans[0]["score"]**2 < .45*outer**2
    def terms(p):
        x = (p["distance_km"]-start["distance_km"])/(finish["distance_km"]-start["distance_km"])
        y = (p["loss_kg"]-finish["loss_kg"])/(start["loss_kg"]-finish["loss_kg"])
        return x*x, y*y-x*x
    results = []
    for i,p in enumerate(plans):
        a,b = terms(p)
        lo,hi = .45,.55
        for j,q in enumerate(plans):
            if i == j:
                continue
            c,d = terms(q)
            if b > d:
                hi = min(hi, (c-a)/(b-d))
            elif b < d:
                lo = max(lo, (c-a)/(b-d))
            elif a > c:
                lo = 1.
            if lo > hi:
                break
        if lo <= hi:
            results.append(dict(site=p["site"],lo=lo,hi=hi,distance_km=p["distance_km"],
                                loss_kg=p["loss_kg"]))
    return sorted(results,key=lambda r:r["lo"])


def sites(cities, base, weighted, executable, benchmark):
    """Find the global best compromise over the candidate list with common scales."""
    points = list(site_coordinates(cities, base, weighted))
    ends = []
    data = []
    for name, xy in points:
        inst = Instance(cities, xy)
        with Engine(executable, inst) as solver:
            shortest = solver.solve("distance")
            least = solver.solve(f"loss 0 {inst.direct+0.5}")
        ends.append((shortest, least))
        data.append(dict(site=name, lon=xy[0], lat=xy[1], sum_distance_km=total_distance(xy,cities),
                         weighted_distance_tkm=total_distance(xy,cities,cities.demand.to_numpy())/1000,
                         min_route_km=shortest["distance_km"], min_loss_kg=least["loss_kg"],
                         min_loss_route_km=least["distance_km"], shortest_routes=shortest["routes"],
                         min_loss_routes=least["routes"]))
    near = min(range(len(points)), key=lambda i: data[i]["min_route_km"])
    low = min(range(len(points)), key=lambda i: data[i]["min_loss_kg"])
    with Engine(executable, Instance(cities, points[near][1])) as solver:
        # Among minimum-distance solutions choose the orientation with least loss.
        start = solver.solve(f"loss {data[near]['min_route_km']} 6000")
    finish = ends[low][1]
    bound = score(benchmark, start, finish)
    xmin, xmax = start["distance_km"], finish["distance_km"]
    ymin, ymax = finish["loss_kg"], start["loss_kg"]
    cap, ceiling = xmin+bound*(xmax-xmin), ymin+bound*(ymax-ymin)
    proposals = []
    for i,(name,xy) in enumerate(points):
        lb = score(dict(distance_km=data[i]["min_route_km"], loss_kg=data[i]["min_loss_kg"]),
                   start, finish)
        data[i]["score_lower_bound"] = lb
        if lb > bound + TOL:
            continue
        with Engine(executable, Instance(cities, xy)) as solver:
            contenders = solver.solve(f"box {cap+TOL} {ceiling+TOL}")
        for p in pareto(contenders):
            proposals.append(dict(site=name, score=score(p, start, finish), **p))
    proposals.sort(key=lambda p:p["score"])
    assert proposals and proposals[0]["score"] <= bound + TOL
    best = proposals[0]
    export_table(data, "q4_candidates.csv")
    export_table(proposals, "q4_joint.csv")
    detail(Instance(cities, dict(points)[best["site"]]), best, "q4_route_detail.csv")
    runner = next(p for p in proposals if p["site"] != best["site"])
    local = refine(cities,runner["routes"],start,finish,executable)
    bounds = location_bounds(cities, proposals, local, start, finish)
    return dict(local=local, location_bounds=bounds, weight_intervals=weight_interval(proposals,start,finish,bound),
                distance_site=points[near][0], loss_site=points[low][0], common_endpoints=[start,finish],
                reference_score=bound, search_box=[cap,ceiling], winner=best,
                runner_up=runner)


def continuation(cities, base, main, summary, executable):
    """Minimum loss if deterioration stops at the final tabulated value."""
    loc = summary["local"]
    site = cities.loc[cities.name_en == "Chengdu", ["lon", "lat"]].to_numpy()[0]
    cases = [("shortest", base, main["shortest"]), ("compromise", base, main["compromise"]),
             ("Chengdu", site, summary["winner"]), ("local", [loc["lon"],loc["lat"]],loc)]
    checks = []
    for name,xy,p in cases:
        g = Instance(cities, xy, plateau=True)
        value = g.evaluate(g.indices(p))[0]["loss_kg"]
        with Engine(executable,g) as solver:
            best = solver.solve(f"loss {p['distance_km']} {value+TOL}")
        checks.append(dict(plan=name, cap_km=p["distance_km"], cubic_kg=p["loss_kg"],
                           fixed_plateau_kg=value, **best))
    export_table(checks, "q3_continuation.csv")


def service_delays():
    """Stress test the four fixed manifests with a common unloading delay."""
    rows = []
    for name, prefix in [("shortest","q2"), ("compromise","q3_knee"),
                         ("Chengdu","q4"), ("local","q4_local")]:
        t = pd.read_csv(RES/(prefix+"_route_detail.csv"))
        preceding = t.groupby("helicopter").cumcount()
        drops = t.demand_kg > 0
        for minutes in [0,5,10,15]:
            arrival = t.arrival_min + preceding*minutes
            rows.append(dict(plan=name, service_min=minutes, last_drop_min=arrival[drops].max(),
                             last_return_min=arrival[~drops].max(),
                             total_loss_kg=(.12*t.demand_kg*(arrival/300)**3).sum()))
    pd.DataFrame(rows).to_csv(RES/"q4_service_delays.csv",index=False)


def delivery_window(cities, base, main, summary, executable):
    """Compare delivery horizons at common, site-specific and aircraft budgets."""
    cap = main["compromise"]["distance_km"]
    loc = summary["local"]
    sites = pd.read_csv(RES/"q4_candidates.csv",float_precision="round_trip")
    xy = {r.site:[r.lon, r.lat] for r in sites.itertuples()}
    xy["local"] = [loc["lon"],loc["lat"]]
    xy["Ziyang"] = base
    baseline = {"Ziyang":main["compromise"], "Chengdu":summary["winner"], "local":loc}
    horizons, losses = [], []
    for name, position in xy.items():
        for fleet in [FLEET,3]:
            g = Instance(cities, position, fleet=fleet)
            reference = baseline.get(name)
            budgets = {"common":cap}
            fixed = None
            if reference:
                route = g.indices(reference)
                _, records = g.evaluate(route)
                data = pd.DataFrame(records)
                prior = data.groupby("helicopter").cumcount()
                usable = (prior>0)&(data.demand_kg>0)
                fixed = ((300-data.arrival_min[usable])/prior[usable]).min()
                if abs(reference["distance_km"]-cap)>TOL:
                    budgets["site"] = reference["distance_km"]
            with Engine(executable,g) as solver:
                for budget, distance in budgets.items():
                    row = dict(site=name, budget=budget, cap_km=distance, fleet=fleet, fixed_min=fixed)
                    winner = solver.solve(f"slack {distance} {5*SPEED}")
                    horizons.append(dict(**row,feasible=bool(winner),**(winner or {})))
                    if not winner:
                        continue
                    for minutes in [0,5,10,15]:
                        if minutes>winner["stop_min"]:
                            continue
                        wait = minutes*SPEED/60
                        feasible, _ = g.evaluate(g.indices(winner),wait=wait)
                        ceiling = feasible["loss_kg"]
                        if fixed is not None and minutes<=fixed:
                            base_plan, _ = g.evaluate(route,wait=wait)
                            ceiling = min(ceiling,base_plan["loss_kg"])
                        plan = solver.solve(f"timed {distance} {ceiling+TOL} {wait} {5*SPEED}")
                        losses.append(dict(**row,stop_min=minutes,**plan))
    export_table(horizons,"q4_stop_budget.csv")
    export_table(losses,"q4_timed_routes.csv")


def run(cities, base, weighted):
    RES.mkdir(exist_ok=True)
    with TemporaryDirectory() as temp:
        engine = Path(temp)/"routes"
        compile_engine(engine)
        main = tradeoff(cities, base, engine)
        summary = sites(cities, base, weighted, engine, main["compromise"])
        continuation(cities, base, main, summary, engine)
        service_delays()
        delivery_window(cities,base,main,summary,engine)
    (RES/"results_q4.json").write_text(json.dumps(summary, indent=2)+"\n")
    return main, summary
