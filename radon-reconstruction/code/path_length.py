"""Sensitivity of masked selection to the path length and the smallest weight."""
import numpy as np

import common
from footprint import Beam, accelerator, projections
from selection import fit, output, write
from tomo import angles


def main():
    phantoms = common.phantoms_fine()
    scores, paths = [], []
    bins = int(np.ceil(np.sqrt(2)*common.N))+1
    grid = [3e-5, 1e-4] + common.TV_LAMBDAS
    common.RES.mkdir(exist_ok=True)
    with accelerator() as kernel:
        for m in (10, 45, 180):
            theta = angles(m)
            operator = Beam(common.N, theta, bins, r=2, kernel=kernel)
            upper = operator.upper()
            for name, hi in phantoms.items():
                b0 = projections(hi, theta, bins, common.F)
                target = common.coarse(hi)
                for eta in common.CRIME_NOISE:
                    for seed in (common.SEEDS if m == 10 else [0]):
                        key = dict(phantom=name, angles=m, noise=eta, seed=seed)
                        b, _ = common.add_noise(b0, eta, m, seed)
                        x, path, info = fit(operator, b, upper, steps=800, grid=grid)
                        delta = output(x, common.N) - target
                        error = np.linalg.norm(delta)/np.linalg.norm(target)
                        scores.append(dict(**key, **info, rel_err=error))
                        paths.extend(dict(**key, **entry) for entry in path)
                        print(name, m, eta, seed, info['weight'], error, flush=True)
    write("long_path.csv", paths)
    write("long_refit.csv", scores)


if __name__ == "__main__":
    main()
