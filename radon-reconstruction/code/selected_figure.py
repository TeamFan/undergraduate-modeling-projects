"""Render image and error fields from the numerical reconstruction arrays."""
import numpy as np
from PIL import Image

from common import FIG, RES


def panels(truth, baseline, selected, focus):
    """Shared intensity scale across estimates, shared error scale across methods."""
    fields = [truth, baseline, selected, abs(baseline-truth)/.2, abs(selected-truth)/.2]
    gap = np.ones((truth[focus].shape[0], 1))
    parts = [item for x in fields for item in (x[focus], gap)]
    cells = np.hstack(parts[:-1])
    return np.rint(255*np.clip(cells, 0, 1)).astype(np.uint8)


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    with np.load(RES/"recon_examples.npz") as base, np.load(RES/"selected_examples.npz") as fit:
        for name in ("digits", "shepp_logan"):
            focus = np.s_[33:58, 25:75] if name == "digits" else np.s_[:, :]
            for m in (10, 180):
                z = panels(base[f"{name}_truth"], base[f"{name}_{m}_1_TV"],
                           fit[f"{name}_{m}"], focus)
                Image.fromarray(z).save(FIG/f"selected_{name}_{m}.png")


if __name__ == "__main__":
    main()
