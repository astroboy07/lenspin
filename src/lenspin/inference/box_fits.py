import json
from pathlib import Path

import bilby
import numpy as np
from scipy.special import logsumexp

from lenspin.inference.pe import STUDIES, make_priors

bilby.core.utils.logger.setLevel("ERROR")

RESULTS = Path("results")
# Runs in pe_<study>_s<seed> with 500 live points (1000 for box_check 1).
SEEDS = (1, 2)
NARROW = (0, 4)
CONTROL = 4


def log_evidence(folder: str, index: int, model: str = "precessing") -> float:
    return json.loads((RESULTS / folder / f"inj{index}_{model}.json").read_text())["log_evidence"]


def log_prior_fraction(inj: dict) -> float:
    """Logarithm of the prior probability inside the box."""
    full = make_priors("precessing", {k: v for k, v in inj.items() if k != "box"})
    return sum(np.log(full[k].cdf(high) - full[k].cdf(low)) for k, (low, high) in inj["box"].items())


def box_evidence(study: str, index: int, seed: int) -> float:
    """ln Z over the full prior of the solution inside the box."""
    return log_evidence(f"pe_{study}_s{seed}", index) + log_prior_fraction(STUDIES[study][index])


def total_evidence(mimic: int, seeds: tuple = SEEDS) -> float:
    """ln Z of a higher-mode mimic: both viewing sides plus the other solution, found by the full-prior fit."""
    sides = [i for i, inj in enumerate(STUDIES["mimic_hm_box"]) if inj["source"] == ("mimic_hm", mimic)]
    parts = [np.mean([box_evidence("mimic_hm_box", i, seed) for seed in seeds]) for i in sides]
    return float(logsumexp([*parts, log_evidence("nlive1000_mimic_hm", mimic)]))


def main() -> None:
    print("higher-mode mimics, lnB lensed vs precessing")
    for mimic in NARROW:
        lensed = log_evidence("pe_mimic_hm", mimic, "lensed")
        per_seed = ", ".join(f"seed {s}: {lensed - total_evidence(mimic, (s,)):.2f}" for s in SEEDS)
        print(f"  mimic {mimic}: {lensed - total_evidence(mimic):.2f} ({per_seed})")
    change = box_evidence("mimic_hm_box", CONTROL, 1) - log_evidence("pe_mimic_hm", 1)
    print(f"control, mimic 1: box minus full prior {change:+.2f}")
    print("other injections, box minus full prior and lnB lensed vs precessing")
    for i, inj in enumerate(STUDIES["box_check"]):
        study, index = inj["source"]
        z = [box_evidence("box_check", i, s) for s in SEEDS]
        full, lensed = log_evidence(f"pe_{study}", index), log_evidence(f"pe_{study}", index, "lensed")
        print(f"  {study} {index}: change {z[0] - full:+.1f}, {z[1] - full:+.1f}; lnB {lensed - z[0]:.1f}, {lensed - z[1]:.1f}")


if __name__ == "__main__":
    main()
