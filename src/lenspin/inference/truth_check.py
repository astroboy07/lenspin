import json
import warnings
from multiprocessing import Pool
from pathlib import Path

import bilby
import numpy as np
from scipy.optimize import minimize

from lenspin.inference.pe import (
    SAMPLING_FREQUENCY,
    STUDIES,
    injection_distance,
    injection_parameters,
    make_ifos,
    make_likelihood,
    make_priors,
)

warnings.filterwarnings("ignore")
bilby.core.utils.logger.setLevel("ERROR")

RESULTS = Path("results")
FOLDERS = {
    "reverse": ("pe_reverse",),
    "mimic": ("pe_mimic", "nlive1000_mimic"),
    "mimic_hm": ("pe_mimic_hm", "nlive1000_mimic_hm", "nlive1000_mimic_hm_b"),
}
JITTERS = np.linspace(-0.5, 0.5, 9) / SAMPLING_FREQUENCY
LENS_KEYS = ("lens_dt", "lens_flux_ratio")
CLIMB_STEPS = {"chirp_mass": 0.5, "mass_ratio": 0.015, "chi_1": 0.015, "chi_2": 0.015, "theta_jn": 0.03, "psi": 0.03,
               "phase": 0.06, "ra": 0.015, "dec": 0.015, "lens_dt": 6e-5, "lens_flux_ratio": 0.015}  # fmt: skip
CLIMB_EVALUATIONS = 3000
WORKERS = 18


def sampled_maximum(folder: str, index: int) -> float:
    path = RESULTS / folder / f"inj{index}_precessing.json"
    return json.loads(path.read_text())["max_log_likelihood"] if path.exists() else np.nan


def injected_likelihood(study: str, index: int) -> float:
    """Marginalized ln L of the precessing model at the injected parameters."""
    inj = STUDIES[study][index]
    distance = injection_distance(inj)
    ifos, priors = make_ifos(inj, distance), make_priors("precessing", inj)
    params = {k: v for k, v in injection_parameters(inj, distance).items() if k not in LENS_KEYS}
    # The marginalized likelihood expects these two at the start of the data and at the median of the distance prior.
    params.update(geocent_time=float(ifos.start_time), luminosity_distance=priors["luminosity_distance"].rescale(0.5))
    lookup = RESULTS / f"pe_{study}" / f"inj{index}_precessing" / "distance_lookup.npz"
    likelihood = make_likelihood("precessing", inj, ifos, priors, lookup=lookup)
    values = []
    for jitter in JITTERS:
        likelihood.parameters.update({**params, "time_jitter": jitter})
        values.append(float(likelihood.log_likelihood_ratio()))
    return max(values)


def lensed_maximum(study: str, index: int) -> float:
    """Marginalized ln L of the lensed model after a local climb from the best posterior sample."""
    inj = STUDIES[study][index]
    folder = RESULTS / f"pe_{study}" / f"inj{index}_lensed"
    post = bilby.result.read_in_result(str(folder / f"inj{index}_lensed_result.hdf5")).posterior
    best = {k: float(v) for k, v in post.loc[post["log_likelihood"].idxmax()].items()}
    ifos, priors = make_ifos(inj, injection_distance(inj)), make_priors("lensed", inj)
    bounds = [(priors[k].minimum, priors[k].maximum) for k in CLIMB_STEPS]
    likelihood = make_likelihood("lensed", inj, ifos, priors, lookup=folder / "distance_lookup.npz")

    def loss(x: np.ndarray) -> float:
        likelihood.parameters.update({**best, **dict(zip(CLIMB_STEPS, x))})
        return -float(likelihood.log_likelihood_ratio())

    start = np.array([best[k] for k in CLIMB_STEPS])
    simplex = np.vstack([start, start + np.diag(list(CLIMB_STEPS.values()))])
    options = {"maxfev": CLIMB_EVALUATIONS, "initial_simplex": simplex}
    return -minimize(loss, start, method="Nelder-Mead", bounds=bounds, options=options).fun


def check(job: tuple) -> str:
    study, index = job
    injected = injected_likelihood(study, index)
    runs = [(f, sampled_maximum(f, index)) for f in FOLDERS[study]]
    missed = [f"{f} {injected - value:+.1f}" for f, value in runs if np.isfinite(value)]
    lensed = injected - lensed_maximum(study, index)
    return f"{study} {index}: ln L {injected:.2f}, minus sampled maximum: {', '.join(missed)}; minus lensed maximum {lensed:+.1f}"


def main() -> None:
    jobs = [(study, index) for study in FOLDERS for index in range(len(STUDIES[study]))]
    with Pool(WORKERS) as pool:
        for line in pool.imap(check, jobs):
            print(line, flush=True)


if __name__ == "__main__":
    main()
