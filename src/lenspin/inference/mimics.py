from multiprocessing import Pool
from pathlib import Path

import bilby
import numpy as np

from lenspin.inference.pe import SOURCE_KEYS, STUDIES, injection_distance, make_ifos
from lenspin.models.signals import component_masses

SCAN = Path("results/pe_scan")
WORKERS = 8
PADDED = 1 << 18


def overlap(first, second) -> float:
    """Network overlap, maximized over time and phase in each detector."""
    inner = norm_first = norm_second = 0.0
    for x, y in zip(first, second):
        psd = x.power_spectral_density_array
        good = x.frequency_mask & (psd > 0) & (psd < 0.5)
        a, b, s = x.frequency_domain_strain[good], y.frequency_domain_strain[good], psd[good]
        series = np.zeros(len(psd), complex)
        series[good] = a.conj() * b / s
        inner += np.abs(np.fft.ifft(series, PADDED) * PADDED).max()
        norm_first += np.sum(np.abs(a) ** 2 / s)
        norm_second += np.sum(np.abs(b) ** 2 / s)
    return inner / np.sqrt(norm_first * norm_second)


def best_fit(index: int) -> tuple:
    """Highest-likelihood posterior sample of a precessing fit to a lensed signal, in the format of pe.MIMICS."""
    label = f"inj{index}_precessing"
    post = bilby.result.read_in_result(str(SCAN / label / f"{label}_result.hdf5")).posterior
    s = post.loc[post["log_likelihood"].idxmax()]
    m1, m2 = component_masses(s["chirp_mass"], s["mass_ratio"])
    return (round(float(m1), 2), round(float(m2), 2), round(float(np.cos(s["theta_jn"])), 3),
            *(round(float(s[k]), 3) for k in SOURCE_KEYS))  # fmt: skip


def signal(inj: dict):
    return make_ifos(inj, injection_distance(inj))


def mimic(index: int) -> str:
    match = overlap(signal(STUDIES["scan"][index]), signal(STUDIES["mimic"][index]))
    return f"mimic {index}: overlap with the lensed signal {match:.4f}, parameters {best_fit(index)}"


def reverse(index: int) -> str:
    inj = STUDIES["reverse"][index]
    match = overlap(signal(inj), signal({k: v for k, v in inj.items() if k != "spins"}))
    return f"reverse {index}: overlap with the nonspinning source {match:.4f}"


def main() -> None:
    bilby.core.utils.logger.setLevel("ERROR")
    with Pool(WORKERS) as pool:
        for lines in (pool.map(mimic, range(len(STUDIES["mimic"]))), pool.map(reverse, range(len(STUDIES["reverse"])))):
            print("\n".join(lines))


if __name__ == "__main__":
    main()
