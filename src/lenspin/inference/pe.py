import argparse
import json
from pathlib import Path

import bilby
import lal
import lalsimulation
import numpy as np
from bilby.gw.source import lal_binary_black_hole, lal_binary_black_hole_relative_binning

from lenspin.fitting.run_grid import INJECTION_PSI, fibonacci_sky
from lenspin.models.network import F_MIN_DEFAULT, GPS_TIME, NETWORKS, PSD_MODELS
from lenspin.models.signals import F_REF, chirp_mass, component_masses, lens_factor
from lenspin.models.waveoptics import wave_lens_factor

SAMPLING_FREQUENCY = 2048.0
APPROXIMANT = "IMRPhenomXP"
NSKY = 6
D_REF_MPC = 1000.0
MIN_DURATION = 4.0
POST_TRIGGER = 2.0
WIDE_DISTANCE = (300.0, 40000.0)
STUDIES = {
    "network": [
        {"m1": 100.0, "m2": 80.0, "dt": 0.02, "flux": 0.3, "cosi": cosi, "isky": isky, "network": net,
         "distance": 5300.0, "mchirp_span": (0.7, 1.3), "duration": 4.0}
        for cosi in (0.9, 0.5)
        for isky in (3, 0)
        for net in ("HL", "HLVI")
    ],
    "generality": [
        {"m1": m1, "m2": m2, "dt": dt_ms * 1e-3, "flux": flux, "cosi": 0.7, "isky": 0, "network": "HL",
         "target_snr": 25.0, "mchirp_span": (0.4, 1.6)}
        for m1, m2, dts in ((30.0, 30.0, (3.0, 6.0, 12.0)), (100.0, 80.0, (9.0, 19.0, 38.0)))
        for dt_ms in dts
        for flux in (0.1, 0.3, 0.6)
    ],
    "danger": [
        {"m1": m1, "m2": m2, "dt": dt_ms * 1e-3, "flux": flux, "optics": optics, "cosi": 0.7, "isky": 0,
         "network": "HL", "target_snr": 10.0, "mchirp_span": (0.4, 1.6), "distance_range": WIDE_DISTANCE}
        for m1, m2, dt_ms, flux, optics in (
            (120.0, 60.0, 18.5, 0.35, "geometric"),
            (120.0, 60.0, 18.5, 0.35, "wave"),
            (90.0, 90.0, 18.5, 0.35, "geometric"),
            (200.0 / 3.0, 100.0 / 3.0, 5.5, 0.6, "geometric"),
            (30.0, 30.0, 3.5, 0.6, "geometric"),
        )
    ],
    "scan": [
        {"m1": 90.0, "m2": 90.0, "dt": dt_ms * 1e-3, "flux": 0.35, "cosi": 0.7, "isky": 0, "network": "HL",
         "target_snr": 25.0, "mchirp_span": (0.4, 1.6), "distance_range": WIDE_DISTANCE}
        for dt_ms in (10.5, 12.5, 14.5, 16.5, 20.5)
    ],
}  # fmt: skip
HIDDEN_180 = STUDIES["danger"][0]
HIDDEN_100 = STUDIES["danger"][3]
SCAN = {round(inj["dt"] * 1e3, 1): inj for inj in STUDIES["scan"]}
NOISE_SEEDS = (101, 102, 103)
STUDIES["noise_danger"] = [{**inj, "noise_seed": seed} for inj in (HIDDEN_180, HIDDEN_100) for seed in NOISE_SEEDS]
STUDIES["noise_scan"] = [{**SCAN[dt], "noise_seed": seed} for dt in (12.5, 14.5) for seed in NOISE_SEEDS]
STUDIES["inclination"] = [{**inj, "cosi": cosi} for inj in (HIDDEN_180, SCAN[12.5], SCAN[20.5]) for cosi in (0.2, 0.95)]
STUDIES["waveform"] = [{**inj, "approximant": "IMRPhenomXO4a"} for inj in (HIDDEN_180, SCAN[10.5], SCAN[20.5])]
STUDIES["network_wide"] = [{**inj, "mchirp_span": (0.4, 1.6)} for inj in STUDIES["network"]]
STUDIES["network_xo4a"] = [{**inj, "approximant": "IMRPhenomXO4a"} for inj in STUDIES["network_wide"]]
NRSUR_MODES = [[2, 2], [2, 1], [2, 0], [2, -1], [2, -2]]
STUDIES["nrsur"] = [{**SCAN[dt], "approximant": "NRSur7dq4", "mode_array": NRSUR_MODES} for dt in (10.5, 20.5)]
STUDIES["reverse"] = [
    {"m1": m1, "m2": m2, "dt": 0.0, "flux": 0.0, "spins": {"a_1": chi_p, "tilt_1": np.pi / 2}, "cosi": cosi, "isky": 0,
     "network": "HL", "target_snr": 25.0, "mchirp_span": (0.4, 1.6), "distance_range": WIDE_DISTANCE}
    for m1, m2 in ((100.0, 80.0), (40.0, 20.0))
    for chi_p in (0.4, 0.8)
    for cosi in (0.7, 0.2)
]  # fmt: skip
SOURCE_KEYS = ("a_1", "a_2", "tilt_1", "tilt_2", "phi_12", "phi_jl", "theta_jn", "psi", "phase", "ra", "dec")
# Best precessing fits to the "scan" signals (mimics.py): m1, m2, cosi, SOURCE_KEYS. The second one is the best fit of the
# 400-live-point analysis, which found the near-equal-mass mode.
MIMICS = (
    (116.83, 31.52, -0.281, 0.99, 0.89, 2.655, 2.921, 3.568, 0.441, 1.855, 0.212, 0.495, 6.231, 0.891),
    (109.39, 84.54, 0.164, 0.983, 0.989, 0.766, 1.96, 3.145, 5.223, 1.406, 1.225, 2.695, 6.266, 0.867),
    (112.37, 88.19, 0.076, 0.988, 0.966, 0.778, 2.028, 3.155, 5.632, 1.495, 2.82, 1.17, 6.259, 0.813),
    (145.71, 48.15, -0.116, 0.269, 0.958, 0.802, 1.669, 2.053, 0.871, 1.687, 3.016, 1.098, 6.235, 0.845),
    (100.85, 26.47, -0.916, 0.987, 0.334, 3.129, 2.655, 0.084, 1.808, 2.729, 0.331, 3.475, 6.282, 0.97),
)
STUDIES["mimic"] = [
    {"m1": m1, "m2": m2, "dt": 0.0, "flux": 0.0, "spins": dict(zip(SOURCE_KEYS, source)), "cosi": cosi, "isky": 0,
     "network": "HL", "target_snr": 25.0, "mchirp_span": (0.4, 1.6), "distance_range": WIDE_DISTANCE, "duration": 4.0}
    for m1, m2, cosi, *source in MIMICS
]  # fmt: skip
STUDIES["mimic_hm"] = [{**inj, "approximant": "IMRPhenomXPHM"} for inj in STUDIES["mimic"]]
VIEWING_SIDES = ((0.0, np.pi / 2), (np.pi / 2, np.pi))
# Higher-mode mimics 0 and 4 have a narrow true solution, sampled in a box around it; the box of mimic 1 is a control.
MIMIC_BOXES = {
    0: {"chirp_mass": (43.5, 59.0), "mass_ratio": (0.20, 0.37), "a_1": (0.72, 0.99), "tilt_1": (2.35, np.pi)},
    4: {"chirp_mass": (38.8, 47.5), "mass_ratio": (0.15, 0.30), "a_1": (0.5, 0.99), "tilt_1": (2.9, np.pi)},
    1: {"chirp_mass": (70.0, 92.0), "mass_ratio": (0.70, 1.0), "a_1": (0.55, 0.99), "a_2": (0.45, 0.99), "tilt_1": (0.0, 1.3),
        "tilt_2": (1.3, np.pi)},
}  # fmt: skip
STUDIES["mimic_hm_box"] = [
    {**STUDIES["mimic_hm"][i], "source": ("mimic_hm", i), "box": {**MIMIC_BOXES[i], "theta_jn": side}}
    for i in (0, 4)
    for side in VIEWING_SIDES
] + [{**STUDIES["mimic_hm"][1], "source": ("mimic_hm", 1), "box": MIMIC_BOXES[1]}]
# Posterior range of the full-prior fit, widened by 15% on each side.
CHECK_BOXES = {
    ("mimic", 4): {"chirp_mass": (36.819, 64.142), "mass_ratio": (0.1251, 0.3006), "a_1": (0.4315, 0.99), "tilt_1": (1.708, np.pi)},
    ("generality", 11): {"chirp_mass": (31.108, 106.696), "mass_ratio": (0.05, 0.4158)},
    ("generality", 16): {"chirp_mass": (63.595, 94.631), "mass_ratio": (0.3353, 1.0)},
    ("network_wide", 2): {"chirp_mass": (38.503, 64.109), "mass_ratio": (0.1472, 0.3069), "a_1": (0.5781, 0.99), "tilt_1": (2.7882, np.pi)},
    ("reverse", 7): {"chirp_mass": (22.761, 26.402), "mass_ratio": (0.2413, 0.8330), "a_1": (0.3604, 0.99), "tilt_1": (1.0831, 2.0232)},
}  # fmt: skip
STUDIES["box_check"] = [{**STUDIES[s][i], "source": (s, i), "box": box} for (s, i), box in CHECK_BOXES.items()]
STUDY_MODELS = {
    "network": ("precessing", "lensed", "aligned"),
    "generality": ("precessing", "aligned", "lensed"),
    "danger": ("precessing", "lensed", "aligned"),
    "scan": ("precessing", "aligned", "lensed"),
    "noise_danger": ("lensed", "aligned"),
    "noise_scan": ("precessing", "aligned"),
    "inclination": ("precessing", "aligned", "lensed"),
    "waveform": ("precessing", "aligned"),
    "network_wide": ("precessing", "lensed", "aligned"),
    "network_xo4a": ("precessing", "aligned"),
    "nrsur": ("precessing", "aligned"),
    "reverse": ("precessing", "aligned", "lensed"),
    "mimic": ("precessing", "aligned", "lensed"),
    "mimic_hm": ("precessing", "aligned", "lensed"),
    "mimic_hm_box": ("precessing",),
    "box_check": ("precessing",),
}
INJECTIONS = STUDIES["network"]
MODELS = ("aligned", "precessing", "lensed")
Q_MIN = 0.05
SPIN_MAX = 0.99
DT_MAX = 0.06
TIME_WINDOW = 0.1
DISTANCE_RANGE = (300.0, 15000.0)
RB_EPSILON = 0.025
PSD_FLOOR = 1.0
WAVE_F_MIN = 1.0
SAMPLER = {"sampler": "dynesty", "nlive": 400, "sample": "acceptance-walk", "naccept": 60, "dlogz": 0.1}


def lensed_bbh(frequency_array, mass_1, mass_2, luminosity_distance, a_1, tilt_1, phi_12, a_2, tilt_2,
               phi_jl, theta_jn, phase, lens_dt, lens_flux_ratio, **kwargs):  # fmt: skip
    h = lal_binary_black_hole(
        frequency_array, mass_1, mass_2, luminosity_distance, a_1, tilt_1, phi_12, a_2, tilt_2, phi_jl,
        theta_jn, phase, **kwargs,
    )  # fmt: skip
    if h is None:
        return None
    factor = lens_factor(frequency_array, lens_dt, lens_flux_ratio)
    return {k: v * factor for k, v in h.items()}


def wave_lensed_bbh(frequency_array, mass_1, mass_2, luminosity_distance, a_1, tilt_1, phi_12, a_2, tilt_2,
                    phi_jl, theta_jn, phase, lens_dt, lens_flux_ratio, **kwargs):  # fmt: skip
    """Point-mass wave-optics lensing, used only to inject (the lensed model stays geometric)."""
    h = lal_binary_black_hole(
        frequency_array, mass_1, mass_2, luminosity_distance, a_1, tilt_1, phi_12, a_2, tilt_2, phi_jl,
        theta_jn, phase, **kwargs,
    )  # fmt: skip
    if h is None:
        return None
    factor = np.ones(len(frequency_array), complex)
    band = frequency_array >= WAVE_F_MIN
    factor[band] = wave_lens_factor(frequency_array[band], lens_dt, lens_flux_ratio)
    return {k: v * factor for k, v in h.items()}


def guarded_bbh(frequency_array, mass_1, mass_2, luminosity_distance, a_1, tilt_1, phi_12, a_2, tilt_2,
                phi_jl, theta_jn, phase, **kwargs):  # fmt: skip
    """Unlensed source that gives zero likelihood where the waveform model refuses the parameters."""
    try:
        return lal_binary_black_hole(
            frequency_array, mass_1, mass_2, luminosity_distance, a_1, tilt_1, phi_12, a_2, tilt_2, phi_jl,
            theta_jn, phase, **kwargs,
        )  # fmt: skip
    except RuntimeError:
        return None


def guarded_lensed_bbh(frequency_array, mass_1, mass_2, luminosity_distance, a_1, tilt_1, phi_12, a_2, tilt_2,
                       phi_jl, theta_jn, phase, lens_dt, lens_flux_ratio, **kwargs):  # fmt: skip
    try:
        return lensed_bbh(
            frequency_array, mass_1, mass_2, luminosity_distance, a_1, tilt_1, phi_12, a_2, tilt_2, phi_jl,
            theta_jn, phase, lens_dt, lens_flux_ratio, **kwargs,
        )  # fmt: skip
    except RuntimeError:
        return None


def lensed_bbh_relative_binning(frequency_array, mass_1, mass_2, luminosity_distance, a_1, tilt_1, phi_12,
                                a_2, tilt_2, phi_jl, theta_jn, phase, lens_dt, lens_flux_ratio,
                                **kwargs):  # fmt: skip
    freqs = frequency_array if kwargs.get("fiducial", 0) == 1 else np.asarray(kwargs["frequency_bin_edges"])
    h = lal_binary_black_hole_relative_binning(
        frequency_array, mass_1, mass_2, luminosity_distance, a_1, tilt_1, phi_12, a_2, tilt_2, phi_jl,
        theta_jn, phase, **kwargs,
    )  # fmt: skip
    if h is None:
        return None
    factor = lens_factor(freqs, lens_dt, lens_flux_ratio)
    return {k: v * factor for k, v in h.items()}


def waveform_arguments(inj: dict | None = None) -> dict:
    inj = inj or {}
    args = {
        "waveform_approximant": inj.get("approximant", APPROXIMANT),
        "reference_frequency": F_REF,
        "minimum_frequency": F_MIN_DEFAULT,
    }
    if "mode_array" in inj:
        args["mode_array"] = inj["mode_array"]
    return args


def segment_duration(inj: dict) -> float:
    if "duration" in inj:
        return inj["duration"]
    m1, m2 = component_masses(inj["mchirp_span"][0] * chirp_mass(inj["m1"], inj["m2"]), Q_MIN)
    tchirp = lalsimulation.SimInspiralChirpTimeBound(
        F_MIN_DEFAULT, m1 * lal.MSUN_SI, m2 * lal.MSUN_SI, SPIN_MAX, SPIN_MAX
    )
    return max(MIN_DURATION, 2.0 ** np.ceil(np.log2(tchirp + POST_TRIGGER)))


def interferometer(
    prefix: str, f_min: float, duration: float = MIN_DURATION
) -> bilby.gw.detector.Interferometer:
    det = next(d for d in lal.CachedDetectors if d.frDetector.prefix == prefix)
    fr = det.frDetector
    freqs = np.arange(0.0, SAMPLING_FREQUENCY / 2 + 1.0 / duration, 1.0 / duration)
    series = lal.CreateREAL8FrequencySeries(
        "psd", lal.LIGOTimeGPS(0), 0.0, 1.0 / duration, lal.DimensionlessUnit, len(freqs) + 1
    )
    PSD_MODELS[prefix](series, f_min)
    psd = series.data.data[: len(freqs)]
    psd = np.where(psd > 0, psd, PSD_FLOOR)
    # LAL azimuths are clockwise from North; bilby's are counter-clockwise from East.
    return bilby.gw.detector.Interferometer(
        name=prefix,
        power_spectral_density=bilby.gw.detector.PowerSpectralDensity(frequency_array=freqs, psd_array=psd),
        minimum_frequency=f_min,
        maximum_frequency=SAMPLING_FREQUENCY / 2,
        length=4.0,
        latitude=np.degrees(fr.vertexLatitudeRadians),
        longitude=np.degrees(fr.vertexLongitudeRadians),
        elevation=fr.vertexElevation,
        xarm_azimuth=90.0 - np.degrees(fr.xArmAzimuthRadians),
        yarm_azimuth=90.0 - np.degrees(fr.yArmAzimuthRadians),
        xarm_tilt=fr.xArmAltitudeRadians,
        yarm_tilt=fr.yArmAltitudeRadians,
    )


def injection_parameters(inj: dict, distance: float | None = None) -> dict:
    ra, dec = fibonacci_sky(NSKY)[inj["isky"]]
    m1, m2 = inj["m1"], inj["m2"]
    return {
        "chirp_mass": chirp_mass(m1, m2),
        "mass_ratio": m2 / m1,
        "a_1": 0.0,
        "a_2": 0.0,
        "tilt_1": 0.0,
        "tilt_2": 0.0,
        "phi_12": 0.0,
        "phi_jl": 0.0,
        "luminosity_distance": injection_distance(inj) if distance is None else distance,
        "theta_jn": float(np.arccos(inj["cosi"])),
        "psi": INJECTION_PSI,
        "phase": 0.0,
        "ra": ra,
        "dec": dec,
        "geocent_time": float(GPS_TIME),
        "lens_dt": inj["dt"],
        "lens_flux_ratio": inj["flux"],
        **inj.get("spins", {}),
    }


def injection_distance(inj: dict) -> float:
    if "distance" in inj:
        return inj["distance"]
    ifos = make_ifos(inj, D_REF_MPC)
    snr = float(np.sqrt(sum(ifo.meta_data["optimal_SNR"] ** 2 for ifo in ifos)))
    return D_REF_MPC * snr / inj["target_snr"]


def make_ifos(inj: dict, distance: float | None = None) -> bilby.gw.detector.InterferometerList:
    params = injection_parameters(inj, distance)
    duration = segment_duration(inj)
    ifos = bilby.gw.detector.InterferometerList(
        [interferometer(p, F_MIN_DEFAULT, duration) for p in NETWORKS[inj["network"]]]
    )
    start_time = params["geocent_time"] + POST_TRIGGER - duration
    if "noise_seed" in inj:
        bilby.core.utils.random.seed(inj["noise_seed"])
        ifos.set_strain_data_from_power_spectral_densities(
            sampling_frequency=SAMPLING_FREQUENCY, duration=duration, start_time=start_time
        )
    else:
        ifos.set_strain_data_from_zero_noise(
            sampling_frequency=SAMPLING_FREQUENCY, duration=duration, start_time=start_time
        )
    wfg = bilby.gw.WaveformGenerator(
        duration=duration,
        sampling_frequency=SAMPLING_FREQUENCY,
        frequency_domain_source_model=wave_lensed_bbh if inj.get("optics") == "wave" else lensed_bbh,
        parameter_conversion=bilby.gw.conversion.convert_to_lal_binary_black_hole_parameters,
        waveform_arguments=waveform_arguments(inj),
    )
    ifos.inject_signal(waveform_generator=wfg, parameters=params, raise_error=False)
    return ifos


def make_priors(model: str, inj: dict) -> bilby.gw.prior.BBHPriorDict:
    params = injection_parameters(inj, distance=D_REF_MPC)
    mc = params["chirp_mass"]
    t0 = params["geocent_time"]
    priors = bilby.gw.prior.BBHPriorDict(aligned_spin=model != "precessing")
    span = inj["mchirp_span"]
    priors["chirp_mass"] = bilby.gw.prior.UniformInComponentsChirpMass(
        span[0] * mc, span[1] * mc, name="chirp_mass"
    )
    priors["mass_ratio"] = bilby.gw.prior.UniformInComponentsMassRatio(Q_MIN, 1.0, name="mass_ratio")
    priors["luminosity_distance"] = bilby.core.prior.PowerLaw(
        2.0, *inj.get("distance_range", DISTANCE_RANGE), name="luminosity_distance"
    )
    priors["geocent_time"] = bilby.core.prior.Uniform(t0 - TIME_WINDOW, t0 + TIME_WINDOW, name="geocent_time")
    for key in ("mass_1", "mass_2"):
        priors.pop(key, None)
    if model == "precessing":
        priors["a_1"] = bilby.core.prior.Uniform(0.0, SPIN_MAX, name="a_1")
        priors["a_2"] = bilby.core.prior.Uniform(0.0, SPIN_MAX, name="a_2")
    else:
        for i in (1, 2):
            priors[f"chi_{i}"] = bilby.gw.prior.AlignedSpin(
                a_prior=bilby.core.prior.Uniform(0.0, SPIN_MAX), name=f"chi_{i}"
            )
    if model == "lensed":
        priors["lens_dt"] = bilby.core.prior.Uniform(0.0, DT_MAX, name="lens_dt")
        priors["lens_flux_ratio"] = bilby.core.prior.Uniform(0.0, 1.0, name="lens_flux_ratio")
    for key, (low, high) in inj.get("box", {}).items():
        priors[key] = type(priors[key])(minimum=low, maximum=high, name=key)
    return priors


def fiducial(model: str, inj: dict) -> dict:
    params = injection_parameters(inj)
    keep = ["chirp_mass", "mass_ratio", "luminosity_distance", "theta_jn", "psi", "phase", "ra", "dec",
            "geocent_time"]  # fmt: skip
    fid = {k: params[k] for k in keep}
    if model == "precessing":
        fid.update(a_1=0.0, a_2=0.0, tilt_1=0.0, tilt_2=0.0, phi_12=0.0, phi_jl=0.0)
    else:
        fid.update(chi_1=0.0, chi_2=0.0)
    if model == "lensed":
        fid.update(lens_dt=inj["dt"], lens_flux_ratio=inj["flux"])
    return fid


def make_likelihood(model: str, inj: dict, ifos, priors, relative_binning: bool = False, lookup=None):
    source = lensed_bbh_relative_binning if model == "lensed" else lal_binary_black_hole_relative_binning
    if not relative_binning:
        source = guarded_lensed_bbh if model == "lensed" else guarded_bbh
    wfg = bilby.gw.WaveformGenerator(
        duration=segment_duration(inj),
        sampling_frequency=SAMPLING_FREQUENCY,
        frequency_domain_source_model=source,
        parameter_conversion=bilby.gw.conversion.convert_to_lal_binary_black_hole_parameters,
        waveform_arguments=waveform_arguments(inj),
    )
    if not relative_binning:
        if lookup is None:
            return bilby.gw.likelihood.GravitationalWaveTransient(ifos, wfg, priors=priors)
        return bilby.gw.likelihood.GravitationalWaveTransient(
            ifos,
            wfg,
            priors=priors,
            distance_marginalization=True,
            time_marginalization=True,
            distance_marginalization_lookup_table=str(lookup),
        )
    return bilby.gw.likelihood.RelativeBinningGravitationalWaveTransient(
        ifos,
        wfg,
        fiducial_parameters=fiducial(model, inj),
        update_fiducial_parameters=True,
        priors=priors,
        epsilon=RB_EPSILON,
    )


def run(study: str, index: int, model: str, outdir: Path, npool: int, nlive: int, seed: int | None = None) -> dict:
    inj = STUDIES[study][index]
    label = f"inj{index}_{model}"
    distance = injection_distance(inj)
    ifos = make_ifos(inj, distance)
    priors = make_priors(model, inj)
    (outdir / label).mkdir(parents=True, exist_ok=True)
    lookup = outdir / label / "distance_lookup.npz"
    likelihood = make_likelihood(model, inj, ifos, priors, lookup=lookup)
    sampler = {**SAMPLER, "nlive": nlive, "seed": seed}
    result = bilby.run_sampler(
        likelihood=likelihood,
        priors=priors,
        outdir=str(outdir / label),
        label=label,
        npool=npool,
        injection_parameters=injection_parameters(inj, distance),
        save="hdf5",
        **sampler,
    )
    summary = {
        "study": study,
        "index": index,
        **{k: v for k, v in inj.items() if k != "mchirp_span"},
        "mchirp_span": list(inj["mchirp_span"]),
        "distance": distance,
        "duration": segment_duration(inj),
        "model": model,
        "log_evidence": float(result.log_evidence),
        "log_evidence_err": float(result.log_evidence_err),
        "log_noise_evidence": float(result.log_noise_evidence),
        "max_log_likelihood": float(np.max(result.posterior["log_likelihood"])),
        "network_snr": float(np.sqrt(sum(ifo.meta_data["optimal_SNR"] ** 2 for ifo in ifos))),
        "network_mf_snr": float(np.sqrt(sum(abs(ifo.meta_data["matched_filter_SNR"]) ** 2 for ifo in ifos))),
        "nlive": nlive,
        "seed": seed,
    }
    (outdir / f"{label}.json").write_text(json.dumps(summary, indent=1))
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--study", choices=sorted(STUDIES), default="network")
    parser.add_argument("--index", type=int, required=True)
    parser.add_argument("--model", choices=MODELS, required=True)
    parser.add_argument("--outdir", type=Path, default=Path("results/pe"))
    parser.add_argument("--npool", type=int, default=16)
    parser.add_argument("--nlive", type=int, default=SAMPLER["nlive"])
    parser.add_argument("--seed", type=int)
    args = parser.parse_args()
    args.outdir.mkdir(parents=True, exist_ok=True)
    print(json.dumps(run(args.study, args.index, args.model, args.outdir, args.npool, args.nlive, args.seed)))


if __name__ == "__main__":
    main()
