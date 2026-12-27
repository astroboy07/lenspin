import json
from pathlib import Path

import pandas as pd

from lenspin.inference.box_fits import NARROW, RESULTS, log_evidence, total_evidence
from lenspin.inference.pe import MODELS, STUDIES

OUT = Path("results/confusion")
GROUPS = {
    "network_wide": "lensed",
    "generality": "lensed",
    "scan": "lensed",
    "inclination": "lensed",
    "danger": "lensed",
    "reverse": "precessing",
    "mimic": "mimic",
    "mimic_hm": "mimic_hm",
}
RERUNS = {("scan", 1, "precessing"), ("inclination", 2, "aligned")}
LOUD = 14.0


def evidence(study: str, index: int, model: str) -> float:
    if study == "mimic_hm" and model == "precessing" and index in NARROW:
        return total_evidence(index)
    return log_evidence(f"nlive1000_{study}" if (study, index, model) in RERUNS else f"pe_{study}", index, model)


def collect() -> pd.DataFrame:
    rows = []
    for study, group in GROUPS.items():
        for index, inj in enumerate(STUDIES[study]):
            z = {model: evidence(study, index, model) for model in MODELS}
            info = json.loads((RESULTS / f"pe_{study}" / f"inj{index}_aligned.json").read_text())
            rows.append({
                "group": group, "study": study, "index": index, "m1": inj["m1"], "m2": inj["m2"], "dt": inj["dt"],
                "flux": inj["flux"], "cosi": inj["cosi"], "network": inj["network"], "network_snr": info["network_snr"],
                "lnB_precessing_vs_aligned": z["precessing"] - z["aligned"],
                "lnB_lensed_vs_aligned": z["lensed"] - z["aligned"],
                "lnB_lensed_vs_precessing": z["lensed"] - z["precessing"],
            })  # fmt: skip
    return pd.DataFrame(rows)


def main() -> None:
    table = collect()
    OUT.mkdir(parents=True, exist_ok=True)
    table.to_csv(OUT / "evidence.csv", index=False)
    print("lnB lensed vs precessing")
    lensed = table[table["group"] == "lensed"]
    for name, part in (("loud", lensed[lensed["network_snr"] > LOUD]), ("faint", lensed[lensed["network_snr"] <= LOUD])):
        lnb = part["lnB_lensed_vs_precessing"]
        print(f"  lensed, {name}: {len(part)} injections, {lnb.min():.1f} to {lnb.max():.1f}")
    print(table[table["group"] != "lensed"].drop(columns=["group", "dt", "flux", "network"]).round(2).to_string(index=False))


if __name__ == "__main__":
    main()
