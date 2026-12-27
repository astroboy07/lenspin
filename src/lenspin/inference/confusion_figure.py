import bilby
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from lenspin.inference.confusion import OUT
from lenspin.inference.pe import POST_TRIGGER, STUDIES, injection_distance, make_ifos

WIDTH = 7.0
INK, GRID = "#0b0b0b", "#e1e0d9"
BLUE, ORANGE, GREEN = "#2a78d6", "#eb6834", "#1baf7a"
FILLED = {"markersize": 4.5, "markeredgecolor": "white", "markeredgewidth": 0.5}
OPEN = {"markersize": 4, "markerfacecolor": "none", "markeredgecolor": GREEN, "markeredgewidth": 0.9}
GROUPS = {
    "lensed": ("lensed, nonspinning", {"marker": "o", "color": BLUE, **FILLED}),
    "precessing": ("precessing, not lensed", {"marker": "s", "color": ORANGE, **FILLED}),
    "mimic": ("precessing, not lensed,\nbest fit to a lensed signal", {"marker": "D", "color": GREEN, **FILLED}),
    "mimic_hm": ("same, with higher modes", {"marker": "D", **OPEN}),
}
EXAMPLE = 0
WINDOW = (-0.13, 0.05)
FINE = 1 << 17
STYLE = {"font.family": "serif", "font.serif": ["cmr10"], "mathtext.fontset": "cm", "axes.formatter.use_mathtext": True,
         "pdf.fonttype": 42, "font.size": 8, "axes.edgecolor": INK, "xtick.color": INK, "ytick.color": INK,
         "axes.labelcolor": INK, "axes.linewidth": 0.6}  # fmt: skip


def style(ax) -> None:
    ax.grid(color=GRID, linewidth=0.5)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


def whitened(inj: dict) -> list:
    out = []
    for ifo in make_ifos(inj, injection_distance(inj)):
        psd = ifo.power_spectral_density_array
        good = ifo.frequency_mask & (psd > 0) & (psd < 0.5)
        h = np.zeros(len(good), complex)
        h[good] = ifo.frequency_domain_strain[good] / np.sqrt(psd[good])
        out.append(h)
    return out


def waveform_panel(ax) -> None:
    """Whitened H1 strain; the mimic is shifted in time to the largest network overlap, as in the fit."""
    lensed, mimic = (whitened(STUDIES[study][EXAMPLE]) for study in ("scan", "mimic"))
    inner = sum(np.fft.fft(a.conj() * b, FINE).real for a, b in zip(lensed, mimic))
    shift = np.argmax(inner) / FINE
    mimic = [b * np.exp(-2j * np.pi * shift * np.arange(len(b))) for b in mimic]
    t = np.arange(FINE) * STUDIES["mimic"][EXAMPLE]["duration"] / FINE - POST_TRIGGER
    keep = (t > WINDOW[0]) & (t < WINDOW[1])
    x, y = (np.fft.irfft(s[0], FINE)[keep] for s in (lensed, mimic))
    scale = np.abs(x).max()
    ax.plot(1e3 * t[keep], x / scale, "-", color=BLUE, linewidth=1.4, label=GROUPS["lensed"][0])
    ax.plot(1e3 * t[keep], y / scale, "--", color=GREEN, linewidth=1.2, label=GROUPS["precessing"][0])
    ax.set_xlim(1e3 * WINDOW[0], 1e3 * WINDOW[1])
    ax.set_xlabel("time [ms]")
    ax.set_ylabel("whitened strain (normalized)")
    ax.legend(frameon=False, fontsize=7, loc="lower left")
    style(ax)


def evidence_panel(ax, table: pd.DataFrame) -> None:
    ax.plot([-10, 80], [-10, 80], color=INK, linewidth=0.8)
    for group, (label, marker) in GROUPS.items():
        g = table[table["group"] == group]
        ax.plot(g["lnB_precessing_vs_aligned"], g["lnB_lensed_vs_aligned"], linestyle="none", label=label, **marker)
    ax.text(0.03, 0.97, "lensed model preferred", transform=ax.transAxes, fontsize=7, va="top", color=INK)
    ax.text(0.98, 0.03, "precessing model\npreferred", transform=ax.transAxes, fontsize=7, ha="right", color=INK)
    ax.set_xlim(-4, 80)
    ax.set_ylim(-8, 135)
    ax.set_xlabel(r"evidence for precession $\ln\mathcal{B}_{p/a}$")
    ax.set_ylabel(r"evidence for lensing $\ln\mathcal{B}_{\ell/a}$")
    style(ax)


def main() -> None:
    bilby.core.utils.logger.setLevel("ERROR")
    plt.rcParams.update(STYLE)
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 3.0), constrained_layout=True)
    waveform_panel(axes[0])
    evidence_panel(axes[1], pd.read_csv(OUT / "evidence.csv"))
    fig.legend(*axes[1].get_legend_handles_labels(), loc="outside lower center", ncol=4, frameon=False, fontsize=7)
    fig.savefig(OUT / "confusion.pdf")
    fig.savefig(OUT / "confusion.png", dpi=220)


if __name__ == "__main__":
    main()
