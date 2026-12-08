#!/usr/bin/env python3
"""Sherpa LO+PS and NLO+PS predictions for the CMS UPC dijet selection
(CMS_2026_UPC_DIJETS, Pb+Pb at 5.02 TeV), one figure per observable and jet
radius, each with all its uncertainties.

Each prediction is a line with its MC statistical errors as thin bars, and one
band per source of uncertainty, told apart by fill style: light fill for the
7-point scale envelope, hatching for the nuclear PDF, dark fill for the photon
PDF (NLO+PS only). The colour gives the prediction.

Usage:
    python3 cms2026_plots.py [-i DIR] [-o DIR] [--format pdf png] [--match REGEX]

DIR (default: this script's directory) holds one directory per prediction,
lops/ and nlops/, each with
    nominal.yoda.gz  central values with MC statistical errors
    scale.yoda.gz    7-point scale envelope, as y-errors around the nominal
    npdf.yoda.gz     nuclear-PDF band, likewise
    gpdf.yoda.gz     photon-PDF band, likewise (NLO+PS only)
A missing band file is skipped with a warning. --match selects objects by a
regex on their name, e.g. 'R04' or '^cos2phi_vs_QT'. The figures are written
to the output directory (default: plots/) as <object>.<format>, e.g.
cos2phi_vs_QT_R04.pdf.

Requires Python 3, numpy, matplotlib and the YODA 2 Python bindings (the files
are in YODA 2 format, which YODA 1.x cannot read).
"""

import argparse
import os
import re
import sys

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

import yoda  # noqa: E402

ANALYSIS = "/CMS_2026_UPC_DIJETS/"

# (directory, legend label, colour), in drawing order
PREDICTIONS = [
    ("lops", "Sherpa LO+PS", "#2a78d6"),
    ("nlops", "Sherpa NLO+PS", "#1baf7a"),
]

# (file, legend label, patch style for a colour), drawn in this order
BANDS = [
    ("scale", "scale unc.", lambda c: dict(facecolor=c, edgecolor="none", alpha=0.18)),
    ("gpdf", r"$\gamma$ PDF unc.", lambda c: dict(facecolor=c, edgecolor="none", alpha=0.45)),
    ("npdf", "nPDF unc.", lambda c: dict(facecolor="none", edgecolor=c, hatch="////", alpha=0.7, linewidth=0)),
]

# observable: (x label, y label, log y)
OBSERVABLES = {
    "cos2phi_vs_QT": (r"$Q_\mathrm{T}$ [GeV]", r"$\langle\cos 2\phi\rangle$", False),
    "cos4phi_vs_QT": (r"$Q_\mathrm{T}$ [GeV]", r"$\langle\cos 4\phi\rangle$", False),
    "QT": (r"$Q_\mathrm{T}$ [GeV]", r"$\mathrm{d}\sigma/\mathrm{d}Q_\mathrm{T}$ [$\mu$b/GeV]", True),
    "PT": (r"$P_\mathrm{T}$ [GeV]", r"$\mathrm{d}\sigma/\mathrm{d}P_\mathrm{T}$ [$\mu$b/GeV]", True),
    "mjj": (r"$m_{jj}$ [GeV]", r"$\mathrm{d}\sigma/\mathrm{d}m_{jj}$ [$\mu$b/GeV]", True),
    "yjj": (r"$y_{jj}$", r"$\mathrm{d}\sigma/\mathrm{d}y_{jj}$ [$\mu$b]", False),
    "cos2phi": (r"$\cos 2\phi$", r"$\mathrm{d}\sigma/\mathrm{d}\cos 2\phi$ [$\mu$b]", False),
    "cos4phi": (r"$\cos 4\phi$", r"$\mathrm{d}\sigma/\mathrm{d}\cos 4\phi$ [$\mu$b]", False),
}
RADII = {"R02": "0.2", "R04": "0.4", "R06": "0.6"}

COLLISION = r"Pb+Pb, $\sqrt{s_\mathrm{NN}} = 5.02$ TeV, 0nXn"
SELECTION = (r"Jets with $|\eta| < 3$: $p_\mathrm{T,1} > 30$ GeV, $p_\mathrm{T,2} > 20$ GeV, "
             r"none other with $p_\mathrm{T} \geq 20$ GeV; $P_\mathrm{T} > Q_\mathrm{T}$, "
             r"$Q_\mathrm{T} < 40$ GeV")

INK, MUTED = "#0b0b0b", "#52514e"
HEADROOM = 0.38  # fraction of the y axis kept free above the curves for the legend


def read(path):
    """{object name: (edges, y, (err-, err+))} for the CMS_2026 objects of a file."""
    out = {}
    for p, ao in yoda.read(path, patterns=["^" + re.escape(ANALYSIS)]).items():
        s = ao if ao.type().startswith("Scatter") else ao.mkScatter()
        pts = s.points()
        lo = np.array([pt.xMin() for pt in pts])
        hi = np.array([pt.xMax() for pt in pts])
        if not np.allclose(lo[1:], hi[:-1]):
            sys.exit(f"{path}: {p} has non-contiguous bins")
        y = np.array([pt.y() for pt in pts], dtype=float)
        err = np.array([pt.yErrs() for pt in pts], dtype=float).T
        out[p[len(ANALYSIS):]] = (np.append(lo, hi[-1]), y, err)
    return out


def load(indir):
    """{prediction dir: {file: objects}}, the band files that exist."""
    preds = {}
    for d, _, _ in PREDICTIONS:
        nominal = os.path.join(indir, d, "nominal.yoda.gz")
        if not os.path.exists(nominal):
            sys.exit(f"no {nominal}")
        files = {"nominal": read(nominal)}
        for b, _, _ in BANDS:
            f = os.path.join(indir, d, f"{b}.yoda.gz")
            if os.path.exists(f):
                files[b] = read(f)
            elif not (d == "lops" and b == "gpdf"):  # LO+PS has no photon-PDF band
                print(f"WARNING: no {f}, band left out")
        preds[d] = files
    return preds


def extend(a):
    """Per-bin values padded to the bin edges, for step='post' fills."""
    return np.append(a, a[-1])


def plot(name, preds, outdir, formats):
    obs, radius = name.rsplit("_", 1)
    xlabel, ylabel, logy = OBSERVABLES[obs]
    plt.rcParams.update({
        "font.size": 9, "axes.linewidth": 0.6, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
        "xtick.direction": "in", "ytick.direction": "in", "xtick.top": True, "ytick.right": True,
        "xtick.minor.visible": True, "ytick.minor.visible": True, "xtick.color": MUTED, "ytick.color": MUTED,
        "xtick.labelcolor": INK, "ytick.labelcolor": INK, "hatch.linewidth": 0.6, "legend.frameon": False,
    })
    fig, ax = plt.subplots(figsize=(4.6, 3.9))
    fig.subplots_adjust(left=0.17, right=0.96, bottom=0.17, top=0.9)

    drawn, values = [], []
    for k, (d, label, colour) in enumerate(PREDICTIONS):
        files = preds[d]
        if name not in files["nominal"]:
            continue
        edges, y, stat = files["nominal"][name]
        for b, _, style in BANDS:
            if b not in files or name not in files[b]:
                continue
            bedges, by, berr = files[b][name]
            if not np.allclose(bedges, edges):
                sys.exit(f"{d}/{b}.yoda.gz: {name} has a different binning from the nominal")
            lo, hi = by - berr[0], by + berr[1]
            ax.fill_between(edges, extend(lo), extend(hi), step="post", zorder=1 + k, **style(colour))
            values += [lo, hi]
        ax.stairs(y, edges, baseline=None, color=colour, linewidth=1.2, zorder=10 + k)
        # MC errors as bars, offset within the bin so the predictions do not overlap
        centres = 0.5 * (edges[1:] + edges[:-1])
        offset = (k - 0.5 * (len(PREDICTIONS) - 1)) * 0.18 * np.diff(edges)
        ax.errorbar(centres + offset, y, yerr=stat, fmt="none", ecolor=colour, elinewidth=0.8, capsize=0,
                    zorder=10 + k)
        values += [y - stat[0], y + stat[1]]
        drawn.append((label, colour))
    if not drawn:
        return []

    ax.set_xlim(edges[0], edges[-1])
    v = np.concatenate(values)
    v = v[np.isfinite(v)]
    if logy:
        ax.set_yscale("log", nonpositive="clip")
        v = v[v > 0]
        lo, hi = np.log10(v.min()), np.log10(v.max())
        ax.set_ylim(10 ** (lo - 0.05 * (hi - lo)), 10 ** (hi + HEADROOM / (1 - HEADROOM) * (hi - lo)))
    else:
        lo, hi = min(v.min(), 0.0), v.max()
        ax.set_ylim(lo - 0.05 * (hi - lo), hi + HEADROOM / (1 - HEADROOM) * (hi - lo))
        ax.axhline(0.0, color=MUTED, linewidth=0.5, zorder=0)
    ax.set_xlabel(xlabel, loc="right")
    ax.set_ylabel(ylabel, loc="top")
    ax.set_title(rf"anti-$k_\mathrm{{T}}$, $R = {RADII[radius]}$", loc="left", fontsize=9, color=INK)
    ax.set_title(COLLISION, loc="right", fontsize=8, color=MUTED)

    # predictions by colour (line with an MC error bar), band types by fill style
    handles = [Line2D([], [], color=c, linewidth=1.2, marker="|", markersize=7, markeredgewidth=0.8, label=l)
               for l, c in drawn]
    shown = {b for d, _, _ in PREDICTIONS for b in preds[d] if b != "nominal" and name in preds[d][b]}
    handles += [Patch(label=l, **style(MUTED)) for b, l, style in BANDS if b in shown]
    leg = ax.legend(handles=handles, loc="upper left", fontsize=7.5, ncol=2, columnspacing=1.2,
                    handlelength=1.8, borderaxespad=0.6)
    leg.set_zorder(20)
    fig.text(0.02, 0.015, SELECTION, ha="left", va="bottom", fontsize=6.5, color=MUTED)

    written = []
    for fmt in formats:
        out = os.path.join(outdir, f"{name}.{fmt}")
        fig.savefig(out, dpi=200)
        written.append(out)
    plt.close(fig)
    return written


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
    ap.add_argument("-i", "--input", default=here, help="directory with lops/ and nlops/ (default: %(default)s)")
    ap.add_argument("-o", "--output", default="plots", help="output directory (default: %(default)s)")
    ap.add_argument("--format", nargs="+", default=["pdf"], help="file formats (default: pdf)")
    ap.add_argument("--match", default="", help="regex on the object names, e.g. R04")
    args = ap.parse_args()

    preds = load(args.input)
    names = sorted({n for files in preds.values() for n in files["nominal"]})
    known = [n for n in names if n.rsplit("_", 1)[0] in OBSERVABLES and n.rsplit("_", 1)[-1] in RADII]
    for n in sorted(set(names) - set(known)):
        print(f"WARNING: {n}: no axis labels for it, skipped")
    selected = [n for n in known if re.search(args.match, n)]
    if not selected:
        sys.exit(f"no objects match {args.match!r}; there are {', '.join(known)}")
    os.makedirs(args.output, exist_ok=True)
    count = 0
    for n in selected:
        count += len(plot(n, preds, args.output, args.format))
    print(f"Wrote {count} files to {args.output}/")


if __name__ == "__main__":
    main()
