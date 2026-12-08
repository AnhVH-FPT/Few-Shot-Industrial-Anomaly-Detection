"""Schematic figure of the manuscript: the workflow of the study (Fig. 2).

    python scripts/paper/paper_diagrams.py      # draws both diagrams alone (paper_assets.py calls them as well)

The diagrams contain no result numbers. Design constants (K values, support sets, nominal levels, transfers, size of the
source pools) are read from configs/data/fewshot_protocol.yaml and outputs/results/threshold_study/; dates and verdicts are
read from study_plan/frozen_plans.json and the result files. Photographs are support images (normal training images) of
VisA stored by scripts/paper/paper_qualitative.py; no test image is used.
"""
from __future__ import annotations


import _bootstrap  # noqa: F401
import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import yaml  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

from fsiad.utils.atomic_io import read_json  # noqa: E402
from fsiad.utils.paths import PROJECT_ROOT, RESULTS # noqa: E402

INK, MUTED, GRID = "#1f2328", "#59636e", "#dfe3e8"
BLUE, GREEN, PINK, VIOLET = "#1f66bd", "#0e7f57", "#d0457f", "#7a4fd0"
FILL_DET, FILL_SUP, FILL_RAW, FILL_NORM, FILL_OUT = "#eef3fa", "#eaf5f0", "#fbeef3", "#f1ecfb", "#f4f4f4"
DSN = {"mvtec_ad": "MVTec AD", "visa": "VisA", "mpdd": "MPDD", "mvtec_ad_2": "MVTec AD 2"}


# --------------------------------------------------------------------------------------------------------- helpers
class Canvas:
    """A figure whose axes use millimetres, so that boxes and text can be placed at print size."""

    def __init__(self, w_mm: float, h_mm: float):
        self.fig = plt.figure(figsize=(w_mm / 25.4, h_mm / 25.4))
        self.ax = self.fig.add_axes([0, 0, 1, 1])
        self.ax.set(xlim=(0, w_mm), ylim=(0, h_mm))
        self.ax.axis("off")

    def box(self, x, y, w, h, text="", ec=MUTED, fc="white", lw=0.8, ls="-", fs=8, weight="normal", ha="center", pad=1.6, z=2):
        self.ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=1.2", ec=ec, fc=fc, lw=lw, ls=ls, zorder=z))
        if text:
            tx = x + w / 2 if ha == "center" else x + pad
            self.ax.text(tx, y + h / 2, text, ha=ha, va="center", fontsize=fs, fontweight=weight, linespacing=1.3, zorder=z + 1)

    def text(self, x, y, s, **kw):
        kw.setdefault("fontsize", 8)
        kw.setdefault("va", "center")
        self.ax.text(x, y, s, **kw)

    def arrow(self, x0, y0, x1, y1, ls="-", color=INK, lw=0.8, rad=0.0):
        self.ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=7, lw=lw, color=color, ls=ls, shrinkA=0, shrinkB=0,
                                          connectionstyle=f"arc3,rad={rad}", zorder=4))

    def line(self, xs, ys, color=INK, lw=0.8, ls="-"):
        self.ax.plot(xs, ys, color=color, lw=lw, ls=ls, solid_capstyle="butt", zorder=4)

    def thumb(self, path, x, y, w, ratio=0.78):
        im = cv2.cvtColor(cv2.imread(str(PROJECT_ROOT / path)), cv2.COLOR_BGR2RGB)
        h = w * ratio
        hh, ww = im.shape[:2]
        if ww / hh > w / h:
            c = int(hh * w / h)
            im = im[:, (ww - c) // 2:(ww - c) // 2 + c]
        else:
            c = int(ww * h / w)
            im = im[(hh - c) // 2:(hh - c) // 2 + c]
        self.ax.imshow(im, extent=(x, x + w, y, y + h), aspect="auto", zorder=3, interpolation="antialiased")
        return h

    def letter(self, x, y, s):
        self.ax.text(x, y, s, fontsize=9, fontweight="bold", va="top", ha="left")


def _settings() -> dict:
    proto = yaml.safe_load((PROJECT_ROOT / "configs" / "data" / "fewshot_protocol.yaml").read_text(encoding="utf-8"))
    summ = read_json(RESULTS / "threshold_study" / "summary.json")
    st = summ["settings"]
    d = RESULTS / "threshold_study" / "units" / "anomalydino_vitb14_agnostic" / "mvtec_ad" / "k2" / "seed42"
    n_val = len(read_json(next(iter(sorted(d.glob("*.json")))))["val"])
    h6 = read_json(RESULTS / "h6" / "h6_results.json")
    return {"shots_all": proto["shots"], "shots_rules": st["shots"], "n_sets": len(st["seeds"]), "alphas": st["alphas"],
            "transfers": [tuple(t) for t in st["transfers"]], "n_val": n_val, "n_det": len(summ["aggregate"]), "h6_supported": h6["supported"]}


def _pct(alphas) -> str:
    p = [f"{100 * a:.0f}" for a in alphas]
    return ", ".join(p[:-1]) + f" and {p[-1]}%"


def _ks(ks) -> str:
    return ", ".join(str(k) for k in ks)


# -------------------------------------------------------------------------------------------------------- workflow
def workflow(cases: dict):
    """Fig. 2: from the K supports to an alarm threshold and its use (a), and how the thresholds are evaluated (b)."""
    s = _settings()
    W, H = 174.0, 104.0
    c = Canvas(W, H)
    cs = {z["category"]: z for z in cases["cases"]}

    # ---- panel a: two lanes (new product, source products), the rule groups and the threshold in use
    c.letter(0.3, H - 0.5, "a")
    c.text(4.0, 100.6, "New product", fontweight="bold")
    c.text(4.0, 96.6, "$K$ normal images (supports)")
    for i, p in enumerate(cs["pcb1"]["supports"][:4]):
        c.thumb(p, 4.0 + (i % 2) * 14.2, 82.6 - (i // 2) * 11.0, 13.4)
    c.text(4.0, 61.6, "Source products", fontweight="bold")
    c.text(4.0, 57.8, "the other dataset")
    for i, p in enumerate([cs["candle"]["supports"][0], cs["cashew"]["supports"][0]]):
        c.thumb(p, 4.0 + i * 14.2, 44.6, 13.4)

    # detector and scores
    c.box(36, 72, 29, 23, "Frozen detector,\nno training:\nfitted on $K-1$\nsupports, it scores\nthe one left out", fc=FILL_DET)
    c.box(36, 44, 29, 21, f"Same detector for\neach source product;\nit scores {s['n_val']} further\nnormal images", fc=FILL_DET)
    c.arrow(32.0, 83.5, 36, 83.5), c.arrow(32.0, 54.5, 36, 54.5)
    c.box(69, 72, 28, 23, "$K$ reference scores\n$r_1,\\dots,r_K$ of the\nnew product give\nlocation $\\ell$ and\nscale $c$")
    c.box(69, 44, 28, 21, "Scores of all sources\npooled, raw or\nnormalized; their\n$(1-\\alpha)$ quantile $q_\\alpha$")
    c.arrow(65, 83.5, 69, 83.5), c.arrow(65, 54.5, 69, 54.5)

    # nine rules in three groups
    gx, gw = 102, 38
    c.box(gx - 1.5, 42.5, gw + 3, 56, ec=GRID, fc="white", lw=0.6, z=1)
    c.text(gx + gw / 2, 96.2, "Nine threshold rules", ha="center", fontweight="bold")
    c.box(gx, 77, gw, 16.5, ec=GREEN, fc=FILL_SUP, lw=1.0)
    c.text(gx + 1.6, 89.8, "From the supports only", fontweight="bold")
    c.text(gx + 1.6, 82.6, "1 Maximum\n2 Normal quantile\n3 $t$ limit", linespacing=1.25)
    c.box(gx, 66.5, gw, 8.5, ec=PINK, fc=FILL_RAW, lw=1.0, ls="--")
    c.text(gx + 1.6, 70.75, "4 Raw score  ($\\tau=q_\\alpha$)")
    c.box(gx, 44, gw, 20.5, ec=VIOLET, fc=FILL_NORM, lw=1.0)
    c.text(gx + 1.6, 60.8, "Normalized: $\\tau=\\ell+c\\,q_\\alpha$", fontweight="bold")
    c.text(gx + 1.6, 51.0, "5 Centered\n6 Ratio\n7 Mean/SD", linespacing=1.25)
    c.text(gx + 17.0, 52.95, "8 Median/MAD\n9 Median/IQR", linespacing=1.25)
    c.arrow(97, 83.5, gx, 83.5)
    c.line([97, 99.5], [54.5, 54.5]), c.line([99.5, 99.5], [52, 70.75])
    c.arrow(99.5, 70.75, gx, 70.75), c.arrow(99.5, 52, gx, 52)

    # threshold and its use
    tx = 145.5
    xm = tx + (W - tx - 1.0) / 2
    c.box(tx, 88, W - tx - 1.0, 9.5, "Nominal level $\\alpha$:\nacceptable FAR", fc="white")
    c.box(tx, 74.5, W - tx - 1.0, 9, "Alarm threshold $\\tau$", ec=INK, fc=FILL_OUT, lw=1.0, weight="bold")
    c.arrow(xm, 88, xm, 83.5)
    for y in (85.25, 70.75, 54.25):
        c.line([gx + gw, 142.8], [y, y])
    c.line([142.8, 142.8], [54.25, 85.25])
    c.arrow(142.8, 79.0, tx, 79.0)
    c.box(tx, 42.5, W - tx - 1.0, 27.5, "In operation:\nalarm if $s(x;S)>\\tau$\n\nnormal part with\nalarm: false alarm\n(FAR)\ndefect without\nalarm: miss", fc="white", lw=1.0)
    c.arrow(xm, 74.5, xm, 70)

    # ---- panel b: evaluation
    c.line([1.5, W - 1.5], [39.6, 39.6], color=GRID, lw=0.8)
    c.letter(0.3, 38.6, "b")
    # transfer graph
    c.text(4.0, 35.0, f"{len(s['transfers'])} transfers, source → target", fontweight="bold")
    srcs = sorted({a for a, _ in s["transfers"]}, key=list(DSN).index)
    tgts = sorted({b for _, b in s["transfers"]}, key=list(DSN).index)
    ys = {d: 26.5 - 9.0 * i for i, d in enumerate(srcs)}
    yt = {d: 29.0 - 6.6 * i for i, d in enumerate(tgts)}
    for d, y in ys.items():
        c.box(4.0, y - 2.6, 17, 5.2, DSN[d], fc=FILL_DET)
    for d, y in yt.items():
        c.box(33.5, y - 2.6, 19, 5.2, DSN[d], fc="white")
    for a, b in s["transfers"]:
        c.arrow(21.0, ys[a], 33.5, yt[b], lw=0.6)

    c.box(57, 7, 31, 26.5, "For every target\nproduct $p$: realized\n$\\mathrm{FAR}_p$ on its normal\ntest images, detection\nrate on its defective\ntest images", fc="white")
    c.arrow(53.5, 20.25, 57, 20.25)
    c.box(92, 7, 33, 26.5, "Errors over the $P$\nproducts of a target:\n$E_{\\mathrm{mean}}=|\\overline{\\mathrm{FAR}}-\\alpha|$\n"
          "$E_{\\mathrm{prod}}=\\overline{|\\mathrm{FAR}_p-\\alpha|}$\n(percentage points)", fc=FILL_OUT)
    c.arrow(88, 20.25, 92, 20.25)
    c.box(129, 7, W - 130, 26.5, f"Pairs of $K$ and support set\n($K$ = {_ks(s['shots_rules'])}; {s['n_sets']} sets):\nWilcoxon signed-rank\ntest, Holm correction,\n"
          f"for {s['n_det']} detectors and\n$\\alpha$ = {_pct(s['alphas'])}", fc="white")
    c.arrow(125, 20.25, 129, 20.25)
    c.text(4.0, 2.6, f"Confirmatory test, fixed in advance: AnomalyDINO, Median/IQR against raw scores, target MVTec AD 2, $K$ = {_ks(s['shots_all'])}",
           ha="left", style="italic")
    return c.fig


if __name__ == "__main__":
    import paper_assets as pa
    pa.style()
    cases = read_json(RESULTS / "paper_qualitative" / "cases.json")
    pa.save(workflow(cases), 2)
