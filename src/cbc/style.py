"""Figure style. Palette = validated reference categorical palette (light mode).

Colour is assigned by *role*, not by rank: SCF variants are always blue,
RFF orange, gradient boosting aqua, the linear baseline neutral gray,
the MLP violet and the RBF SVM yellow; random triangle codes (v4) are magenta, TabPFN green. Anything
else is gray with a distinct marker/linestyle and a direct label.
"""

from __future__ import annotations

import matplotlib as mpl

INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN, VIOLET, RED = (
    "#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647")
GRAY = "#9a9a9a"
SEQ = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
DIV_NEG, DIV_MID, DIV_POS = "#ec4647", "#efefef", "#257de0"
PAPER = "#ffffff"


def tint(color: str, amount: float = 0.88) -> str:
    """Mix a role colour with white, for pale fills behind marks.

    Fills derived this way keep the hue of a palette colour that was checked for colour-vision deficiency,
    so a figure needs no hand-picked pastels.
    """
    r, g, b = mpl.colors.to_rgb(color)
    return mpl.colors.to_hex((r + (1 - r) * amount, g + (1 - g) * amount, b + (1 - b) * amount))

METHOD_COLOR = {
    "scf_l2": BLUE, "scf_l1": BLUE, "scf_raw_l2": BLUE, "scf_local_l2": BLUE,
    "rff_l2": ORANGE, "hgb": AQUA, "linear_l2": GRAY, "linear_l1": GRAY,
    "kmeans_l2": GRAY, "knn": GRAY, "rf": GRAY,
    "scf_svm": BLUE, "svm_rbf": YELLOW, "mlp": VIOLET,
    # v4: random triangle codes get their own role colour; the Nystrom control is a kernel method like RFF
    "rsc_l2": MAGENTA, "rsc_local_l2": MAGENTA, "nystrom_l2": ORANGE,
    "kmtri_l2": BLUE, "linear_pca_l2": GRAY,
    "catboost": AQUA, "realmlp": VIOLET, "tabm": VIOLET, "tabpfn": GREEN, "tabicl": GREEN,
    # v6: RTC / LTC under other column scalings (controls, not in the main ranking)
    "rsc_l2_std": MAGENTA, "rsc_l2_fro": MAGENTA, "kmtri_l2_std": BLUE, "kmtri_l2_fro": BLUE,
}
METHOD_MARKER = {
    "scf_l2": "o", "scf_l1": "o", "scf_raw_l2": "D", "scf_local_l2": "D",
    "rff_l2": "s", "hgb": "^", "linear_l2": "x", "linear_l1": "x",
    "kmeans_l2": "v", "knn": "P", "rf": "*",
    "scf_svm": "p", "svm_rbf": "h", "mlp": "X",
    "rsc_l2": "o", "rsc_local_l2": "D", "nystrom_l2": "d",
    "kmtri_l2": "s", "linear_pca_l2": "1",
    "catboost": "v", "realmlp": "P", "tabm": "<", "tabpfn": "*", "tabicl": "8",
    "rsc_l2_std": "^", "rsc_l2_fro": "v", "kmtri_l2_std": "^", "kmtri_l2_fro": "v",
}

FAMILY_GROUP = {
    "kmeans": "centroid", "bisecting": "centroid", "rp-kmeans": "centroid",
    "kmeans-tri": "graded", "gmm": "graded",
    "ward": "hierarchical", "birch": "hierarchical",
    "spectral": "graph/density", "hdbscan": "graph/density",
    "raw": "raw / gated", "gated": "raw / gated",
    "random-voronoi": "random", "random-voronoi-tri": "random", "random-trees": "random",
    "consensus": "combined", "crossed": "combined",
}
GROUP_COLOR = {"centroid": BLUE, "graded": ORANGE, "hierarchical": AQUA, "graph/density": VIOLET,
               "raw / gated": GRAY, "random": YELLOW, "combined": MAGENTA}
DOMAIN_ORDER = [("science", "classification"), ("science", "regression"), ("business", None)]


def diverging_cmap():
    return mpl.colors.LinearSegmentedColormap.from_list("cbc_div", [DIV_NEG, DIV_MID, DIV_POS])


def sequential_cmap():
    return mpl.colors.LinearSegmentedColormap.from_list("cbc_seq", ["#ffffff"] + SEQ)


def apply():
    mpl.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"],
        "font.size": 8.5, "axes.titlesize": 9, "axes.labelsize": 8.5,
        "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "legend.fontsize": 7.5,
        "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
        "text.color": INK, "axes.titlecolor": INK, "axes.titleweight": "bold",
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
        "axes.spines.top": False, "axes.spines.right": False,
        "lines.linewidth": 2.0, "lines.markersize": 5,
        "legend.frameon": False, "figure.dpi": 150, "savefig.dpi": 220,
        "savefig.bbox": "tight", "savefig.pad_inches": 0.03, "pdf.fonttype": 42,
    })
