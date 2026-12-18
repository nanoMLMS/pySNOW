#!/usr/bin/env python3
"""Generate a structural, chemical, and shape ID card for bimetallic nanoparticles."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.gridspec import GridSpec
from matplotlib.patches import Rectangle
from matplotlib.ticker import MultipleLocator, NullFormatter
from snow.descriptors import cna
from snow.descriptors.coordination import agcn_calculator, coordination_number
from snow.descriptors.distributions import com_rdf_calculator, pddf_calculator
from snow.descriptors.surface_lae import surface_lae
from snow.descriptors.shape_descriptors import (
  aspect_ratio,
  gyr_desc,
  gyr_rad,
)
from snow.io.xyz import read_xyz

# TEMPORARY CUSTOM FUNCTION; TO BE IMPLEMENTED IN PYSNOW ORGANICALLY
from snow.misc.sagcn import nanoalloy_agcn_calculator

try:
  from snow.descriptors.shape import eccentricity
except ImportError:
  try:
    from snow.descriptors.shape_descriptors import eccentricity
  except ImportError:
    eccentricity = None

try:
  from snow.descriptors.shape_descriptors import branch_factor
except ImportError:
  branch_factor = None


# --- Default Layout & Rendering Constants ---
SNAPSHOT_WIDTH = 0.34
SNAPSHOT_HEIGHT = 0.44
PDDF_SNAPSHOT_CENTER_X, PDDF_SNAPSHOT_CENTER_Y = 0.81, 0.76
AGCN_SNAPSHOT_CENTER_X, AGCN_SNAPSHOT_CENTER_Y = 0.81, 0.76

CNAP_NUMBER_X = 0.015
CNAP_TEXT_X = 0.080
CNAP_NATOMS_X = 0.985

AGCN_MIN, AGCN_MAX, AGCN_BIN_WIDTH = 1.0, 12.0, 0.25
SURFACE_LAE_CLASSIFICATION_CODES = {
    "shell": 0,
    "isolated": 1,
    "pure": 2,
    "mixed": 3,
    "NA": -1,
}

FIGURE_WIDTH_CM, FIGURE_HEIGHT_CM = 24.0, 15.0
SNAPSHOT_3D_ELEV = 22.0
SNAPSHOT_3D_AZIM = 35.0
SNAPSHOT_3D_U, SNAPSHOT_3D_V = 14, 8
SNAPSHOT_3D_ATOM_RADIUS_FACTOR = 0.070

EDGE_COLOR = "#303030"
TEXT_COLOR = "#222222"
LIGHT_GREY = "#CFCFCF"
VERY_LIGHT_GREY = "#E8E8E8"
PAIR_AA_COLOR = "#D95F02"
PAIR_AB_COLOR = "#2B8CBE"
PAIR_BB_COLOR = "#7570B3"
OTHER_SPECIES_COLOR = "#66A61E"
TOTAL_LINE_COLOR = "#111111"


def parse_args() -> argparse.Namespace:
  parser = argparse.ArgumentParser(
      description=(
          "Compute structural descriptors and render a publication-style ID card"
          " for a nanoparticle .xyz structure."
      ),
      formatter_class=argparse.ArgumentDefaultsHelpFormatter,
  )
  parser.add_argument(
      "-i",
      "--input",
      type=Path,
      default=Path("au52rh19_qe_mp_d3.xyz"),
      help="Path to the input .xyz coordinate file.",
  )
  parser.add_argument(
      "-o",
      "--output-dir",
      type=Path,
      default=Path("."),
      help="Directory where the output PDF image will be saved.",
  )
  parser.add_argument(
      "--cutoff",
      type=float,
      default=3.3,
      help="Neighbor cutoff radius in Angstroms.",
  )
  parser.add_argument(
      "--d-bulk",
      type=float,
      default=None,
      help="Bulk reference bond distance in Angstroms for strained aGCN.",
  )
  parser.add_argument(
      "--elements-d-bulk",
      type=str,
      default=None,
      help="per element dbulk",
  )
  parser.add_argument(
      "--cn-surf-thr",
      type=int,
      default=11,
      help=(
          "Atoms with coordination number strictly below this value count as"
          " surface atoms."
      ),
  )
  parser.add_argument(
      "--bin-width",
      type=float,
      default=0.12,
      help=(
          "Histogram bin width in Angstroms for PDDF and COM radial"
          " distribution."
      ),
  )
  parser.add_argument(
      "--elem-a",
      type=str,
      default="Au",
      help="Chemical symbol of primary species A.",
  )
  parser.add_argument(
      "--elem-b",
      type=str,
      default="Rh",
      help="Chemical symbol of secondary species B.",
  )
  parser.add_argument(
      "--color-a",
      type=str,
      default="#FFA500",
      help="Color for species A in snapshots and distributions.",
  )
  parser.add_argument(
      "--color-b",
      type=str,
      default="#1E90FF",
      help="Color for species B in snapshots and distributions.",
  )
  parser.add_argument(
      "--dpi",
      type=int,
      default=300,
      help="Rasterization DPI used for embedded 3D elements in PDF export.",
  )

  args = parser.parse_args()
  if args.d_bulk and args.elements_d_bulk:
    print("Pass either d_bulk or elements_d_bulk")

  return args


def configure_matplotlib(dpi: int) -> None:
  plt.rcParams.update({
      "font.family": "sans-serif",
      "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
      "mathtext.fontset": "dejavusans",
      "font.size": 8.8,
      "axes.labelsize": 8.8,
      "axes.titlesize": 9.2,
      "xtick.labelsize": 7.5,
      "ytick.labelsize": 7.5,
      "legend.fontsize": 7.0,
      "axes.linewidth": 0.85,
      "axes.labelcolor": TEXT_COLOR,
      "axes.edgecolor": EDGE_COLOR,
      "xtick.direction": "out",
      "ytick.direction": "out",
      "xtick.major.size": 3.2,
      "ytick.major.size": 3.2,
      "xtick.minor.size": 1.8,
      "ytick.minor.size": 1.8,
      "xtick.major.width": 0.80,
      "ytick.major.width": 0.80,
      "xtick.minor.width": 0.60,
      "xtick.minor.width": 0.60,
      "xtick.color": EDGE_COLOR,
      "ytick.color": EDGE_COLOR,
      "lines.linewidth": 1.2,
      "figure.facecolor": "white",
      "savefig.dpi": dpi,
      "savefig.bbox": "tight",
      "savefig.pad_inches": 0.05,
      "savefig.facecolor": "white",
      "pdf.fonttype": 42,
  })


# --- Helper Functions ---
def count_cna_patterns(cna_atom):
  pattern_counter = Counter()
  for sigs, counts in cna_atom:
    expanded = []
    for sig, cnt in zip(sigs, counts):
      signature = tuple(int(x) for x in sig)
      expanded.extend([signature] * int(cnt))
    pattern_counter[tuple(sorted(expanded))] += 1
  return len(cna_atom), len(pattern_counter), pattern_counter


def format_pattern_lines(pattern, max_chars_per_line=26):
  sig_counts = Counter(pattern)
  parts = [
      f"{n}x[{int(r)},{int(s)},{int(t)}]"
      for (r, s, t), n in sorted(sig_counts.items())
  ]
  lines, current_line = [], ""
  for part in parts:
    candidate = part if not current_line else f"{current_line}, {part}"
    if len(candidate) <= max_chars_per_line:
      current_line = candidate
    else:
      if current_line:
        lines.append(current_line)
      current_line = part
  if current_line:
    lines.append(current_line)
  return "\n".join(lines)


def padded_ylim(values, pad=1.22, fallback=1.0):
  values = np.asarray(values, dtype=float)
  if values.size == 0:
    return fallback
  vmax = np.nanmax(values)
  return vmax * pad if (np.isfinite(vmax) and vmax > 0) else fallback


def clean_axis(ax):
  ax.spines["top"].set_visible(False)
  ax.spines["right"].set_visible(False)
  ax.tick_params(
      axis="both", which="major", direction="out", length=3.2, width=0.80, pad=2.5
  )
  ax.tick_params(
      axis="both", which="minor", direction="out", length=1.8, width=0.60
  )
  ax.grid(False)


def add_panel_label(ax, label, x=-0.14, y=1.05):
  ax.text(
      x,
      y,
      label,
      transform=ax.transAxes,
      fontsize=10.5,
      fontweight="bold",
      ha="left",
      va="bottom",
      clip_on=False,
  )


def draw_shape_table(ax, shape_rows):
  ax.set_xlim(0, 1)
  ax.set_ylim(0, 1)
  ax.axis("off")
  row_height = 1.0 / len(shape_rows)
  for i, (label, value) in enumerate(shape_rows):
    y_bottom = 1.0 - (i + 1) * row_height
    facecolor = "0.975" if i % 2 == 0 else "1.0"
    rect = Rectangle(
        (0.0, y_bottom),
        1.0,
        row_height,
        transform=ax.transAxes,
        facecolor=facecolor,
        edgecolor=LIGHT_GREY,
        linewidth=0.75,
        clip_on=False,
    )
    ax.add_patch(rect)
    y_center = y_bottom + 0.50 * row_height
    ax.text(
        0.50,
        y_center + 0.16 * row_height,
        label,
        transform=ax.transAxes,
        ha="center",
        va="center",
        fontsize=8.2,
        color="0.32",
    )
    ax.text(
        0.50,
        y_center - 0.16 * row_height,
        value,
        transform=ax.transAxes,
        ha="center",
        va="center",
        fontsize=9.2,
        fontweight="semibold",
        color=TEXT_COLOR,
    )


def _draw_atom_3d(ax, x, y, z, color, radius):
  u = np.linspace(0.0, 2.0 * np.pi, SNAPSHOT_3D_U)
  v = np.linspace(0.0, np.pi, SNAPSHOT_3D_V)
  uu, vv = np.meshgrid(u, v)
  xs = x + radius * np.cos(uu) * np.sin(vv)
  ys = y + radius * np.sin(uu) * np.sin(vv)
  zs = z + radius * np.cos(vv)
  ax.plot_surface(
      xs,
      ys,
      zs,
      color=color,
      linewidth=0.0,
      antialiased=False,
      shade=True,
      alpha=1.0,
  )


def add_3d_snapshot(ax, coords, colors, center_x, center_y, width, height):
  inset = ax.inset_axes(
      [center_x - width / 2.0, center_y - height / 2.0, width, height],
      projection="3d",
      zorder=6,
  )
  xyz = coords - coords.mean(axis=0)
  max_span = max(float(np.max(np.ptp(xyz, axis=0))), 1.0)
  radius = SNAPSHOT_3D_ATOM_RADIUS_FACTOR * max_span
  for (x, y, z), c in zip(xyz, colors):
    _draw_atom_3d(inset, x, y, z, color=c, radius=radius)
  half = 0.55 * max_span
  inset.set_xlim(-half, half)
  inset.set_ylim(-half, half)
  inset.set_zlim(-half, half)
  inset.view_init(elev=SNAPSHOT_3D_ELEV, azim=SNAPSHOT_3D_AZIM)
  inset.set_box_aspect((1, 1, 1))
  inset.set_axis_off()
  inset.grid(False)


def draw_cnap_panel(
    ax_cnap,
    fig,
    n_total: int,
    n_unique: int,
    n_singletons: int,
    n_12_555: int,
    pattern_counter: Counter,
    panel_label: str = "(e)",
    font_size: float = 6.2,
    line_spacing: float = 1.15,
):
  """Render CNAP panel using physical point measurements so rows never overlap."""
  ax_cnap.set_xlim(0, 1)
  ax_cnap.set_ylim(0, 1)
  ax_cnap.axis("off")
  add_panel_label(ax_cnap, panel_label, x=-0.12, y=1.05)

  summary_labels = [
      r"$\mathcal{N}_{\mathrm{CNAP}}$",
      r"$\mathcal{U}_{\mathrm{CNAP}}$",
      r"$\mathcal{S}_{\mathrm{CNAP}}$",
      r"$\mathcal{N}_{[12,(5,5,5)]}$",
  ]
  summary_values = [n_total, n_unique, n_singletons, n_12_555]
  for x, label, value in zip(
      [0.12, 0.37, 0.62, 0.87], summary_labels, summary_values
  ):
    ax_cnap.text(
        x,
        0.95,
        label,
        transform=ax_cnap.transAxes,
        fontsize=7.2,
        ha="center",
        va="center",
        color=TEXT_COLOR,
    )
    ax_cnap.text(
        x,
        0.85,
        f"{value}",
        transform=ax_cnap.transAxes,
        fontsize=8.2,
        fontweight="semibold",
        ha="center",
        va="center",
        color=TEXT_COLOR,
    )
  ax_cnap.plot(
      [0.01, 0.99],
      [0.78, 0.78],
      transform=ax_cnap.transAxes,
      color=LIGHT_GREY,
      linewidth=0.75,
  )

  if not pattern_counter:
    return

  fig.canvas.draw()
  bbox_in = ax_cnap.get_window_extent().transformed(
      fig.dpi_scale_trans.inverted()
  )
  panel_width_pt = bbox_in.width * 72.0
  panel_height_pt = bbox_in.height * 72.0

  text_col_fraction = CNAP_NATOMS_X - CNAP_TEXT_X - 0.06
  avail_width_pt = panel_width_pt * text_col_fraction
  char_width_pt = 0.60 * font_size
  max_chars = max(16, int(avail_width_pt / max(char_width_pt, 1.0)))

  table_top_ax = 0.66
  table_bottom_ax = 0.01
  avail_height_pt = (table_top_ax - table_bottom_ax) * panel_height_pt
  line_height_pt = font_size * line_spacing
  row_pad_pt = 3.5

  rows = []
  used_height_pt = 0.0
  for rank, (pattern, count) in enumerate(
      pattern_counter.most_common(12), start=1
  ):
    wrapped = format_pattern_lines(pattern, max_chars_per_line=max_chars)
    n_lines = wrapped.count("\n") + 1
    row_h_pt = n_lines * line_height_pt + row_pad_pt
    if rows and (used_height_pt + row_h_pt > avail_height_pt):
      break
    rows.append((rank, count, wrapped, row_h_pt))
    used_height_pt += row_h_pt

  n_shown = len(rows)
  header = (
      rf"$\mathrm{{CNAP}}$ (top {n_shown})"
      if n_unique > n_shown
      else r"$\mathrm{CNAP}$"
  )
  ax_cnap.text(
      CNAP_TEXT_X,
      0.725,
      header,
      transform=ax_cnap.transAxes,
      fontsize=7.0,
      fontweight="bold",
      ha="left",
      va="center",
      color="0.30",
  )
  ax_cnap.text(
      CNAP_NATOMS_X,
      0.725,
      r"$n_{\mathrm{atoms}}$",
      transform=ax_cnap.transAxes,
      fontsize=7.0,
      fontweight="bold",
      ha="right",
      va="center",
      color="0.30",
  )
  ax_cnap.plot(
      [0.01, 0.99],
      [0.68, 0.68],
      transform=ax_cnap.transAxes,
      color=VERY_LIGHT_GREY,
      linewidth=0.70,
  )

  cursor_y = table_top_ax
  for rank, count, wrapped, row_h_pt in rows:
    row_h_ax = row_h_pt / panel_height_pt
    y_bottom = cursor_y - row_h_ax
    y_center = cursor_y - 0.5 * row_h_ax

    if rank % 2 == 0:
      ax_cnap.add_patch(
          Rectangle(
              (0.01, y_bottom),
              0.98,
              row_h_ax,
              transform=ax_cnap.transAxes,
              facecolor="0.96",
              edgecolor="none",
              zorder=0,
          )
      )
    ax_cnap.text(
        CNAP_NUMBER_X,
        y_center,
        f"{rank}.",
        transform=ax_cnap.transAxes,
        fontsize=font_size,
        ha="left",
        va="center",
        color="0.45",
        zorder=2,
    )
    ax_cnap.text(
        CNAP_TEXT_X,
        y_center,
        wrapped,
        transform=ax_cnap.transAxes,
        fontsize=font_size,
        family="monospace",
        ha="left",
        va="center",
        multialignment="left",
        linespacing=line_spacing,
        color=TEXT_COLOR,
        zorder=2,
    )
    ax_cnap.text(
        CNAP_NATOMS_X,
        y_center,
        f"{count}",
        transform=ax_cnap.transAxes,
        fontsize=font_size,
        fontweight="semibold",
        ha="right",
        va="center",
        color=TEXT_COLOR,
        zorder=3,
    )
    cursor_y = y_bottom


def compute_pair_pddf(
    coords: np.ndarray,
    elements: list[str],
    elem_a: str,
    elem_b: str,
    bin_width: float,
):
  """Compute pairwise distance percentages split by A-A, A-B, and B-B pairs."""
  n_atoms = len(elements)
  if n_atoms < 2:
    return np.array([]), {}, 0.0

  diff = coords[:, None, :] - coords[None, :, :]
  dist_mat = np.linalg.norm(diff, axis=-1)
  iu, ju = np.triu_indices(n_atoms, k=1)
  pair_dists = dist_mat[iu, ju]
  el_arr = np.asarray(elements)
  el_i = el_arr[iu]
  el_j = el_arr[ju]

  max_dist = float(np.max(pair_dists)) if pair_dists.size > 0 else bin_width
  n_bins = max(1, int(np.ceil(max_dist / bin_width)))
  bin_edges = np.arange(0.0, (n_bins + 1) * bin_width, bin_width)
  bin_centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])

  mask_aa = (el_i == elem_a) & (el_j == elem_a)
  mask_bb = (el_i == elem_b) & (el_j == elem_b)
  mask_ab = ((el_i == elem_a) & (el_j == elem_b)) | (
      (el_i == elem_b) & (el_j == elem_a)
  )
  mask_known = mask_aa | mask_bb | mask_ab
  mask_other = ~mask_known

  total_pairs = max(len(pair_dists), 1)
  pair_groups = {
      f"{elem_a}-{elem_a}": (pair_dists[mask_aa], PAIR_AA_COLOR),
      f"{elem_a}-{elem_b}": (pair_dists[mask_ab], PAIR_AB_COLOR),
      f"{elem_b}-{elem_b}": (pair_dists[mask_bb], PAIR_BB_COLOR),
  }
  if np.any(mask_other):
    pair_groups["Other"] = (pair_dists[mask_other], OTHER_SPECIES_COLOR)

  pct_by_pair = {}
  for label, (dists, color) in pair_groups.items():
    counts, _ = np.histogram(dists, bins=bin_edges)
    pct_by_pair[label] = (100.0 * counts / total_pairs, color)

  return bin_centers, pct_by_pair, max_dist


def compute_stacked_agcn(
    agcns: np.ndarray,
    elements: list[str],
    elem_a: str,
    elem_b: str,
    color_a: str,
    color_b: str,
):
  """Compute per-species aGCN occurrence percentages on shared bins."""
  bin_edges = np.arange(AGCN_MIN, AGCN_MAX + AGCN_BIN_WIDTH, AGCN_BIN_WIDTH)
  bin_centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])
  if len(agcns) == 0:
    return bin_centers, [], np.zeros_like(bin_centers, dtype=float)

  el_arr = np.asarray(elements)
  ordered_species = [elem_a, elem_b]
  for sym in dict.fromkeys(elements):
    if sym not in ordered_species:
      ordered_species.append(sym)

  species_palette = {
      elem_a: color_a,
      elem_b: color_b,
  }

  total_atoms = float(len(agcns))
  series = []
  total_pct = np.zeros_like(bin_centers, dtype=float)
  for sym in ordered_species:
    mask = el_arr == sym
    if not np.any(mask):
      continue
    counts, _ = np.histogram(agcns[mask], bins=bin_edges)
    pct = 100.0 * counts.astype(float) / total_atoms
    color = species_palette.get(sym, OTHER_SPECIES_COLOR)
    series.append((sym, pct, color))
    total_pct += pct

  return bin_centers, series, total_pct


def plot_stacked_agcn_panel(
    ax,
    agcn_centers: np.ndarray,
    agcn_series: list[tuple[str, np.ndarray, str]],
    agcn_total_pct: np.ndarray,
    xlabel: str,
    panel_label: str,
    coords: np.ndarray | None = None,
    atom_chem_colors: list[str] | None = None,
    with_snapshot: bool = False,
):
  """Render a stacked-species aGCN histogram with an optional 3D snapshot."""
  if agcn_centers.size > 0 and agcn_series:
    bottom = np.zeros_like(agcn_centers, dtype=float)
    for sym, pct_vals, sp_color in agcn_series:
      ax.bar(
          agcn_centers,
          pct_vals,
          bottom=bottom,
          width=AGCN_BIN_WIDTH * 0.88,
          align="center",
          color=sp_color,
          edgecolor=EDGE_COLOR,
          linewidth=0.25,
          alpha=0.88,
          label=sym,
          zorder=2,
      )
      bottom = bottom + pct_vals
    ax.legend(
        loc="upper left",
        frameon=True,
        facecolor="white",
        framealpha=0.90,
        edgecolor="none",
        ncol=1,
    )

  ax.set_xlabel(xlabel, labelpad=3.0)
  ax.set_ylabel("Occurrence [%]", labelpad=3.5)
  ax.set_xlim(AGCN_MIN, AGCN_MAX)
  ax.set_xticks(np.arange(AGCN_MIN, AGCN_MAX + 0.01, 2.0))
  active_vals = agcn_total_pct[agcn_total_pct > 0.0]
  ax.set_ylim(0.0, padded_ylim(active_vals, pad=1.32))
  clean_axis(ax)
  add_panel_label(ax, panel_label)
  if with_snapshot and coords is not None and atom_chem_colors is not None:
    add_3d_snapshot(
        ax,
        coords,
        atom_chem_colors,
        AGCN_SNAPSHOT_CENTER_X,
        AGCN_SNAPSHOT_CENTER_Y,
        SNAPSHOT_WIDTH,
        SNAPSHOT_HEIGHT,
    )


def compute_stacked_surface_lae(
    classifications: list[str],
    elements: list[str],
    elem_a: str,
    elem_b: str,
    color_a: str,
    color_b: str,
):
  """Count surface LAE classifications by chemical species."""
  class_names = list(SURFACE_LAE_CLASSIFICATION_CODES)[:-1]
  el_arr = np.asarray(elements)
  class_arr = np.asarray(classifications)
  ordered_species = [elem_a, elem_b]
  for sym in dict.fromkeys(elements):
    if sym not in ordered_species:
      ordered_species.append(sym)

  species_palette = {
      elem_a: color_a,
      elem_b: color_b,
  }
  series = []
  total_counts = np.zeros(len(class_names), dtype=int)
  for sym in ordered_species:
    species_mask = el_arr == sym
    counts = np.asarray(
        [
            np.count_nonzero(species_mask & (class_arr == class_name))
            for class_name in class_names
        ],
        dtype=int,
    )
    if not np.any(counts):
      continue
    series.append(
        (sym, counts, species_palette.get(sym, OTHER_SPECIES_COLOR))
    )
    total_counts += counts

  return class_names, series, total_counts


def plot_stacked_surface_lae_panel(
    ax,
    class_names: list[str],
    series: list[tuple[str, np.ndarray, str]],
    total_counts: np.ndarray,
    panel_label: str,
):
  """Render per-class surface LAE counts stacked by chemical species."""
  x_positions = np.arange(len(class_names))
  bottom = np.zeros(len(class_names), dtype=int)
  for sym, counts, sp_color in series:
    ax.bar(
        x_positions,
        counts,
        bottom=bottom,
        width=0.68,
        color=sp_color,
        edgecolor=EDGE_COLOR,
        linewidth=0.35,
        label=sym,
        zorder=2,
    )
    bottom += counts

  for x_pos, total in zip(x_positions, total_counts):
    if total > 0:
      ax.text(
          x_pos,
          total,
          f"{total}",
          ha="center",
          va="bottom",
          fontsize=7.0,
          color=TEXT_COLOR,
      )
  if series:
    ax.legend(
        loc="upper center",
        frameon=True,
        facecolor="white",
        framealpha=0.90,
        edgecolor="none",
        ncol=max(1, len(series)),
    )
  ax.set_xlabel("Surface LAE classification", labelpad=3.0)
  ax.set_ylabel("Surface atom count", labelpad=3.5)
  ax.set_xticks(x_positions)
  ax.set_xticklabels(class_names)
  ax.set_ylim(0.0, padded_ylim(total_counts, pad=1.65))
  clean_axis(ax)
  add_panel_label(ax, panel_label)


def compute_stacked_com_rdf(
    coords: np.ndarray,
    elements: list[str],
    elem_a: str,
    elem_b: str,
    color_a: str,
    color_b: str,
    bin_width: float,
):
  """Compute per-species radial distances from the center of mass (COM)."""
  if len(coords) == 0:
    return np.array([]), [], np.array([])

  com = np.mean(coords, axis=0)
  radii = np.linalg.norm(coords - com, axis=1)
  max_r = float(np.max(radii)) if radii.size > 0 else bin_width
  n_bins = max(1, int(np.ceil((max_r + 0.5 * bin_width) / bin_width)))
  bin_edges = np.arange(0.0, (n_bins + 1) * bin_width, bin_width)
  bin_centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])

  el_arr = np.asarray(elements)
  ordered_species = [elem_a, elem_b]
  for sym in dict.fromkeys(elements):
    if sym not in ordered_species:
      ordered_species.append(sym)

  species_palette = {
      elem_a: color_a,
      elem_b: color_b,
  }

  series = []
  total_counts = np.zeros_like(bin_centers, dtype=float)
  for sym in ordered_species:
    mask = el_arr == sym
    if not np.any(mask):
      continue
    counts, _ = np.histogram(radii[mask], bins=bin_edges)
    color = species_palette.get(sym, OTHER_SPECIES_COLOR)
    series.append((sym, counts.astype(float), color))
    total_counts += counts

  return bin_centers, series, total_counts


def calculate_cna_safe(coords: np.ndarray, cutoff: float):
  if hasattr(cna, "calculate_cna_fast"):
    return cna.calculate_cna_fast(coords, cutoff)
  return cna.calculate_cna(coords, cutoff)


def write_agcn_xyz(
    output_xyz: Path,
    elements: list[str],
    coords: np.ndarray,
    plain_agcns: np.ndarray,
    strain_agcns: np.ndarray,
    surface_lae_classifications: list[str],
    cutoff: float,
    elem_a: str,
    elem_b: str,
) -> None:
  """Write per-atom aGCN and surface LAE data to an extended XYZ file."""
  n_atoms = len(elements)
  lines = [
      f"{n_atoms}",
      (
          "Properties=species:S:1:pos:R:3:aGCN:R:1:strain_aGCN:R:1:"
          "surface_lae_classification:S:1:lae_classification_number:I:1 "
          f'lae_classification_codes="shell=0,isolated=1,pure=2,mixed=3,NA=-1" '
          f"cutoff={cutoff} elem_a={elem_a} elem_b={elem_b}"
      ),
  ]
  for sym, (x, y, z), agcn_val, sagcn_val, classification in zip(
      elements,
      coords,
      plain_agcns,
      strain_agcns,
      surface_lae_classifications,
  ):
    lines.append(
        f"{sym:<3s} {x:16.8f} {y:16.8f} {z:16.8f} "
        f"{float(agcn_val):14.6f} {float(sagcn_val):14.6f} "
        f"{classification} "
        f"{SURFACE_LAE_CLASSIFICATION_CODES[classification]}"
    )
  output_xyz.write_text("\n".join(lines) + "\n", encoding="utf-8")



def main() -> None:
  args = parse_args()
  configure_matplotlib(args.dpi)

  if not args.input.exists():
    raise FileNotFoundError(f"Input file not found: {args.input.resolve()}")

  args.output_dir.mkdir(parents=True, exist_ok=True)
  el, coords = read_xyz(str(args.input))
  el = list(el)
  coords = np.asarray(coords, dtype=float)
  n_atoms = len(el)

  elements_d_bulk = (
      json.loads(args.elements_d_bulk)
      if args.elements_d_bulk is not None
      else None
  )

  # 1. Surface atoms via coordination number
  cns = coordination_number(coords, args.cutoff)
  n_surf_a = sum(
      1
      for sym, cn in zip(el, cns)
      if sym == args.elem_a and cn < args.cn_surf_thr
  )
  n_surf_b = sum(
      1
      for sym, cn in zip(el, cns)
      if sym == args.elem_b and cn < args.cn_surf_thr
  )

  # 2. Shape descriptors
  _, _, rsa = gyr_desc(coords)
  ar = aspect_ratio(coords)
  rgyr = gyr_rad(coords)
  if eccentricity is not None:
    ecc = eccentricity(coords)
  else:
    centered = coords - coords.mean(axis=0)
    eigvals = np.sort(np.linalg.eigvalsh(np.cov(centered.T)))
    ecc = float(np.sqrt(max(0.0, 1.0 - eigvals[0] / eigvals[-1])))

  branch = (
      branch_factor(coords, npoints=13) if branch_factor is not None else None
  )

  # 3. PDDF (overall check + pair-resolved contributions)
  pddf_bins_ref, pddf_counts_ref = pddf_calculator(
      coords, bin_width=args.bin_width, use_lattice_units=False
  )
  pddf_bins, pddf_pairs, max_pddf = compute_pair_pddf(
      coords,
      el,
      elem_a=args.elem_a,
      elem_b=args.elem_b,
      bin_width=args.bin_width,
  )

  # 4. CNA & CNAP
  n_pairs, signatures = calculate_cna_safe(coords, args.cutoff)
  if n_pairs > 0:
    sig_count = Counter(tuple(int(x) for x in sig) for sig in signatures)
    ordered_sigs = list(sig_count.keys())
    cna_labels = np.array(
        [f"({r},{s},{t})" for (r, s, t) in ordered_sigs], dtype=object
    )
    cna_percentages = np.array(
        [100.0 * sig_count[s] / n_pairs for s in ordered_sigs], dtype=float
    )
    mask = cna_percentages > 0.0
    cna_labels, cna_percentages = cna_labels[mask], cna_percentages[mask]
  else:
    cna_labels, cna_percentages = np.array([], dtype=object), np.array(
        [], dtype=float
    )

  cnas_atom = cna.cna_peratom(coords, args.cutoff)
  n_total, n_unique, pattern_counter = count_cna_patterns(cnas_atom)
  n_singletons = sum(count == 1 for count in pattern_counter.values())
  n_12_555 = sum(
      1
      for sigs, counts in cnas_atom
      if len(sigs) == 1
      and tuple(int(x) for x in sigs[0]) == (5, 5, 5)
      and int(counts[0]) == 12
  )

  # 5. Both strain-corrected aGCN and plain aGCN
  _, strain_agcns = nanoalloy_agcn_calculator(
      el, coords, args.cutoff, dbulk=elements_d_bulk
  )
  strain_agcns = np.asarray(strain_agcns, dtype=float)
  strain_centers, strain_series, strain_total_pct = compute_stacked_agcn(
      strain_agcns,
      el,
      elem_a=args.elem_a,
      elem_b=args.elem_b,
      color_a=args.color_a,
      color_b=args.color_b,
  )

  _, plain_agcns = agcn_calculator(coords, args.cutoff)
  plain_agcns = np.asarray(plain_agcns, dtype=float)

  # 6. Surface LAE classifications from pySNOW
  surface_lae_result = surface_lae(
      el, coords, args.cutoff, args.cn_surf_thr
  )
  surface_lae_classifications = ["NA"] * n_atoms
  for atom_analysis in surface_lae_result["surface_atom_analysis"]:
    surface_lae_classifications[atom_analysis["index"]] = (
        atom_analysis["classification"]
    )
  lae_class_names, lae_series, lae_total_counts = compute_stacked_surface_lae(
      surface_lae_classifications,
      el,
      elem_a=args.elem_a,
      elem_b=args.elem_b,
      color_a=args.color_a,
      color_b=args.color_b,
  )

  # 7. Chemical Radial Distribution from COM (stacked species + total sum)
  rdf_centers, rdf_series, rdf_total = compute_stacked_com_rdf(
      coords,
      el,
      elem_a=args.elem_a,
      elem_b=args.elem_b,
      color_a=args.color_a,
      color_b=args.color_b,
      bin_width=args.bin_width,
  )

  # --- Build Figure ---
  fig_size = (FIGURE_WIDTH_CM / 2.54, FIGURE_HEIGHT_CM / 2.54)
  fig = plt.figure(figsize=fig_size, facecolor="white")
  fig.subplots_adjust(
      left=0.04, right=0.985, bottom=0.08, top=0.955, wspace=0.34, hspace=0.72
  )
  gs = GridSpec(
      3,
      3,
      figure=fig,
      width_ratios=[0.42, 1.45, 1.40],
      height_ratios=[1.0, 1.05, 1.05],
  )

  # Left column: Shape & composition summary
  ax_shape = fig.add_subplot(gs[:, 0])
  shape_rows = [
      (r"$N$", f"{n_atoms}"),
      (rf"$N_{{\mathrm{{{args.elem_a}}}}}^{{\mathrm{{surf}}}}$", f"{n_surf_a}"),
      (rf"$N_{{\mathrm{{{args.elem_b}}}}}^{{\mathrm{{surf}}}}$", f"{n_surf_b}"),
      (r"$R_g$ [$\AA$]", f"{rgyr:.1f}"),
      (r"$\kappa^2$", f"{rsa:.3f}"),
      (r"$\varepsilon$", f"{ecc:.1f}"),
      (r"$f$", f"{branch:.1f}" if branch is not None else "N/A"),
  ]
  draw_shape_table(ax_shape, shape_rows)

  atom_chem_colors = [
      args.color_a
      if s == args.elem_a
      else (args.color_b if s == args.elem_b else "0.55")
      for s in el
  ]

  # Panel (a): Pair-resolved PDDF + 3D chemical snapshot
  ax_pddf = fig.add_subplot(gs[0, 1])
  bottom_pddf = np.zeros_like(pddf_bins, dtype=float)
  pddf_totals = np.zeros_like(pddf_bins, dtype=float)
  for label, (pct_vals, pair_color) in pddf_pairs.items():
    ax_pddf.bar(
        pddf_bins,
        pct_vals,
        bottom=bottom_pddf,
        width=args.bin_width * 0.92,
        align="center",
        color=pair_color,
        edgecolor=EDGE_COLOR,
        linewidth=0.20,
        alpha=0.92,
        label=label,
        zorder=2,
    )
    bottom_pddf = bottom_pddf + pct_vals
    pddf_totals = np.maximum(pddf_totals, bottom_pddf)

  ax_pddf.set_xlabel(r"Pair distance [$\AA$]", labelpad=3.0)
  ax_pddf.set_ylabel("Occurrence [%]", labelpad=3.5)
  if pddf_bins.size > 0 and np.isfinite(max_pddf):
    ax_pddf.set_xlim(0.0, np.ceil(max_pddf + 0.2))
  ax_pddf.xaxis.set_major_locator(MultipleLocator(1.0))
  ax_pddf.xaxis.set_minor_locator(MultipleLocator(0.1))
  ax_pddf.xaxis.set_minor_formatter(NullFormatter())
  ax_pddf.set_ylim(0.0, padded_ylim(pddf_totals, pad=1.35))
  ax_pddf.legend(
      loc="upper center",
      bbox_to_anchor=(0.45, 1.05),
      frameon=True,
      facecolor="white",
      framealpha=0.90,
      edgecolor="none",
      ncol=1,
  )
  clean_axis(ax_pddf)
  add_panel_label(ax_pddf, "(a)")
  add_3d_snapshot(
      ax_pddf,
      coords,
      atom_chem_colors,
      PDDF_SNAPSHOT_CENTER_X,
      PDDF_SNAPSHOT_CENTER_Y,
      SNAPSHOT_WIDTH,
      SNAPSHOT_HEIGHT,
  )

  # Panel (b): Stacked species strain aGCN distribution + 3D chemical snapshot
  ax_strain_agcn = fig.add_subplot(gs[0, 2])
  plot_stacked_agcn_panel(
      ax_strain_agcn,
      strain_centers,
      strain_series,
      strain_total_pct,
      xlabel="strain aGCN",
      panel_label="(b)",
      coords=coords,
      atom_chem_colors=atom_chem_colors,
      with_snapshot=True,
  )

  # Panel (c): CNA signatures (all active signatures shown, including (4,2,1))
  ax_cna = fig.add_subplot(gs[1, 1])
  x_positions = np.arange(len(cna_labels))
  ax_cna.bar(
      x_positions,
      cna_percentages,
      width=0.68,
      color="#A94E45",
      edgecolor=EDGE_COLOR,
      linewidth=0.35,
      zorder=2,
  )
  ax_cna.set_xlabel("CNA signature", labelpad=5.0)
  ax_cna.set_ylabel("Occurrence [%]", labelpad=3.5)
  ax_cna.set_xticks(x_positions)
  ax_cna.set_xticklabels(
      cna_labels, rotation=45, ha="right", rotation_mode="anchor", fontsize=7.0
  )
  ax_cna.set_ylim(0.0, padded_ylim(cna_percentages, pad=1.18))
  clean_axis(ax_cna)
  add_panel_label(ax_cna, "(c)")
  if cna_percentages.size == 0:
    ax_cna.text(
        0.50,
        0.50,
        "No CNA pairs",
        transform=ax_cna.transAxes,
        ha="center",
        va="center",
        fontsize=9.0,
        color="0.45",
    )

  # Panel (d): Surface LAE classification counts stacked by species
  ax_surface_lae = fig.add_subplot(gs[1, 2])
  plot_stacked_surface_lae_panel(
      ax_surface_lae,
      lae_class_names,
      lae_series,
      lae_total_counts,
      panel_label="(d)",
  )

  # Panel (f): Stacked chemical radial distribution from COM + total sum (shortened)
  ax_crdf = fig.add_subplot(gs[2, 2])
  if rdf_centers.size > 0 and rdf_series:
    bottom_rdf = np.zeros_like(rdf_centers, dtype=float)
    for sym, counts, sp_color in rdf_series:
      ax_crdf.bar(
          rdf_centers,
          counts,
          bottom=bottom_rdf,
          width=args.bin_width * 0.90,
          align="center",
          color=sp_color,
          edgecolor=EDGE_COLOR,
          linewidth=0.25,
          alpha=0.88,
          label=sym,
          zorder=2,
      )
      bottom_rdf = bottom_rdf + counts

    ax_crdf.plot(
        rdf_centers,
        rdf_total,
        color=TOTAL_LINE_COLOR,
        linewidth=1.45,
        marker="o",
        markersize=2.8,
        label="Total",
        zorder=4,
    )
    ax_crdf.set_xlim(0.0, float(np.max(rdf_centers)) + args.bin_width)
    ax_crdf.set_ylim(0.0, padded_ylim(rdf_total, pad=1.22))
    ax_crdf.legend(
        loc="upper left",
        bbox_to_anchor=(0.0, 1.02),
        frameon=True,
        facecolor="white",
        framealpha=0.90,
        edgecolor="none",
        ncol=max(1, len(rdf_series) + 1),
    )
  else:
    _ = com_rdf_calculator(coords, bin_width=args.bin_width, elements=el)

  ax_crdf.set_xlabel(r"Distance from COM [$\AA$]", labelpad=3.0)
  ax_crdf.set_ylabel("Atom count", labelpad=3.5)
  clean_axis(ax_crdf)
  add_panel_label(ax_crdf, "(f)", x=-0.14, y=1.05)

  # Panel (e): CNAP summary & top patterns table
  ax_cnap = fig.add_subplot(gs[2, 1])
  draw_cnap_panel(
      ax_cnap,
      fig,
      n_total=n_total,
      n_unique=n_unique,
      n_singletons=n_singletons,
      n_12_555=n_12_555,
      pattern_counter=pattern_counter,
      panel_label="(e)",
  )

  # Save outputs (PDF ID card + XYZ with per-atom descriptors and classifications)
  output_pdf = args.output_dir / f"ID_3D_{args.input.stem}.pdf"
  fig.savefig(output_pdf, bbox_inches="tight")
  plt.close(fig)

  output_xyz = args.output_dir / f"ID_3D_{args.input.stem}.extxyz"
  write_agcn_xyz(
      output_xyz=output_xyz,
      elements=el,
      coords=coords,
      plain_agcns=plain_agcns,
      strain_agcns=strain_agcns,
      surface_lae_classifications=surface_lae_classifications,
      cutoff=args.cutoff,
      elem_a=args.elem_a,
      elem_b=args.elem_b,
  )

  branch_str = f"{branch:.3f}" if branch is not None else "N/A"
  print(f"ID card saved to: {output_pdf.resolve()}")
  print(f"Per-atom surface LAE extxyz saved to: {output_xyz.resolve()}")

  print(
      f"N_total = {n_atoms} | N_{args.elem_a}^surf = {n_surf_a} |"
      f" N_{args.elem_b}^surf = {n_surf_b} | PDDF_pairs ="
      f" {int(np.sum(pddf_counts_ref))} | PDDF_bins = {len(pddf_bins_ref)}"
  )
  print(
      f"Rg = {rgyr:.3f} A | kappa^2 = {rsa:.4f} | ecc = {ecc:.3f} | f ="
      f" {branch_str} | AR = {ar:.3f}"
  )


if __name__ == "__main__":
  main()
