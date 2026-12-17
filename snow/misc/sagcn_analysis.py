from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from snow.descriptors.lae import LAE
from snow.descriptors.surface_lae import surface_lae
from snow.io import read_xyz
from snow.misc.sagcn import (
    bridge_gcn,
    four_hollow_gcn,
    nanoalloy_agcn_calculator,
    three_hollow_gcn,
)


_LAE_CLASSIFICATIONS = ("shell", "isolated", "pure", "mixed")
_SITE_TYPES = {
    "atop": 0,
    "bridge": 1,
    "three_hollow": 2,
    "four_hollow": 3,
}
_PROPERTIES = (
    "species:S:1:pos:R:3:coordination:I:1:homo_bonds:I:1:hetero_bonds:I:1:"
    "is_surface:I:1:surface_lae_classification:S:1:"
    "lae_classification_number:I:1:adsorption_site_type:I:1:sgcn:R:1:"
    "chemical_ordering:S:1"
)


@dataclass(frozen=True)
class AdsorptionSite:
    type_name: str
    position: np.ndarray
    atom_indices: list[int]
    sgcn: float


def _parse_bulk_distances(value: str) -> dict[str, float]:
    try:
        distances = json.loads(value)
    except json.JSONDecodeError as exc:
        raise argparse.ArgumentTypeError(
            'bulk distances must be a JSON dictionary, e.g. \'{"Au": 2.88, "Pd": 2.75}\''
        ) from exc
    if not isinstance(distances, dict) or not distances:
        raise argparse.ArgumentTypeError(
            "bulk distances must be a non-empty dictionary of element symbols to distances"
        )
    for element, distance in distances.items():
        if (
            not isinstance(element, str)
            or not element
            or isinstance(distance, bool)
            or not isinstance(distance, (int, float))
            or not np.isfinite(distance)
            or distance <= 0
        ):
            raise argparse.ArgumentTypeError(
                "bulk distances must map element symbols to positive numbers"
            )
    return {element: float(distance) for element, distance in distances.items()}


def _chemical_ordering(elements: list[str], atom_indices: list[int]) -> str:
    counts = Counter(elements[index] for index in atom_indices)
    return "".join(
        element + (str(count) if count > 1 else "")
        for element, count in sorted(counts.items())
    )


def _histogram_category(elements: list[str], atom_indices: list[int]) -> str:
    site_species = {elements[index] for index in atom_indices}
    return next(iter(site_species)) if len(site_species) == 1 else "Mixed"


def _default_output_path(input_path: Path) -> Path:
    return input_path.with_name(f"{input_path.stem}_sagcn.extxyz")


def _plot_lae_histogram(
    classifications: list[str], output_path: Path
) -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    counts = Counter(
        classification
        for classification in classifications
        if classification in _LAE_CLASSIFICATIONS
    )
    figure, axis = plt.subplots()
    axis.bar(
        _LAE_CLASSIFICATIONS,
        [counts[classification] for classification in _LAE_CLASSIFICATIONS],
    )
    axis.set_xlabel("Surface LAE classification")
    axis.set_ylabel("Surface atom count")
    figure.tight_layout()
    plot_path = output_path.with_name(f"{output_path.stem}_surface_lae.png")
    figure.savefig(plot_path)
    plt.close(figure)
    return plot_path


def _plot_site_histogram(
    sites: list[AdsorptionSite],
    elements: list[str],
    type_name: str,
    output_path: Path,
    bins: int,
) -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    species = sorted(set(elements))
    categories = species + ["Mixed"]
    values_by_category = {category: [] for category in categories}
    for site in sites:
        category = _histogram_category(elements, site.atom_indices)
        values_by_category[category].append(site.sgcn)

    figure, axis = plt.subplots()
    colors = [
        "0.55" if category == "Mixed" else plt.get_cmap("tab10")(index % 10)
        for index, category in enumerate(categories)
    ]
    axis.hist(
        [values_by_category[category] for category in categories],
        bins=bins,
        stacked=True,
        color=colors,
        label=categories,
    )
    axis.set_xlabel("Strained generalized coordination number (SGCN)")
    axis.set_ylabel("Site count")
    axis.set_title(f"{type_name.replace('_', ' ').title()} adsorption sites")
    if sites:
        axis.legend(title="Site composition")
    figure.tight_layout()
    plot_path = output_path.with_name(f"{output_path.stem}_{type_name}_sgcn.png")
    figure.savefig(plot_path)
    plt.close(figure)
    return plot_path


def _write_extxyz(
    output_path: Path,
    elements: list[str],
    coords: np.ndarray,
    coordination: np.ndarray,
    homo_bonds: np.ndarray,
    hetero_bonds: np.ndarray,
    surface_mask: np.ndarray,
    classifications: list[str],
    sites: list[AdsorptionSite],
    source_comment: str,
) -> None:
    source_comment = re.sub(
        r'(?<!\S)Properties=(?:"[^"]*"|\'[^\']*\'|\S+)',
        "",
        source_comment,
    ).strip()
    comment_parts = [
        f'Properties="{_PROPERTIES}"',
        'lae_classification_codes="shell=0,isolated=1,pure=2,mixed=3,NA=-1"',
        'adsorption_site_type_codes="atop=0,bridge=1,three_hollow=2,four_hollow=3,original=-1"',
    ]
    if source_comment:
        comment_parts.append(source_comment)

    classification_codes = {
        classification: index
        for index, classification in enumerate(_LAE_CLASSIFICATIONS)
    }
    with output_path.open("w", encoding="utf-8") as output_file:
        output_file.write(f"{len(elements) + len(sites)}\n")
        output_file.write(" ".join(comment_parts) + "\n")
        for index, (element, position) in enumerate(zip(elements, coords)):
            x, y, z = position
            classification = classifications[index]
            output_file.write(
                f"{element} {x:.10g} {y:.10g} {z:.10g} "
                f"{int(coordination[index])} {int(homo_bonds[index])} "
                f"{int(hetero_bonds[index])} {int(surface_mask[index])} "
                f"{classification} "
                f"{classification_codes.get(classification, -1)} -1 nan NA\n"
            )

        for site in sites:
            x, y, z = site.position
            ordering = _chemical_ordering(elements, site.atom_indices)
            output_file.write(
                f"X {x:.10g} {y:.10g} {z:.10g} 0 0 0 0 NA -1 "
                f"{_SITE_TYPES[site.type_name]} {site.sgcn:.10g} {ordering}\n"
            )


def analyze(
    input_path: Path,
    output_path: Path,
    cutoff: float,
    surface_cn_cutoff: float,
    site_cn_cutoff: int,
    dbulk: dict[str, float],
    bins: int = 30,
) -> Path:
    elements, coords = read_xyz(input_path)
    coordination, homo_bonds, hetero_bonds = LAE(elements, coords, cutoff)
    surface_mask = coordination < surface_cn_cutoff
    lae_analysis = surface_lae(elements, coords, cutoff, surface_cn_cutoff)
    classifications = ["NA"] * len(elements)
    for atom in lae_analysis["surface_atom_analysis"]:
        classifications[atom["index"]] = atom["classification"]

    sites: list[AdsorptionSite] = []
    atop_positions, atop_gcns = nanoalloy_agcn_calculator(
        elements, coords, cutoff, dbulk, thr_cn=site_cn_cutoff
    )
    atop_indices = np.flatnonzero(coordination < site_cn_cutoff)
    sites.extend(
        AdsorptionSite("atop", position, [int(index)], float(sgcn))
        for index, position, sgcn in zip(atop_indices, atop_positions, atop_gcns)
    )

    bridge_positions, bridge_pairs, bridge_gcns = bridge_gcn(
        elements, coords, cutoff, site_cn_cutoff, dbulk
    )
    sites.extend(
        AdsorptionSite("bridge", position, list(pair), float(sgcn))
        for position, pair, sgcn in zip(
            bridge_positions, bridge_pairs, bridge_gcns
        )
    )

    three_positions, triplets, three_gcns = three_hollow_gcn(
        elements, coords, cutoff, site_cn_cutoff, dbulk
    )
    sites.extend(
        AdsorptionSite("three_hollow", position, list(triplet), float(sgcn))
        for position, triplet, sgcn in zip(
            three_positions, triplets, three_gcns
        )
    )

    four_positions, fourplets, four_gcns = four_hollow_gcn(
        elements, coords, cutoff, site_cn_cutoff, dbulk
    )
    sites.extend(
        AdsorptionSite("four_hollow", position, list(fourplet), float(sgcn))
        for position, fourplet, sgcn in zip(
            four_positions, fourplets, four_gcns
        )
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with input_path.open(encoding="utf-8") as input_file:
        next(input_file)
        source_comment = input_file.readline().strip()
    _write_extxyz(
        output_path,
        elements,
        coords,
        coordination,
        homo_bonds,
        hetero_bonds,
        surface_mask,
        classifications,
        sites,
        source_comment,
    )

    _plot_lae_histogram(classifications, output_path)
    for type_name in _SITE_TYPES:
        _plot_site_histogram(
            [site for site in sites if site.type_name == type_name],
            elements,
            type_name,
            output_path,
            bins,
        )
    return output_path


def main(argv: list[str] | None = None) -> Path:
    parser = argparse.ArgumentParser(
        description=(
            "Calculate surface LAE and atop, bridge, three-hollow, and "
            "four-hollow SGCN analyses for one XYZ/extxyz configuration."
        )
    )
    parser.add_argument("input_configuration", type=Path)
    parser.add_argument(
        "--cutoff",
        type=float,
        required=True,
        help="Neighbor distance cutoff in Angstroms",
    )
    parser.add_argument(
        "--surface-cn-cutoff",
        type=float,
        required=True,
        help="Atoms below this coordination are included in surface LAE",
    )
    parser.add_argument(
        "--site-cn-cutoff",
        type=int,
        required=True,
        help="Maximum coordination threshold for adsorption-site atoms",
    )
    parser.add_argument(
        "--dbulk",
        type=_parse_bulk_distances,
        required=True,
        metavar="JSON",
        help=(
            'Bulk nearest-neighbor distances in Angstroms, e.g. '
            '\'{"Au": 2.88, "Pd": 2.75}\''
        ),
    )
    parser.add_argument(
        "--bins", type=int, default=30, help="Number of histogram bins"
    )
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        help="Output extxyz path (default: <input stem>_sagcn.extxyz)",
    )
    args = parser.parse_args(argv)
    if args.bins < 1:
        parser.error("--bins must be a positive integer")
    output_path = args.output or _default_output_path(args.input_configuration)
    return analyze(
        args.input_configuration,
        output_path,
        args.cutoff,
        args.surface_cn_cutoff,
        args.site_cn_cutoff,
        args.dbulk,
        args.bins,
    )


if __name__ == "__main__":
    main()
