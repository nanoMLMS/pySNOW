from __future__ import annotations

import argparse
import json
import os
import re
from collections import Counter
from dataclasses import dataclass
from multiprocessing import Pool
from pathlib import Path
from typing import TextIO

import numpy as np

from snow.descriptors.lae import LAE
from snow.descriptors.surface_lae import surface_lae
from snow.io import read_xyz_movie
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
    chemical_ordering: str
    histogram_category: str
    frame_index: int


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


def _default_output_path(input_path: Path, output_dir: Path | None = None) -> Path:
    directory = output_dir or input_path.parent
    return directory / f"{input_path.stem}_sagcn.extxyz"


def _configuration_tick_positions(
    frame_count: int,
) -> tuple[np.ndarray, np.ndarray]:
    major_interval = max(1, frame_count // 10)
    return (
        np.arange(0, frame_count, major_interval),
        np.arange(frame_count),
    )


def _available_cpu_count() -> int:
    process_cpu_count = getattr(os, "process_cpu_count", None)
    if process_cpu_count is not None:
        return process_cpu_count() or 1
    if hasattr(os, "sched_getaffinity"):
        return len(os.sched_getaffinity(0))
    return os.cpu_count() or 1


def _read_frame_comments(input_path: Path) -> list[str]:
    comments = []
    with input_path.open(encoding="utf-8") as input_file:
        while True:
            atom_count_line = input_file.readline()
            if not atom_count_line:
                break
            atom_count = int(atom_count_line.strip())
            comment = input_file.readline()
            if not comment:
                raise ValueError("XYZ configuration is missing its comment line")
            comments.append(comment.strip())
            for _ in range(atom_count):
                if not input_file.readline():
                    raise ValueError("XYZ configuration is missing atom records")
    return comments


def _site_records(
    type_name: str,
    positions: np.ndarray,
    ensembles: list[list[int]],
    gcns: list[float],
    elements: list[str],
    frame_index: int,
) -> list[AdsorptionSite]:
    records = []
    for position, atom_indices, sgcn in zip(positions, ensembles, gcns):
        atom_indices = list(atom_indices)
        records.append(
            AdsorptionSite(
                type_name,
                position,
                atom_indices,
                float(sgcn),
                _chemical_ordering(elements, atom_indices),
                _histogram_category(elements, atom_indices),
                frame_index,
            )
        )
    return records


def _plot_lae_histogram(
    classifications_by_species: dict[str, list[tuple[str, int]]],
    output_path: Path,
) -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    species = sorted(classifications_by_species)
    counts_by_species = {
        element: Counter(
            classification
            for classification, _ in records
            if classification in _LAE_CLASSIFICATIONS
        )
        for element, records in classifications_by_species.items()
    }
    figure, axis = plt.subplots()
    bottoms = [0] * len(_LAE_CLASSIFICATIONS)
    default_colors = plt.get_cmap("tab10")
    species_colors = {"Au": "goldenrod", "Pd": "darkslateblue"}
    for index, element in enumerate(species):
        counts = counts_by_species[element]
        values = [
            counts[classification] for classification in _LAE_CLASSIFICATIONS
        ]
        axis.bar(
            _LAE_CLASSIFICATIONS,
            values,
            bottom=bottoms,
            color=species_colors.get(element, default_colors(index % 10)),
            label=element,
        )
        bottoms = [bottom + value for bottom, value in zip(bottoms, values)]
    axis.set_xlabel("Surface LAE classification")
    axis.set_ylabel("Surface atom count")
    if species:
        axis.legend(title="Species")
    figure.tight_layout()
    plot_path = output_path.with_name(f"{output_path.stem}_surface_lae.pdf")
    figure.savefig(plot_path)
    plt.close(figure)
    return plot_path


def _plot_site_histogram(
    sites: list[AdsorptionSite],
    species: list[str],
    type_name: str,
    output_path: Path,
    bins: int,
) -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    categories = species + ["Mixed"]
    values_by_category = {category: [] for category in categories}
    for site in sites:
        values_by_category[site.histogram_category].append(site.sgcn)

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
    if sites:
        axis.legend(title="Site composition")
    figure.tight_layout()
    plot_path = output_path.with_name(f"{output_path.stem}_{type_name}_sgcn.pdf")
    figure.savefig(plot_path)
    plt.close(figure)
    return plot_path


def _plot_trajectory_histograms(
    sites: list[AdsorptionSite],
    output_path: Path,
    bins: int,
    frame_count: int,
) -> list[Path]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    sites_by_type_and_ordering: dict[tuple[str, str], list[AdsorptionSite]] = {}
    for site in sites:
        key = (site.type_name, site.chemical_ordering)
        sites_by_type_and_ordering.setdefault(key, []).append(site)

    plot_paths = []
    frame_edges = np.arange(frame_count + 1) - 0.5
    major_ticks, minor_ticks = _configuration_tick_positions(frame_count)
    for (type_name, ordering), grouped_sites in sorted(
        sites_by_type_and_ordering.items()
    ):
        figure, axis = plt.subplots()
        histogram = axis.hist2d(
            [site.sgcn for site in grouped_sites],
            [site.frame_index for site in grouped_sites],
            bins=[bins, frame_edges],
            cmap="viridis",
        )
        figure.colorbar(histogram[3], ax=axis, label="Site count")
        axis.set_xlabel("Strained generalized coordination number (SGCN)")
        axis.set_ylabel("Configuration index")
        axis.set_yticks(major_ticks)
        axis.set_yticks(minor_ticks, minor=True)
        axis.set_ylim(-0.5, frame_count - 0.5)
        figure.tight_layout()
        plot_path = output_path.with_name(
            f"{output_path.stem}_{type_name}_{ordering}_sgcn_by_configuration.pdf"
        )
        figure.savefig(plot_path)
        plt.close(figure)
        plot_paths.append(plot_path)
    return plot_paths


def _plot_lae_trajectory_histograms(
    lae_by_species: dict[str, list[tuple[str, int]]],
    output_path: Path,
    frame_count: int,
) -> list[Path]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    classification_indices = {
        classification: index
        for index, classification in enumerate(_LAE_CLASSIFICATIONS)
    }
    classification_edges = np.arange(len(_LAE_CLASSIFICATIONS) + 1) - 0.5
    frame_edges = np.arange(frame_count + 1) - 0.5
    major_ticks, minor_ticks = _configuration_tick_positions(frame_count)
    plot_paths = []
    for species, records in sorted(lae_by_species.items()):
        figure, axis = plt.subplots()
        histogram = axis.hist2d(
            [classification_indices[classification] for classification, _ in records],
            [frame_index for _, frame_index in records],
            bins=[classification_edges, frame_edges],
            cmap="viridis",
        )
        figure.colorbar(histogram[3], ax=axis, label="Surface atom count")
        axis.set_xlabel("Surface LAE classification")
        axis.set_ylabel("Configuration index")
        axis.set_xticks(range(len(_LAE_CLASSIFICATIONS)), _LAE_CLASSIFICATIONS)
        axis.set_yticks(major_ticks)
        axis.set_yticks(minor_ticks, minor=True)
        axis.set_ylim(-0.5, frame_count - 0.5)
        figure.tight_layout()
        plot_path = output_path.with_name(
            f"{output_path.stem}_lae_{species}_by_configuration.pdf"
        )
        figure.savefig(plot_path)
        plt.close(figure)
        plot_paths.append(plot_path)
    return plot_paths


def _plot_lae_bond_histograms(
    bond_counts_by_species: dict[str, list[tuple[int, int]]],
    output_path: Path,
) -> list[Path]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    all_bond_counts = [
        counts
        for species_counts in bond_counts_by_species.values()
        for counts in species_counts
    ]
    if not all_bond_counts:
        return []
    homo_edges = np.arange(max(counts[0] for counts in all_bond_counts) + 2) - 0.5
    hetero_edges = np.arange(max(counts[1] for counts in all_bond_counts) + 2) - 0.5

    plot_paths = []
    for species, bond_counts in sorted(bond_counts_by_species.items()):
        figure, axis = plt.subplots()
        histogram = axis.hist2d(
            [counts[0] for counts in bond_counts],
            [counts[1] for counts in bond_counts],
            bins=[homo_edges, hetero_edges],
            cmap="viridis",
        )
        figure.colorbar(histogram[3], ax=axis, label="Atom count")
        axis.set_xlabel("Homo-bonds per atom")
        axis.set_ylabel("Hetero-bonds per atom")
        figure.tight_layout()
        plot_path = output_path.with_name(
            f"{output_path.stem}_lae_2d_{species}_counts.pdf"
        )
        figure.savefig(plot_path)
        plt.close(figure)
        plot_paths.append(plot_path)
    return plot_paths


def _write_extxyz(
    output_file: TextIO,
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
        output_file.write(
            f"X {x:.10g} {y:.10g} {z:.10g} 0 0 0 0 NA -1 "
            f"{_SITE_TYPES[site.type_name]} {site.sgcn:.10g} "
            f"{site.chemical_ordering}\n"
        )


def _analyze_configuration(
    elements: list[str],
    coords: np.ndarray,
    cutoff: float,
    surface_cn_cutoff: float,
    site_cn_cutoff: int,
    dbulk: dict[str, float],
    frame_index: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[str], list[AdsorptionSite]]:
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
        _site_records(
            "atop",
            atop_positions,
            [[int(index)] for index in atop_indices],
            atop_gcns,
            elements,
            frame_index,
        )
    )

    bridge_positions, bridge_pairs, bridge_gcns = bridge_gcn(
        elements, coords, cutoff, site_cn_cutoff, dbulk
    )
    sites.extend(
        _site_records(
            "bridge",
            bridge_positions,
            bridge_pairs,
            bridge_gcns,
            elements,
            frame_index,
        )
    )

    three_positions, triplets, three_gcns = three_hollow_gcn(
        elements, coords, cutoff, site_cn_cutoff, dbulk
    )
    sites.extend(
        _site_records(
            "three_hollow",
            three_positions,
            triplets,
            three_gcns,
            elements,
            frame_index,
        )
    )

    four_positions, fourplets, four_gcns = four_hollow_gcn(
        elements, coords, cutoff, site_cn_cutoff, dbulk
    )
    sites.extend(
        _site_records(
            "four_hollow",
            four_positions,
            fourplets,
            four_gcns,
            elements,
            frame_index,
        )
    )

    return (
        coordination,
        homo_bonds,
        hetero_bonds,
        surface_mask,
        classifications,
        sites,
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
    elements_by_frame, coords_by_frame = read_xyz_movie(str(input_path))
    comments = _read_frame_comments(input_path)
    if not elements_by_frame:
        raise ValueError("Input XYZ file contains no configurations")
    if len(elements_by_frame) != len(comments):
        raise ValueError("Could not match XYZ comments to all configurations")

    tasks = [
        (
            elements,
            coords,
            cutoff,
            surface_cn_cutoff,
            site_cn_cutoff,
            dbulk,
            frame_index,
        )
        for frame_index, (elements, coords) in enumerate(
            zip(elements_by_frame, coords_by_frame)
        )
    ]
    if len(tasks) == 1:
        frame_results = [_analyze_configuration(*tasks[0])]
    else:
        worker_count = min(_available_cpu_count(), len(tasks))
        with Pool(processes=worker_count) as pool:
            frame_results = pool.starmap(_analyze_configuration, tasks)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    all_sites = []
    all_species = set()
    lae_by_species: dict[str, list[tuple[str, int]]] = {}
    lae_bond_counts_by_species: dict[str, list[tuple[int, int]]] = {}
    with output_path.open("w", encoding="utf-8") as output_file:
        for frame_index, (elements, coords, source_comment, result) in enumerate(
            zip(elements_by_frame, coords_by_frame, comments, frame_results)
        ):
            (
                coordination,
                homo_bonds,
                hetero_bonds,
                surface_mask,
                classifications,
                sites,
            ) = result
            _write_extxyz(
                output_file,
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
            all_sites.extend(sites)
            all_species.update(elements)
            for element, classification in zip(elements, classifications):
                if classification in _LAE_CLASSIFICATIONS:
                    lae_by_species.setdefault(element, []).append(
                        (classification, frame_index)
                    )
            for element, homo_count, hetero_count in zip(
                elements, homo_bonds, hetero_bonds
            ):
                lae_bond_counts_by_species.setdefault(element, []).append(
                    (int(homo_count), int(hetero_count))
                )

    _plot_lae_histogram(lae_by_species, output_path)
    species = sorted(all_species)
    for type_name in _SITE_TYPES:
        _plot_site_histogram(
            [site for site in all_sites if site.type_name == type_name],
            species,
            type_name,
            output_path,
            bins,
        )
    _plot_lae_bond_histograms(lae_bond_counts_by_species, output_path)
    if len(elements_by_frame) > 1:
        _plot_trajectory_histograms(
            all_sites, output_path, bins, len(elements_by_frame)
        )
        _plot_lae_trajectory_histograms(
            {element: lae_by_species.get(element, []) for element in species},
            output_path,
            len(elements_by_frame),
        )
    return output_path


def main(argv: list[str] | None = None) -> Path:
    parser = argparse.ArgumentParser(
        description=(
            "Calculate surface LAE and atop, bridge, three-hollow, and "
            "four-hollow SGCN analyses for every XYZ/extxyz configuration."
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
    parser.add_argument(
        "--output-dir",
        type=Path,
        help="Directory for the extxyz and all PDF plots (default: input directory)",
    )
    args = parser.parse_args(argv)
    if args.bins < 1:
        parser.error("--bins must be a positive integer")
    if args.output_dir is None:
        output_path = args.output or _default_output_path(args.input_configuration)
    else:
        output_dir = args.output_dir
        if args.output is None:
            output_path = _default_output_path(
                args.input_configuration, output_dir
            )
        else:
            output_path = (
                args.output
                if args.output.is_absolute()
                else output_dir / args.output
            )
            if not output_path.resolve().is_relative_to(output_dir.resolve()):
                parser.error("--output must be inside --output-dir")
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
