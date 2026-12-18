import argparse
import re
from collections import Counter
from pathlib import Path

from snow.descriptors.lae import LAE
from snow.descriptors.surface_lae import surface_lae
from snow.io import read_xyz


_PROPERTIES = (
    "species:S:1:pos:R:3:coordination:I:1:"
    "homo_bonds:I:1:hetero_bonds:I:1:is_surface:I:1:"
    "surface_lae_classification:S:1:lae_classification_number:I:1"
)
_CLASSIFICATION_CODES = {
    "shell": 0,
    "isolated": 1,
    "pure": 2,
    "mixed": 3,
}


def _default_output_path(input_path: Path) -> Path:
    return input_path.with_name(f"surface_lae_{input_path.stem}.extxyz")


def _write_extxyz(
    output_path: Path,
    elements: list[str],
    coords,
    coordination,
    homo,
    hetero,
    surface_mask,
    classifications,
    classification_numbers,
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
    ]
    if source_comment:
        comment_parts.append(source_comment)

    with output_path.open("w", encoding="utf-8") as output_file:
        output_file.write(f"{len(elements)}\n")
        output_file.write(" ".join(comment_parts) + "\n")
        for (
            element,
            position,
            cn,
            homo_count,
            hetero_count,
            is_surface,
            classification,
            classification_number,
        ) in zip(
            elements,
            coords,
            coordination,
            homo,
            hetero,
            surface_mask,
            classifications,
            classification_numbers,
        ):
            x, y, z = position
            output_file.write(
                f"{element} {x:.10g} {y:.10g} {z:.10g} "
                f"{int(cn)} {int(homo_count)} {int(hetero_count)} "
                f"{int(is_surface)} {classification} "
                f"{int(classification_number)}\n"
            )


def _plot_classification_histogram(
    classifications, elements, output_path: Path
) -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    class_names = list(_CLASSIFICATION_CODES)
    counts_by_species: dict[str, Counter[str]] = {}
    for element, classification in zip(elements, classifications):
        if classification in _CLASSIFICATION_CODES:
            counts_by_species.setdefault(element, Counter())[classification] += 1

    species = sorted(counts_by_species)
    figure, axis = plt.subplots()
    bottoms = [0] * len(class_names)
    default_colors = plt.get_cmap("tab10")
    species_colors = {"Au": "goldenrod", "Pd": "darkslateblue"}
    for index, element in enumerate(species):
        counts = counts_by_species[element]
        values = [counts[classification] for classification in class_names]
        axis.bar(
            range(len(class_names)),
            values,
            bottom=bottoms,
            color=species_colors.get(element, default_colors(index % 10)),
            label=element,
        )
        bottoms = [bottom + value for bottom, value in zip(bottoms, values)]
    axis.set_xticks(range(len(class_names)), class_names)
    axis.set_xlabel("LAE classification")
    axis.set_ylabel("Surface atom count")
    if species:
        axis.legend(title="Species")
    figure.tight_layout()

    plot_path = output_path.with_name(
        f"{output_path.stem}_classification.png"
    )
    figure.savefig(plot_path)
    plt.close(figure)
    return plot_path


def main(argv=None) -> Path:
    parser = argparse.ArgumentParser(
        description="Calculate and write local environments for a structure."
    )
    parser.add_argument("input_configuration", type=Path, help="Input XYZ/extxyz file")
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
        help="Atoms with coordination below this value are surface atoms",
    )
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        help="Output extxyz path (default: surface_lae_<input stem>.extxyz)",
    )
    parser.add_argument(
        "--plot",
        action="store_true",
        help="Save a histogram of surface-atom classifications beside the extxyz",
    )
    args = parser.parse_args(argv)

    elements, coords = read_xyz(args.input_configuration)
    coordination, homo, hetero = LAE(elements, coords, args.cutoff)
    surface_mask = coordination < args.surface_cn_cutoff
    analysis = surface_lae(
        elements, coords, args.cutoff, args.surface_cn_cutoff
    )
    classifications = ["NA"] * len(elements)
    for atom_analysis in analysis["surface_atom_analysis"]:
        classifications[atom_analysis["index"]] = atom_analysis["classification"]
    classification_numbers = [
        _CLASSIFICATION_CODES.get(classification, -1)
        for classification in classifications
    ]

    with args.input_configuration.open(encoding="utf-8") as input_file:
        next(input_file)
        source_comment = input_file.readline().strip()

    output_path = args.output or _default_output_path(args.input_configuration)
    _write_extxyz(
        output_path,
        elements,
        coords,
        coordination,
        homo,
        hetero,
        surface_mask,
        classifications,
        classification_numbers,
        source_comment,
    )
    if args.plot:
        _plot_classification_histogram(classifications, elements, output_path)
    return output_path


if __name__ == "__main__":
    main()
