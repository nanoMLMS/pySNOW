import numpy as np

from snow.descriptors.utils import nearest_neighbours


def surface_lae(
    elements: list[str],
    coords: np.ndarray,
    cut_off: float,
    surface_cn_cutoff: float,
) -> dict:
    """Count each surface atom's homo/hetero bonds and classify its environment.

    An atom is considered a surface atom when its coordination number is
    strictly lower than ``surface_cn_cutoff``. For each surface atom, bonds
    are counted separately for surface and subsurface neighbors.

    Returns a ``surface_atom_analysis`` list with one record per surface atom.
    Each record contains its index, element, coordination, homo/hetero bond
    counts (overall and by neighbor region), and classification.
    """
    if len(elements) != len(coords):
        raise ValueError("elements and coords must contain the same number of atoms")

    neighbor_list = nearest_neighbours(coords, cut_off)
    coordination = np.asarray([len(neighbors) for neighbors in neighbor_list])
    surface_mask = coordination < surface_cn_cutoff

    surface_atom_analysis = []
    for index in np.flatnonzero(surface_mask):
        surface_homo = 0
        surface_hetero = 0
        subsurface_homo = 0
        subsurface_hetero = 0

        for neighbor in neighbor_list[index]:
            is_homo = elements[index] == elements[neighbor]
            if surface_mask[neighbor]:
                if is_homo:
                    surface_homo += 1
                else:
                    surface_hetero += 1
            elif is_homo:
                subsurface_homo += 1
            else:
                subsurface_hetero += 1

        homo = surface_homo + subsurface_homo
        hetero = surface_hetero + subsurface_hetero
        if (
            surface_homo > 0
            and surface_hetero == 0
            and subsurface_hetero > 0
            and subsurface_homo == 0
        ):
            classification = "shell"
        elif surface_homo == 0:
            classification = "isolated"
        elif homo > 0 and hetero == 0:
            classification = "pure"
        else:
            classification = "mixed"

        surface_atom_analysis.append(
            {
                "index": int(index),
                "element": elements[index],
                "coordination": int(coordination[index]),
                "homo": homo,
                "hetero": hetero,
                "surface_bonds": {
                    "homo": surface_homo,
                    "hetero": surface_hetero,
                },
                "subsurface_bonds": {
                    "homo": subsurface_homo,
                    "hetero": subsurface_hetero,
                },
                "classification": classification,
            }
        )

    return {
        "surface_atom_analysis": surface_atom_analysis,
    }
