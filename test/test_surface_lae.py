import numpy as np
import pytest

from snow.descriptors.surface_lae import surface_lae
from snow.misc.surface_lae import _plot_classification_histogram


def test_surface_lae_classifies_each_homo_surface_atom_as_shell():
    angles = np.arange(6) * np.pi / 3
    surface_coords = np.column_stack(
        [np.cos(angles), np.sin(angles), np.zeros(6)]
    )
    coords = np.vstack([np.zeros((1, 3)), surface_coords])
    elements = ["Ag", "Au", "Au", "Au", "Au", "Au", "Au"]

    result = surface_lae(elements, coords, cut_off=1.01, surface_cn_cutoff=5)

    atoms = result["surface_atom_analysis"]
    assert len(atoms) == 6
    assert all(atom["classification"] == "shell" for atom in atoms)
    assert all(atom["surface_bonds"] == {"homo": 2, "hetero": 0} for atom in atoms)
    assert all(
        atom["subsurface_bonds"] == {"homo": 0, "hetero": 1}
        for atom in atoms
    )


def test_surface_lae_counts_bonds_for_mixed_surface():
    elements = ["Au", "Ag", "Au", "Ag"]
    coords = np.array([[0, 0, 0], [1, 0, 0], [2, 0, 0], [3, 0, 0]])

    result = surface_lae(elements, coords, cut_off=1.1, surface_cn_cutoff=2)

    atoms = result["surface_atom_analysis"]
    assert [(atom["index"], atom["homo"], atom["hetero"]) for atom in atoms] == [
        (0, 0, 1),
        (3, 0, 1),
    ]
    assert all(atom["classification"] == "isolated" for atom in atoms)


def test_surface_lae_classifies_single_species_as_pure():
    elements = ["Au", "Au", "Au", "Au"]
    coords = np.array([[0, 0, 0], [1, 0, 0], [2, 0, 0], [3, 0, 0]])

    result = surface_lae(elements, coords, cut_off=1.1, surface_cn_cutoff=3)

    assert all(
        atom["classification"] == "pure"
        for atom in result["surface_atom_analysis"]
    )


def test_surface_lae_classifies_atoms_from_their_own_bond_counts():
    elements = ["Au", "Au", "Ag"]
    coords = np.array([[0, 0, 0], [1, 0, 0], [2, 0, 0]])

    result = surface_lae(elements, coords, cut_off=1.1, surface_cn_cutoff=3)
    atoms = result["surface_atom_analysis"]

    assert [atom["classification"] for atom in atoms] == [
        "pure",
        "mixed",
        "isolated",
    ]
    assert atoms[1]["homo"] == 1
    assert atoms[1]["hetero"] == 1


def test_surface_lae_rejects_mismatched_elements_and_coordinates():
    with pytest.raises(ValueError, match="same number of atoms"):
        surface_lae(["Au"], np.empty((0, 3)), cut_off=1.1, surface_cn_cutoff=2)


def test_classification_histogram_stacks_counts_by_species(monkeypatch, tmp_path):
    import matplotlib.pyplot as plt

    calls = []
    original_bar = plt.bar

    def recording_bar(x, height, **kwargs):
        calls.append(
            (list(x), list(height), list(kwargs.get("bottom", [0] * len(height))))
        )
        return original_bar(x, height, **kwargs)

    monkeypatch.setattr(plt, "bar", recording_bar)
    output_path = tmp_path / "surface.extxyz"

    plot_path = _plot_classification_histogram(
        ["shell", "shell", "mixed", "shell"],
        ["Au", "Pd", "Pd", "Au"],
        output_path,
    )

    assert plot_path == tmp_path / "surface_classification.png"
    assert plot_path.is_file()
    assert calls == [
        ([0, 1, 2, 3], [2, 0, 0, 0], [0, 0, 0, 0]),
        ([0, 1, 2, 3], [1, 0, 0, 1], [2, 0, 0, 0]),
    ]
