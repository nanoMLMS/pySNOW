import numpy as np

from snow.catalysis.add_molecule_gui import (
    AdsorptionSite,
    _load_bulk_distances,
    _sort_site_indices,
    _write_site_markers,
    add_molecule_from_files,
    find_adsorption_sites,
)
from snow.io import read_xyz


def test_sort_site_indices_uses_numeric_sgcn_values():
    sites = [
        AdsorptionSite("atop", np.array([3.0, 0.0, 0.0]), (3,), 10.0),
        AdsorptionSite("bridge", np.array([1.0, 0.0, 0.0]), (1, 2), 2.0),
        AdsorptionSite("hollow", np.array([2.0, 0.0, 0.0]), (0, 1, 2), 5.0),
    ]

    assert _sort_site_indices([0, 1, 2], sites, "sgcn") == [1, 2, 0]
    assert _sort_site_indices([0, 1, 2], sites, "sgcn", True) == [0, 2, 1]
    assert _sort_site_indices([0, 1, 2], sites, "position") == [1, 2, 0]


def test_load_bulk_distances_reads_standard_json_file(tmp_path):
    bulk_path = tmp_path / "RelaxedBulkDistances.json"
    bulk_path.write_text(
        '{\n  "Au": 2.9438692873330377,\n  "Pd": 2.793334815267328\n}\n',
        encoding="utf-8",
    )

    assert _load_bulk_distances(bulk_path) == {
        "Au": 2.9438692873330377,
        "Pd": 2.793334815267328,
    }


def test_add_molecule_from_files_anchors_and_preserves_extxyz_metadata(tmp_path):
    structure_path = tmp_path / "surface.extxyz"
    molecule_path = tmp_path / "molecule.xyz"
    output_path = tmp_path / "output" / "adsorbed.extxyz"
    structure_path.write_text(
        '1\nLattice="5 0 0 0 5 0 0 0 5" '
        "Properties=species:S:1:pos:R:3\nAu 0 0 0\n",
        encoding="utf-8",
    )
    molecule_path.write_text(
        "2\nmolecule\nH 10 0 0\nO 11 0 0\n",
        encoding="utf-8",
    )

    add_molecule_from_files(
        structure_path,
        molecule_path,
        output_path,
        site=np.array([0.0, 0.0, 0.0]),
        direction=np.array([0.0, 0.0, 1.0]),
        distance=2.0,
        anchor_index=1,
    )

    elements, coords = read_xyz(output_path)
    assert elements == ["Au", "H", "O"]
    np.testing.assert_allclose(
        coords,
        [[0.0, 0.0, 0.0], [-1.0, 0.0, 2.0], [0.0, 0.0, 2.0]],
    )
    assert 'Lattice="5 0 0 0 5 0 0 0 5"' in output_path.read_text(
        encoding="utf-8"
    ).splitlines()[1]


def test_write_site_markers_includes_lae_classifications(tmp_path):
    elements = ["Au", "Pd"]
    coords = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
    sites = [
        AdsorptionSite(
            "atop",
            np.array([0.0, 0.0, 0.0]),
            (0,),
            1.0,
            "Au",
            "shell",
        ),
        AdsorptionSite(
            "bridge",
            np.array([0.5, 0.0, 0.0]),
            (0, 1),
            2.0,
            "AuPd",
            "mixed",
        ),
    ]
    marker_path = tmp_path / "sites_with_lae.extxyz"

    _write_site_markers(
        marker_path,
        elements,
        coords,
        sites,
        'Lattice="5 0 0 0 5 0 0 0 5"',
        {0: "shell", 1: "isolated"},
    )

    lines = marker_path.read_text(encoding="utf-8").splitlines()
    assert lines[2].split()[4:6] == ["shell", "0"]
    assert lines[3].split()[4:6] == ["isolated", "1"]
    assert lines[-1].split()[4:] == [
        "mixed",
        "3",
        "1",
        "2",
        "0",
        "2",
        "AuPd",
        "isolatedshell",
    ]


def test_site_finder_computes_fake_atom_coordinates_and_sgcn(tmp_path):
    elements = ["Au", "Pd"]
    coords = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
    sites = find_adsorption_sites(
        elements,
        coords,
        cutoff=1.1,
        site_cn_cutoff=3,
        dbulk={"Au": 2.0, "Pd": 2.0},
    )

    assert [site.type_name for site in sites] == ["atop", "atop", "bridge"]
    np.testing.assert_allclose(sites[-1].position, [0.5, 0.0, 0.0])
    assert sites[-1].sgcn == 0

    marker_path = tmp_path / "sites.extxyz"
    _write_site_markers(
        marker_path,
        elements,
        coords,
        sites,
        'Lattice="5 0 0 0 5 0 0 0 5"',
    )
    lines = marker_path.read_text(encoding="utf-8").splitlines()
    assert lines[0] == "5"
    assert "sgcn:R:1" in lines[1]
    assert "neighbour_composition:S:1" in lines[1]
    assert "surface_lae_composition:S:1" in lines[1]
    assert lines[-1].split()[4:] == [
        "NA",
        "-1",
        "1",
        "0",
        "0",
        "2",
        "AuPd",
        "NA2",
    ]
