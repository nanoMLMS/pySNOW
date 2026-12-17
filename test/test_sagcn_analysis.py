from snow.misc.sagcn_analysis import _histogram_category, main


def test_histogram_category_uses_all_site_atoms():
    elements = ["Au", "Au", "Pd", "Pd"]

    assert _histogram_category(elements, [0, 1]) == "Au"
    assert _histogram_category(elements, [2, 3]) == "Pd"
    assert _histogram_category(elements, [0, 2]) == "Mixed"
    assert _histogram_category(elements, [0, 1, 2]) == "Mixed"


def test_sagcn_analysis_writes_site_atoms_and_histograms(tmp_path):
    input_path = tmp_path / "AuPd.xyz"
    input_path.write_text(
        '2\nLattice="5 0 0 0 5 0 0 0 5" '
        "Properties=species:S:1:pos:R:3\n"
        "Au 0 0 0\nPd 1 0 0\n",
        encoding="utf-8",
    )

    output_path = main(
        [
            str(input_path),
            "--cutoff",
            "1.1",
            "--surface-cn-cutoff",
            "3",
            "--site-cn-cutoff",
            "3",
            "--dbulk",
            '{"Au": 2, "Pd": 2}',
            "--bins",
            "5",
        ]
    )

    assert output_path == tmp_path / "AuPd_sagcn.extxyz"
    lines = output_path.read_text(encoding="utf-8").splitlines()
    assert lines[0] == "5"
    assert 'Lattice="5 0 0 0 5 0 0 0 5"' in lines[1]
    assert "adsorption_site_type:I:1" in lines[1]
    assert "sgcn:R:1" in lines[1]
    assert "chemical_ordering:S:1" in lines[1]

    fake_atoms = [line.split() for line in lines[4:]]
    assert [atom[10] for atom in fake_atoms] == ["0", "0", "1"]
    assert [atom[11] for atom in fake_atoms] == ["0.1666666667", "0.1666666667", "0"]
    assert [atom[12] for atom in fake_atoms] == ["Au", "Pd", "AuPd"]
    assert (tmp_path / "AuPd_sagcn_surface_lae.png").is_file()
    for site_type in ("atop", "bridge", "three_hollow", "four_hollow"):
        assert (tmp_path / f"AuPd_sagcn_{site_type}_sgcn.png").is_file()
