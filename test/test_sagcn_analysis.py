from snow.misc.sagcn_analysis import (
    _configuration_tick_positions,
    _histogram_category,
    _plot_lae_histogram,
    main,
)


def test_histogram_category_uses_all_site_atoms():
    elements = ["Au", "Au", "Pd", "Pd"]

    assert _histogram_category(elements, [0, 1]) == "Au"
    assert _histogram_category(elements, [2, 3]) == "Pd"
    assert _histogram_category(elements, [0, 2]) == "Mixed"
    assert _histogram_category(elements, [0, 1, 2]) == "Mixed"


def test_configuration_axis_uses_sparse_major_ticks_and_all_minor_ticks():
    major_ticks, minor_ticks = _configuration_tick_positions(100)

    assert major_ticks.tolist() == list(range(0, 100, 10))
    assert minor_ticks.tolist() == list(range(100))


def test_lae_histogram_stacks_counts_by_species(monkeypatch, tmp_path):
    import matplotlib.pyplot as plt

    calls = []
    original_bar = plt.bar

    def recording_bar(x, height, **kwargs):
        calls.append(
            (list(x), list(height), list(kwargs.get("bottom", [0] * len(height))))
        )
        return original_bar(x, height, **kwargs)

    monkeypatch.setattr(plt, "bar", recording_bar)
    output_path = tmp_path / "analysis.extxyz"

    plot_path = _plot_lae_histogram(
        {
            "Au": [("shell", 0), ("shell", 1), ("pure", 0)],
            "Pd": [("shell", 0), ("mixed", 1)],
        },
        output_path,
    )

    assert plot_path == tmp_path / "analysis_surface_lae.pdf"
    assert plot_path.is_file()
    assert calls == [
        (["shell", "isolated", "pure", "mixed"], [2, 0, 1, 0], [0, 0, 0, 0]),
        (["shell", "isolated", "pure", "mixed"], [1, 0, 0, 1], [2, 0, 1, 0]),
    ]


def test_sagcn_analysis_writes_site_atoms_and_histograms(tmp_path):
    input_path = tmp_path / "AuPd.xyz"
    output_dir = tmp_path / "analysis_output"
    input_path.write_text(
        '2\nLattice="5 0 0 0 5 0 0 0 5" '
        "Properties=species:S:1:pos:R:3\n"
        "Au 0 0 0\nPd 1 0 0\n"
        '2\nLattice="6 0 0 0 6 0 0 0 6" '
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
            "--output-dir",
            str(output_dir),
        ]
    )

    assert output_path == output_dir / "AuPd_sagcn.extxyz"
    lines = output_path.read_text(encoding="utf-8").splitlines()
    cursor = 0
    for lattice in (
        'Lattice="5 0 0 0 5 0 0 0 5"',
        'Lattice="6 0 0 0 6 0 0 0 6"',
    ):
        assert lines[cursor] == "5"
        assert lattice in lines[cursor + 1]
        assert "adsorption_site_type:I:1" in lines[cursor + 1]
        assert "sgcn:R:1" in lines[cursor + 1]
        assert "chemical_ordering:S:1" in lines[cursor + 1]

        fake_atoms = [
            line.split() for line in lines[cursor + 4 : cursor + 7]
        ]
        assert [atom[10] for atom in fake_atoms] == ["0", "0", "1"]
        assert [atom[11] for atom in fake_atoms] == [
            "0.1666666667",
            "0.1666666667",
            "0",
        ]
        assert [atom[12] for atom in fake_atoms] == ["Au", "Pd", "AuPd"]
        cursor += 7
    assert cursor == len(lines)

    assert (output_dir / "AuPd_sagcn_surface_lae.pdf").is_file()
    for site_type in ("atop", "bridge", "three_hollow", "four_hollow"):
        assert (output_dir / f"AuPd_sagcn_{site_type}_sgcn.pdf").is_file()
    for ordering, site_type in (
        ("Au", "atop"),
        ("Pd", "atop"),
        ("AuPd", "bridge"),
    ):
        assert (
            output_dir
            / f"AuPd_sagcn_{site_type}_{ordering}_sgcn_by_configuration.pdf"
        ).is_file()
    for species in ("Au", "Pd"):
        assert (
            output_dir
            / f"AuPd_sagcn_lae_{species}_by_configuration.pdf"
        ).is_file()
        assert (
            output_dir
            / f"AuPd_sagcn_lae_2d_{species}_counts.pdf"
        ).is_file()
