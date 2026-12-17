from snow.misc.surface_lae import main


def test_surface_lae_cli_writes_default_extxyz_with_surface_analysis(tmp_path):
    input_path = tmp_path / "sample.xyz"
    input_path.write_text(
        '4\nLattice="4 0 0 0 4 0 0 0 4" Properties=species:S:1:pos:R:3\n'
        "Au 0 0 0\nAg 1 0 0\nAu 2 0 0\nAg 3 0 0\n",
        encoding="utf-8",
    )

    output_path = main(
        [
            str(input_path),
            "--cutoff",
            "1.1",
            "--surface-cn-cutoff",
            "2",
        ]
    )

    assert output_path == tmp_path / "surface_lae_sample.extxyz"
    output_lines = output_path.read_text(encoding="utf-8").splitlines()
    assert output_lines[0] == "4"
    assert 'Lattice="4 0 0 0 4 0 0 0 4"' in output_lines[1]
    assert "Properties=" in output_lines[1]
    assert "surface_lae_classification:S:1" in output_lines[1]
    assert "lae_classification_number:I:1" in output_lines[1]
    assert "surface_lae_classification=isolated" not in output_lines[1]
    assert "lae_classification_codes=" in output_lines[1]
    assert output_lines[2].split() == [
        "Au",
        "0",
        "0",
        "0",
        "1",
        "0",
        "1",
        "1",
        "isolated",
        "1",
    ]

    custom_output = tmp_path / "chosen.extxyz"
    assert main(
        [
            str(input_path),
            "--cutoff",
            "1.1",
            "--surface-cn-cutoff",
            "2",
            "--output",
            str(custom_output),
        ]
    ) == custom_output
    assert custom_output.is_file()

    plotted_output = tmp_path / "plotted.extxyz"
    main(
        [
            str(input_path),
            "--cutoff",
            "1.1",
            "--surface-cn-cutoff",
            "2",
            "--output",
            str(plotted_output),
            "--plot",
        ]
    )
    assert (tmp_path / "plotted_classification.png").is_file()
