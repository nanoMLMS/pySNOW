import numpy as np

from snow.misc.sagcn import (
    bridge_gcn,
    four_hollow_gcn,
    nanoalloy_agcn_calculator,
    three_hollow_gcn,
)


def test_atop_strained_gcn_averages_dbulk_for_each_bond():
    elements = ["Au", "Rh"]
    coords = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]])

    _, gcns = nanoalloy_agcn_calculator(
        elements,
        coords,
        cut_off=1.1,
        dbulk={"Au": 2.0, "Rh": 4.0},
    )

    np.testing.assert_allclose(gcns, [0.25, 0.25])


def test_bridge_strained_gcn_averages_species_distances():
    elements = ["Au", "Rh", "Au", "Rh"]
    coords = np.array(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [-1.0, 0.0, 0.0], [2.0, 0.0, 0.0]]
    )

    _, pairs, gcns = bridge_gcn(
        elements,
        coords,
        cut_off=1.01,
        thr_cn=3,
        dbulk={"Au": 2.0, "Rh": 4.0},
    )

    bridge_index = next(i for i, pair in enumerate(pairs) if set(pair) == {0, 1})
    np.testing.assert_allclose(gcns[bridge_index], 6.0 / 18.0)


def test_three_hollow_strained_gcn_averages_species_distances():
    root_three = np.sqrt(3.0) / 2.0
    elements = ["Au", "Rh", "Au", "Rh", "Au", "Rh"]
    coords = np.array(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.5, root_three, 0.0],
            [-1.0, 0.0, 0.0],
            [2.0, 0.0, 0.0],
            [0.5, root_three + 1.0, 0.0],
        ]
    )

    _, triplets, gcns = three_hollow_gcn(
        elements,
        coords,
        cut_off=1.01,
        thr_cn=4,
        dbulk={"Au": 2.0, "Rh": 4.0},
    )

    assert triplets == [[0, 1, 2]]
    np.testing.assert_allclose(gcns, [9.0 / 22.0])


def test_four_hollow_strained_gcn_averages_species_distances():
    offset = np.sqrt(0.5)
    elements = ["Au", "Rh", "Au", "Rh", "Rh", "Au", "Au", "Rh"]
    coords = np.array(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [1.0, 1.0, 0.0],
            [0.0, 1.0, 0.0],
            [-offset, -offset, 0.0],
            [1.0 + offset, -offset, 0.0],
            [1.0 + offset, 1.0 + offset, 0.0],
            [-offset, 1.0 + offset, 0.0],
        ]
    )

    _, fourplets, gcns = four_hollow_gcn(
        elements,
        coords,
        cut_off=1.01,
        thr_cn=4,
        extended_cutoff=1.5,
        dbulk={"Au": 2.0, "Rh": 4.0},
    )

    fourplet_index = next(
        i for i, fourplet in enumerate(fourplets) if fourplet == [0, 1, 2, 3]
    )
    np.testing.assert_allclose(gcns[fourplet_index], 12.0 / 26.0)
