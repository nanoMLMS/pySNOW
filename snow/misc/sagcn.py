from __future__ import annotations

import numpy as np
from snow.descriptors.coordination import coordination_number
from snow.descriptors.utils import (
    nearest_neighbours,
    pair_list,
    pbc_distance,
    progress_bar,
)


def _require_dbulk(el: list[str], dbulk: dict[str, float] | None) -> dict[str, float]:
    if dbulk is None:
        raise ValueError(
            "Please provide bulk nn distances (dbulk) to compute the strained GCN!"
        )
    if not isinstance(dbulk, dict):
        raise TypeError("dbulk must be a dictionary of element symbols to distances")
    missing = sorted(set(el).difference(dbulk))
    if missing:
        raise ValueError(
            f"Missing bulk nn distances in dbulk for elements: {', '.join(missing)}"
        )
    return dbulk


def _pairwise_bulk_weight(
    el: list[str],
    coords: np.ndarray,
    first: int,
    second: int,
    dbulk: dict[str, float],
    pbc: bool | None,
    box: np.ndarray | None,
) -> float:
    distance = (
        pbc_distance(coords[first], coords[second], box)
        if pbc
        else np.linalg.norm(coords[first] - coords[second])
    )
    mean_bulk_distance = (dbulk[el[first]] + dbulk[el[second]]) / 2.0
    return mean_bulk_distance / distance


def nanoalloy_agcn_calculator(
    el: list[str],
    coords: np.ndarray,
    cut_off: float,
    dbulk: dict[str, float],
    cn_max: float = 12.0,
    pbc: bool = False,
    box: np.ndarray | None = None,
    thr_cn: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Calculate atop GCN with pair-averaged bulk reference distances."""
    bulk_distances = _require_dbulk(el, dbulk)
    neigh_list, coord_numbers = coordination_number(
        coords, cut_off, neigh_list=True, pbc=pbc, box=box
    )
    sites = []
    agcn = []

    for i, atom_neighbors in enumerate(neigh_list):
        if thr_cn is not None and coord_numbers[i] >= thr_cn:
            continue
        sites.append(coords[i])

        sgcn = sum(
            _pairwise_bulk_weight(
                el, coords, nb, nnb, bulk_distances, pbc, box
            )
            for nb in atom_neighbors
            for nnb in neigh_list[nb]
        )
        agcn.append(sgcn / cn_max)

    return np.asarray(sites), np.asarray(agcn)


def bridge_gcn(
    el: list[str],
    coords: np.ndarray,
    cut_off: float,
    thr_cn: int,
    dbulk: dict[str, float],
    cn_max: float = 18.0,
    phantom: bool = True,
    pbc: bool = False,
    box: np.ndarray | None = None,
) -> tuple:
    """Find bridge sites and calculate GCN with pair-averaged bulk distances."""
    bulk_distances = _require_dbulk(el, dbulk)
    pairs = pair_list(coords=coords, cut_off=cut_off, pbc=pbc, box=box)
    neigh_list, coord_numbers = coordination_number(
        coords, cut_off, neigh_list=True, pbc=pbc, box=box
    )
    bgcns = []
    sites = []
    pairs_return = []

    for pair in pairs:
        if not (
            coord_numbers[pair[0]] < thr_cn
            and coord_numbers[pair[1]] < thr_cn
        ):
            continue
        pairs_return.append(pair)
        neighbors = np.unique(
            np.concatenate((neigh_list[pair[0]], neigh_list[pair[1]]))
        )
        sgcn = sum(
            _pairwise_bulk_weight(
                el, coords, nb, nnb, bulk_distances, pbc, box
            )
            for nb in neighbors
            for nnb in neigh_list[nb]
        )
        self_sgcn = sum(
            _pairwise_bulk_weight(
                el, coords, nb, nnb, bulk_distances, pbc, box
            )
            for nb in pair
            for nnb in neigh_list[nb]
        )
        bgcns.append((sgcn - self_sgcn) / cn_max)

        if phantom:
            sites.append((coords[pair[0]] + coords[pair[1]]) / 2.0)

    if phantom:
        return np.asarray(sites), pairs_return, bgcns
    return pairs_return, bgcns


def three_hollow_gcn(
    el: list[str],
    coords: np.ndarray,
    cut_off: float,
    thr_cn: int,
    dbulk: dict[str, float],
    phantom: bool = True,
    cn_max: float = 22.0,
    pbc: bool | None = None,
    box: np.ndarray | None = None,
) -> tuple:
    """Find three-hollow sites and calculate pair-averaged strained GCN."""
    bulk_distances = _require_dbulk(el, dbulk)
    triplets = []
    sites = []
    th_gcns = []
    pairs = pair_list(coords=coords, cut_off=cut_off, pbc=pbc, box=box)
    neigh_list, coord_numbers = coordination_number(
        coords, cut_off, neigh_list=True, pbc=pbc, box=box
    )

    for i, pair in enumerate(pairs):
        if len(pairs) > 1:
            progress_bar(i, len(pairs) - 1, 50)
        if not (
            coord_numbers[pair[0]] < thr_cn
            and coord_numbers[pair[1]] < thr_cn
        ):
            continue
        common_neighbors = np.intersect1d(
            neigh_list[pair[0]], neigh_list[pair[1]], assume_unique=True
        )
        for common_neighbor in common_neighbors:
            if (
                common_neighbor == pair[0]
                or common_neighbor == pair[1]
                or coord_numbers[common_neighbor] >= thr_cn
            ):
                continue
            triplet = sorted([pair[0], pair[1], common_neighbor])
            if triplet in triplets:
                continue

            triplets.append(triplet)
            sites.append(np.mean(coords[triplet], axis=0))
            neighbors = np.unique(
                [
                    neighbor
                    for atom in triplet
                    for neighbor in neigh_list[atom]
                ]
            )
            sgcn = sum(
                _pairwise_bulk_weight(
                    el, coords, nb, nnb, bulk_distances, pbc, box
                )
                for nb in neighbors
                for nnb in neigh_list[nb]
            )
            self_sgcn = sum(
                _pairwise_bulk_weight(
                    el, coords, nb, nnb, bulk_distances, pbc, box
                )
                for nb in triplet
                for nnb in neigh_list[nb]
            )
            th_gcns.append((sgcn - self_sgcn) / cn_max)

    if phantom:
        return np.asarray(sites), triplets, th_gcns
    return triplets, th_gcns


def four_hollow_gcn(
    el: list[str],
    coords: np.ndarray,
    cut_off: float,
    thr_cn: int,
    dbulk: dict[str, float],
    extended_cutoff: float | None = None,
    phantom: bool = True,
    cn_max: float = 26.0,
    pbc: bool = False,
    box: np.ndarray | None = None,
) -> tuple:
    """Find four-hollow sites and calculate pair-averaged strained GCN."""
    bulk_distances = _require_dbulk(el, dbulk)
    fourplets = []
    sites = []
    fh_gcns = []
    pairs = pair_list(coords=coords, cut_off=cut_off, pbc=pbc, box=box)
    neigh_list, coord_numbers = coordination_number(
        coords, cut_off, neigh_list=True, pbc=pbc, box=box
    )
    if extended_cutoff is None:
        extended_cutoff = 1.3 * cut_off
    second_neighbors = nearest_neighbours(
        coords=coords, cut_off=extended_cutoff, pbc=pbc, box=box
    )

    current = 0
    total = len(pairs) * (len(pairs) - 1) / 2
    for j in range(len(pairs)):
        for k in range(j):
            progress_bar(current, total)
            current += 1
            indices = [
                pairs[j][0],
                pairs[j][1],
                pairs[k][0],
                pairs[k][1],
            ]
            if any(coord_numbers[index] >= thr_cn for index in indices):
                continue
            if len(set(indices)) != 4:
                continue

            common_neighbors = np.intersect1d(
                second_neighbors[indices[0]],
                second_neighbors[indices[1]],
                assume_unique=True,
            )
            if (
                indices[2] not in common_neighbors
                or indices[3] not in common_neighbors
            ):
                continue

            fourplet = sorted(indices)
            if fourplet in fourplets:
                continue
            fourplets.append(fourplet)
            sites.append(np.mean(coords[fourplet], axis=0))
            neighbors = np.unique(
                [
                    neighbor
                    for atom in fourplet
                    for neighbor in neigh_list[atom]
                ]
            )
            sgcn = sum(
                _pairwise_bulk_weight(
                    el, coords, nb, nnb, bulk_distances, pbc, box
                )
                for nb in neighbors
                for nnb in neigh_list[nb]
            )
            self_sgcn = sum(
                _pairwise_bulk_weight(
                    el, coords, nb, nnb, bulk_distances, pbc, box
                )
                for nb in fourplet
                for nnb in neigh_list[nb]
            )
            fh_gcns.append((sgcn - self_sgcn) / cn_max)

    if phantom:
        return np.asarray(sites), fourplets, fh_gcns
    return fourplets, fh_gcns
