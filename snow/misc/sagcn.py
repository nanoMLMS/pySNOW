import numpy as np
from snow.descriptors.utils import pair_list, nearest_neighbours, pbc_distance
from snow.descriptors.coordination import coordination_number


def nanoalloy_agcn_calculator(el, coords, cut_off, cn_max = 12.0, strained: bool = False, pbc: bool = False, box = None, **kwargs):
    """
    Calculates the atop Generalized Coordination Number (GCN) for a site. The GCN is defined as the sum of the coordination numbers of the neighbors
    of each atom divided by the maximum typical coordination number in the specific system (cn_max).

    Parameters
    ----------
    coords : ndarray
        Array of the coordinates of the atoms forming the system.
    cut_off : float
        The cutoff distance for determining nearest neighbors.
    cn_max : float, default 12.0
        Maximum coordination number in the specific system (default is 12.0, ok for fcc materials).
    strained : bool, default False
        if True, computes the strained aGCN.
    pbc : bool, default False
        Whether to apply periodic boundary conditions. Defaults to False.
    box : np.ndarray, optional
        Simulation box size (either [Lx, Ly, Lz] or [[xmin, xmax], [ymin, ymax], [zmin, zmax]] or 3 cell vectors (shape (3,3) - slower)).
    kwargs :
        thr_cn: int, optional
            a threshold coordination number value. If provided, only atoms with coordination < thr_cn are considered for the GCN calculation
            (e.g. useful if you only want to consider surface atoms in your calculation)
        dbulk: dict, optional
            Equilibrium bulk distances for strained aGCN, has to be provided if strained is True.
            Provide these as a dictionary (e.g. {'Au': 4.09, 'Rh': 4.00})

    Returns
    -------
    sites : ndarray
        sites (atomic coordinates. If thr_cn is enabled, only coordinates of atoms selected by the coordination condition)
    gcns : ndarray
        Values of the atop GCN.
    """
    neigh_list, coord_numbers = coordination_number(coords, cut_off, neigh_list=True, pbc=pbc, box=box)
    n_atoms = len(coord_numbers)
    agcn = []
    sites=[]

    thr_cn = kwargs.get('thr_cn', None)
    dbulk = kwargs.get('dbulk', None)

    if strained and dbulk is None:
        raise ValueError('Please provide bulk nn distance (dbulk) to compute the strained edition of this function!')

    for i, atom_neighbors in enumerate(neigh_list):
        if thr_cn is not None and coord_numbers[i] >= thr_cn:
            continue
        sites.append(coords[i])
        
        if strained:
            sgcn=0
            for nb in neigh_list[i]:
                for nnb in neigh_list[nb]:
                    if pbc:
                        d_nb_nnb = pbc_distance(coords[nb], coords[nnb], box)
                    else:
                        d_nb_nnb= np.linalg.norm(coords[nb] - coords[nnb])

                    norm_distance = (dbulk[el[nb]] + dbulk[el[nnb]] )/2.
                    sgcn += norm_distance/d_nb_nnb

            agcn.append( sgcn/cn_max )
        else:
            agcn_i = sum(coord_numbers[neigh] for neigh in atom_neighbors)# - coord_numbers[i]
            agcn.append(agcn_i / cn_max)

    return np.array(sites), np.array(agcn)