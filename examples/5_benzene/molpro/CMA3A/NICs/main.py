from concordantmodes.options import Options
import numpy as np
from numpy.linalg import norm
from scipy.linalg import block_diag

options_kwargs = {
    "cluster_profile": "sapelo2_hfslab",
    "program_c": "molpro",
    "program_b": "molpro",
    "program_a": "molpro",
    "energy_regex_a": r"\(T\) total energy\s+(\-\d+\.\d+)",
    "energy_regex_b": r"!MP2 total energy\s*\s+(\-\d+\.\d+)",
    "energy_regex_c": r"!?Reference energy\s*\s+(\-\d+\.\d+)",
    "cart_insert_c": 7,
    "cart_insert_b": 7,
    "cart_insert_a": 7,
    "success_regex_a": r"Molpro calculation terminated",
    "success_regex_b": r"Molpro calculation terminated",
    "success_regex_c": r"Molpro calculation terminated",
    "man_proj": True,
    "coords": "Custom",
    "off_diag": 3,
    "Omega_tol": 10.0,
}
options_obj = Options(**options_kwargs)


def normalize(mat):
    return 1 / norm(mat, axis=0) * mat


HA_str = normalize(
    np.array(
        [
            [1, 1, 1, 1, 1, 1],
            [1, -1, 1, -1, 1, -1],
            [2, 1, -1, -2, -1, 1],
            [0, 1, 1, 0, -1, -1],
            [2, -1, -1, 2, -1, -1],
            [0, 1, -1, 0, 1, -1],
        ]
    ).T
)

CH_str = normalize(
    np.array(
        [
            [1, 1, 1, 1, 1, 1],
            [1, -1, 1, -1, 1, -1],
            [2, 1, -1, -2, -1, 1],
            [0, 1, 1, 0, -1, -1],
            [2, -1, -1, 2, -1, -1],
            [0, 1, -1, 0, 1, -1],
        ]
    ).T
)

HA_ang = normalize(
    np.array(
        [
            [1, -1, 1, -1, 1, -1],
            [2, -1, -1, 2, -1, -1],
            [0, 1, -1, 0, 1, -1],
        ]
    ).T
)

CH_ang = normalize(
    np.array(
        [
            [1, -1, 1, -1, 1, -1, 1, -1, 1, -1, 1, -1],
            [1, -1, -1, 1, 1, -1, -1, 1, 1, -1, -1, 1],
            [2, -2, 1, -1, -1, 1, -2, 2, -1, 1, 1, -1],
            [0, 0, 1, -1, 1, -1, 0, 0, -1, 1, -1, 1],
            [2, -2, -1, 1, -1, 1, 2, -2, -1, 1, -1, 1],
            [0, 0, 1, -1, -1, 1, 0, 0, 1, -1, -1, 1],
        ]
    ).T
)

tor = normalize(
    np.array(
        [
            [1, -1, 1, -1, 1, -1],
            [1, 0, -1, 1, 0, -1],
            [-1, 2, -1, -1, 2, -1],
        ]
    ).T
)

oop = normalize(
    np.array(
        [
            [1, 1, 1, 1, 1, 1],
            [1, -1, 1, -1, 1, -1],
            [2, 1, -1, -2, -1, 1],
            [0, 1, 1, 0, -1, -1],
            [2, -1, -1, 2, -1, -1],
            [0, 1, -1, 0, 1, -1],
        ]
    ).T
)

Proj = block_diag(HA_str, CH_str, HA_ang, CH_ang, tor, oop)

sym_sort = np.array(
    [
        [0, 6],  # a1g
        [15],  # a2g
        [24],  # a2u
        [7, 12],  # b1u
        [21, 25],  # b2g
        [1, 16],  # b2u
        [26, 27],  # e1g
        [2, 3, 8, 9, 17, 18],  # e1u
        [4, 5, 10, 11, 13, 14, 19, 20],  # e2g
        [22, 23, 28, 29],  # e2u
    ],
    dtype=object,
)

# 3. call Concordant Modes Program
from concordantmodes.cma import ConcordantModes

CMA_obj = ConcordantModes(options_obj, proj=Proj)
CMA_obj.run(sym_sort=sym_sort)
