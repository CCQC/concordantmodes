"""Tests for Symmetry.check_proj: symmetry adaptation and partner alignment
of user-supplied projection matrices (natural internal coordinates)."""

import contextlib
import io
import os
import shutil

import numpy as np
import pytest
from numpy.linalg import norm
from scipy.linalg import block_diag

pytest.importorskip("molsym")

from concordantmodes.cma import ConcordantModes  # noqa: E402
from concordantmodes.errors import CMAError  # noqa: E402
from concordantmodes.options import Options  # noqa: E402
from concordantmodes.symmetry import Symmetry  # noqa: E402
from concordantmodes.zmat import Zmat  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
BENZENE_ZMAT = os.path.join(HERE, "ref_data", "check_proj", "benzene_zmat")
AMMONIA_ZMAT = os.path.join(
    HERE, "ref_data", "symmetry_test", "c3v_ammonia_zmat_custom"
)


def _normalize(m):
    return 1 / norm(m, axis=0) * m


def benzene_nics():
    """The hand-built benzene NICs of examples/5_benzene/molpro/CMA3A/NICs."""
    ring = [
        [1, 1, 1, 1, 1, 1],
        [1, -1, 1, -1, 1, -1],
        [2, 1, -1, -2, -1, 1],
        [0, 1, 1, 0, -1, -1],
        [2, -1, -1, 2, -1, -1],
        [0, 1, -1, 0, 1, -1],
    ]
    ha_str = _normalize(np.array(ring).T)
    ch_str = _normalize(np.array(ring).T)
    ha_ang = _normalize(
        np.array(
            [[1, -1, 1, -1, 1, -1], [2, -1, -1, 2, -1, -1], [0, 1, -1, 0, 1, -1]]
        ).T
    )
    ch_ang = _normalize(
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
    tor = _normalize(
        np.array(
            [[1, -1, 1, -1, 1, -1], [1, 0, -1, 1, 0, -1], [-1, 2, -1, -1, 2, -1]]
        ).T
    )
    oop = _normalize(np.array(ring).T)
    proj = block_diag(ha_str, ch_str, ha_ang, ch_ang, tor, oop)
    sym_sort = [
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
    ]
    return proj, sym_sort


def make_symmetry(zmat_path, proj):
    options = Options(coords="Custom", man_proj=True, log_file="")
    zmat = Zmat(options)
    with contextlib.redirect_stdout(io.StringIO()):
        zmat.run(zmat_path)
    return Symmetry(zmat, options, proj)


@pytest.fixture
def benzene():
    proj, sym_sort = benzene_nics()
    return make_symmetry(BENZENE_ZMAT, proj), proj, sym_sort


def invariant_matrix(P, seed=0):
    """A random symmetric matrix of the primitives with the full symmetry."""
    rng = np.random.default_rng(seed)
    A = rng.normal(size=P.shape[1:])
    A = A + A.T
    return sum(P[s].T @ A @ P[s] for s in range(len(P))) / len(P)


def rep(P, U):
    return np.einsum("ai,sij,jb->sab", np.linalg.pinv(U), P, U)


# ----------------------------------------------------------------------------
# benzene (D6h): the NICs of the example are symmetry adapted, not aligned
# ----------------------------------------------------------------------------
def test_benzene_nics_misaligned_pairs_are_reported(benzene):
    sym, proj, sym_sort = benzene
    with pytest.raises(CMAError) as err:
        sym.check_proj(proj, sym_sort)
    msg = str(err.value)
    assert "not aligned" in msg
    for irrep in ("E_1u", "E_2g", "E_2u"):
        assert irrep in msg
    # the aligned sets are not listed, nor the lone E1g pair (harmless)
    assert "[8, 9]" not in msg and "[10, 11]" not in msg
    assert "E_1g" not in msg


def partner_structure_holds(sym, U, block):
    """F = f (x) I in the block for a point-group-invariant F."""
    F = U.T @ invariant_matrix(sym._ic_operation_matrices()) @ U
    xs = [p[0] for p in block.partner_sets]
    ys = [p[1] for p in block.partner_sets]
    return np.allclose(F[np.ix_(xs, ys)], 0, atol=1e-10) and np.allclose(
        F[np.ix_(xs, xs)], F[np.ix_(ys, ys)], atol=1e-10
    )


def test_lone_pair_off_convention_only_warns(benzene, caplog):
    """Benzene's E1g block is a single pair: it differs from MolSym's
    convention, but has no other pair to couple to."""
    sym, proj, sym_sort = benzene
    mixed = sym.check_proj(proj, sym_sort, align=True).proj
    mixed[:, [26, 27]] = proj[:, [26, 27]]  # put the original E1g pair back
    with caplog.at_level("WARNING", logger="concordantmodes.symmetry"):
        result = sym.check_proj(mixed, sym_sort)
    assert not result.changed and np.array_equal(result.proj, mixed)
    assert len(result.warnings) == 1
    assert "E_1g" in result.warnings[0] and "only E_1g set" in result.warnings[0]
    assert "only E_1g set" in caplog.text
    e1g = next(b for b in result.blocks if b.irrep == "E_1g")
    assert e1g.consistent and e1g.misalignment[0] > 1


def test_block_rotated_alike_only_warns(benzene):
    """Every E2g pair rotated by the same matrix: the pairs still agree with
    one another, so F keeps its partner structure; only a warning."""
    sym, proj, sym_sort = benzene
    aligned = sym.check_proj(proj, sym_sort, align=True).proj
    c, s = np.cos(0.5), np.sin(0.5)
    rot = np.array([[c, -s], [s, c]])
    rotated = aligned.copy()
    e2g_sets = [[4, 5], [10, 11], [13, 14], [19, 20]]
    for pset in e2g_sets:
        rotated[:, pset] = aligned[:, pset] @ rot
    result = sym.check_proj(rotated, sym_sort)
    e2g = next(b for b in result.blocks if b.irrep == "E_2g")
    assert e2g.consistent and all(m > 0.1 for m in e2g.misalignment)
    assert len(result.warnings) == 1
    assert "all 4 E_2g sets transform alike" in result.warnings[0]
    assert partner_structure_holds(sym, rotated, e2g)
    # align puts them back into MolSym's convention
    back = sym.check_proj(rotated, sym_sort, align=True).proj
    assert np.allclose(back[:, sum(e2g_sets, [])], aligned[:, sum(e2g_sets, [])])


def test_one_pair_rotated_differently_is_an_error(benzene):
    sym, proj, sym_sort = benzene
    aligned = sym.check_proj(proj, sym_sort, align=True).proj
    c, s = np.cos(0.5), np.sin(0.5)
    bad = aligned.copy()
    bad[:, [10, 11]] = aligned[:, [10, 11]] @ np.array([[c, -s], [s, c]])
    with pytest.raises(CMAError, match=r"partner sets of E_2g do not all transform"):
        sym.check_proj(bad, sym_sort)
    result = sym.check_proj(bad, sym_sort, align=True)
    e2g = next(b for b in result.blocks if b.irrep == "E_2g")
    assert not e2g.consistent
    assert not partner_structure_holds(sym, bad, e2g)
    assert partner_structure_holds(sym, result.proj, e2g)


def test_benzene_nics_align_matches_molsym_matrices(benzene):
    sym, proj, sym_sort = benzene
    result = sym.check_proj(proj, sym_sort, align=True)
    assert result.changed
    P = sym._ic_operation_matrices()
    degenerate = [b for b in result.blocks if b.degeneracy == 2]
    assert [b.irrep for b in degenerate] == ["E_1g", "E_1u", "E_2g", "E_2u"]
    for block in degenerate:
        R = sym.symtext.irrep_mats[block.irrep]
        for pset, S in zip(block.partner_sets, block.transforms):
            assert np.allclose(rep(P, result.proj[:, pset]), R, atol=1e-10)
            assert np.allclose(S.T @ S, np.eye(2), atol=1e-10)


def test_benzene_align_keeps_each_block_span(benzene):
    sym, proj, sym_sort = benzene
    new = sym.check_proj(proj, sym_sort, align=True).proj
    assert np.allclose(new.T @ new, np.eye(new.shape[1]), atol=1e-10)
    for block in sym_sort:
        old_b, new_b = proj[:, block], new[:, block]
        # same span: projecting the new columns on the old ones loses nothing
        assert np.allclose(old_b @ (old_b.T @ new_b), new_b, atol=1e-10)


def test_benzene_aligned_invariant_matrix_has_partner_structure(benzene):
    """After alignment F = f (x) I_2 in every E block: no coupling between
    partners and the same block for each partner (Schur's lemma)."""
    sym, proj, sym_sort = benzene
    result = sym.check_proj(proj, sym_sort, align=True)
    P = sym._ic_operation_matrices()
    F_prim = invariant_matrix(P)
    for U, expect_structure in ((proj, False), (result.proj, True)):
        F = U.T @ F_prim @ U
        ok = True
        for block in result.blocks:
            if block.degeneracy != 2 or len(block.partner_sets) < 2:
                continue
            xs = [p[0] for p in block.partner_sets]
            ys = [p[1] for p in block.partner_sets]
            ok &= np.allclose(F[np.ix_(xs, ys)], 0, atol=1e-10)
            ok &= np.allclose(F[np.ix_(xs, xs)], F[np.ix_(ys, ys)], atol=1e-10)
        assert ok == expect_structure


def test_benzene_aligned_proj_passes_check(benzene):
    sym, proj, sym_sort = benzene
    aligned = sym.check_proj(proj, sym_sort, align=True).proj
    result = sym.check_proj(aligned, sym_sort)
    assert not result.changed
    assert all(m < 1e-8 for b in result.blocks for m in b.misalignment)
    assert np.array_equal(result.proj, aligned)


def test_benzene_blocks_inferred_without_sym_sort(benzene):
    sym, proj, sym_sort = benzene
    result = sym.check_proj(proj, align=True)
    assert sorted(map(sorted, result.sym_sort)) == sorted(map(sorted, sym_sort))
    labels = {b.irrep: sorted(b.columns) for b in result.blocks}
    assert labels["E_2g"] == [4, 5, 10, 11, 13, 14, 19, 20]
    assert labels["A_2u"] == [24]


def test_nested_sym_sort_gives_same_partner_sets(benzene):
    sym, proj, sym_sort = benzene
    nested = [b if len(b) < 4 else [b[0::2], b[1::2]] for b in sym_sort]
    nested[6] = [[26], [27]]
    flat = sym.check_proj(proj, sym_sort, align=True)
    nest = sym.check_proj(proj, nested, align=True)
    assert np.allclose(flat.proj, nest.proj)
    assert [b.partner_sets for b in flat.blocks] == [
        b.partner_sets for b in nest.blocks
    ]


# ----------------------------------------------------------------------------
# benzene: proj or sym_sort without the symmetry they claim
# ----------------------------------------------------------------------------
def test_column_mixing_two_irreps_is_rejected(benzene):
    sym, proj, sym_sort = benzene
    bad = proj.copy()
    c, s = np.cos(0.3), np.sin(0.3)
    bad[:, [0, 7]] = proj[:, [0, 7]] @ np.array([[c, -s], [s, c]])  # A1g with B1u
    with pytest.raises(CMAError, match="not closed under the symmetry operation"):
        sym.check_proj(bad, sym_sort)
    with pytest.raises(CMAError, match="column 0 is not a symmetry-adapted"):
        sym.check_proj(bad)


def test_column_in_the_wrong_block_is_rejected(benzene):
    sym, proj, sym_sort = benzene
    bad = [list(b) for b in sym_sort]
    bad[0] = [0, 15]  # A1g block given the A2g column
    bad[1] = [6]
    with pytest.raises(CMAError, match="more than one irrep"):
        sym.check_proj(proj, bad)


def test_partners_from_different_sets_are_rejected(benzene):
    sym, proj, sym_sort = benzene
    bad = [list(b) for b in sym_sort]
    bad[8] = [4, 10, 5, 11, 13, 14, 19, 20]  # pairs (4, 10) and (5, 11)
    with pytest.raises(CMAError, match="not one set of E_2g partner functions"):
        sym.check_proj(proj, bad)


def test_sym_sort_must_cover_every_column_once(benzene):
    sym, proj, sym_sort = benzene
    with pytest.raises(CMAError, match="missing: \\[24\\]"):
        sym.check_proj(proj, [b for b in sym_sort if b != [24]])
    with pytest.raises(CMAError, match="repeated: \\[0\\]"):
        sym.check_proj(proj, sym_sort + [[0]])


def test_proj_with_wrong_number_of_rows_is_rejected(benzene):
    sym, proj, sym_sort = benzene
    with pytest.raises(CMAError, match="one row per primitive"):
        sym.check_proj(proj[:-1], sym_sort)


# ----------------------------------------------------------------------------
# other point groups
# ----------------------------------------------------------------------------
def orbit_nics(P, c3, seeds):
    """(1,1,1), (2,-1,-1), (0,1,-1) combinations over the C3 orbit of each
    seed primitive; the E pairs of different orbits are then aligned."""
    n = P.shape[1]
    cols = []
    for i in seeds:
        e = np.eye(n)[i]
        orbit = [e, P[c3] @ e, P[c3] @ P[c3] @ e]
        for w in ([1, 1, 1], [2, -1, -1], [0, 1, -1]):
            v = sum(wk * ok for wk, ok in zip(w, orbit))
            cols.append(v / norm(v))
    return np.array(cols).T


def c3_index(sym):
    return next(
        s for s, el in enumerate(sym.symtext.symels) if el.symbol.startswith("C_3")
    )


def test_ammonia_c3v_orbit_nics_are_aligned_and_misalignment_found():
    sym = make_symmetry(AMMONIA_ZMAT, np.eye(9))
    sym.symtext = sym._make_symtext()
    P = sym._ic_operation_matrices()
    proj = orbit_nics(P, c3_index(sym), seeds=[0, 3, 6])  # stretches, bends, oop
    sym_sort = [[0, 3, 6], [1, 2, 4, 5, 7, 8]]
    result = sym.check_proj(proj, sym_sort, align=True)
    assert [b.irrep for b in result.blocks][1].startswith("E")
    # rotate the bend pair: the check finds it and align undoes the mixing
    c, s = np.cos(0.7), np.sin(0.7)
    bad = result.proj.copy()
    bad[:, [4, 5]] = result.proj[:, [4, 5]] @ np.array([[c, -s], [s, c]])
    with pytest.raises(CMAError, match=r"partner set \[4, 5\]"):
        sym.check_proj(bad, sym_sort)
    fixed = sym.check_proj(bad, sym_sort, align=True).proj
    assert np.allclose(fixed, result.proj, atol=1e-10)


def test_c3h_complex_pair_is_aligned_to_first_set(tmp_path):
    """C3h has complex E irreps in MolSym; the real pair is aligned to the
    first partner set of its block."""
    r, h = 2.6, 1.8
    ang = np.deg2rad([90, 210, 330])
    oxy = [[r * np.cos(a), r * np.sin(a), 0.0] for a in ang]
    hyd = [
        [
            r * np.cos(a) + h * np.cos(a + np.pi / 2),
            r * np.sin(a) + h * np.sin(a + np.pi / 2),
            0.0,
        ]
        for a in ang
    ]
    xyz = [[0.0, 0.0, 0.0]] + oxy + hyd
    atoms = ["B", "O", "O", "O", "H", "H", "H"]
    lines = ["ZMAT begin", "1 2", "1 3", "1 4", "2 5", "3 6", "4 7"]
    lines += ["2 1 3", "3 1 4", "4 1 2", "1 2 5", "1 3 6", "1 4 7", "ZMAT end", ""]
    lines += ["cart begin"]
    lines += ["{} {:.10f} {:.10f} {:.10f}".format(a, *x) for a, x in zip(atoms, xyz)]
    lines += ["cart end", ""]
    zmat = tmp_path / "zmat"
    zmat.write_text("\n".join(lines))

    sym = make_symmetry(str(zmat), np.eye(12))
    sym.symtext = sym._make_symtext()
    assert str(sym.symtext.pg) == "C3h" and sym.symtext.complex
    P = sym._ic_operation_matrices()
    proj = orbit_nics(P, c3_index(sym), seeds=[0, 3, 6, 9])
    e_cols = [1, 2, 4, 5, 7, 8, 10, 11]
    sym_sort = [[0, 3, 6, 9], e_cols]
    result = sym.check_proj(proj, sym_sort)
    e_block = result.blocks[1]
    assert e_block.irrep == "E'" and e_block.separably_degenerate
    assert not result.changed

    # For a complex pair a rotation within a set commutes with the C3
    # matrices, so it is not a misalignment (the choice is not unique) ...
    c, s = np.cos(0.4), np.sin(0.4)
    rotated = proj.copy()
    rotated[:, [7, 8]] = proj[:, [7, 8]] @ np.array([[c, -s], [s, c]])
    assert not sym.check_proj(rotated, sym_sort).changed
    # ... but swapping the partners turns C3 into C3^-1 for that set.
    bad = proj.copy()
    bad[:, [7, 8]] = proj[:, [8, 7]]
    with pytest.raises(CMAError, match=r"E' partner set \[7, 8\]"):
        sym.check_proj(bad, sym_sort)
    fixed = sym.check_proj(bad, sym_sort, align=True).proj
    D_first = rep(P, fixed[:, [1, 2]])
    for pset in ([4, 5], [7, 8], [10, 11]):
        assert np.allclose(rep(P, fixed[:, pset]), D_first, atol=1e-10)


# ----------------------------------------------------------------------------
# the check_proj option of a CMA run
# ----------------------------------------------------------------------------
@pytest.fixture
def benzene_run(tmp_path, monkeypatch):
    shutil.copy(BENZENE_ZMAT, tmp_path / "zmat")
    monkeypatch.chdir(tmp_path)
    return benzene_nics()


def test_option_check_stops_the_run(benzene_run):
    proj, sym_sort = benzene_run
    options = Options(
        coords="Custom", man_proj=True, geom_check=True, check_proj="check", log_file=""
    )
    with pytest.raises(CMAError, match="not aligned"):
        ConcordantModes(options, proj=proj).run(sym_sort=sym_sort)


def test_option_align_replaces_proj(benzene_run):
    proj, sym_sort = benzene_run
    options = Options(
        coords="Custom", man_proj=True, geom_check=True, check_proj="align", log_file=""
    )
    cma = ConcordantModes(options, proj=proj)
    assert cma.run(sym_sort=sym_sort) == "waiting"  # stopped by geom_check
    assert not np.allclose(cma.proj, proj)
    sym = make_symmetry(BENZENE_ZMAT, cma.proj)
    assert not sym.check_proj(cma.proj, sym_sort).changed


def test_option_needs_a_user_proj(benzene_run):
    options = Options(coords="Custom", geom_check=True, check_proj="check", log_file="")
    with pytest.raises(CMAError, match="man_proj = True"):
        ConcordantModes(options).run()
