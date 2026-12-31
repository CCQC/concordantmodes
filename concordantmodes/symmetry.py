from concordantmodes.masses import get_mass
import copy
import re
from dataclasses import dataclass, field
from numpy import linalg as LA
import numpy as np
import scipy

from concordantmodes.errors import CMAError
import logging
from concordantmodes.log import debug_print, info_print

logger = logging.getLogger(__name__)

# MolSym is only needed for molsym_symmetry = True; without it everything
# else still works.
try:
    import molsym
    from molsym.salcs.internal_coordinates import InternalCoordinates
    from molsym.salcs.cartesian_coordinates import CartesianCoordinates
    from molsym.salcs.projection_op import ProjectionOp

    HAVE_MOLSYM = True
except ImportError:
    molsym = None
    HAVE_MOLSYM = False


def _require_molsym(
    feature="molsym_symmetry = True", off="set molsym_symmetry = False"
):
    if not HAVE_MOLSYM:
        raise CMAError(
            "{} needs the MolSym package, which is not installed. "
            'Install it with  pip install "concordantmodes[symmetry]"  (or from '
            "https://github.com/CCQC/MolSym), or {}.".format(feature, off)
        )


@dataclass
class ProjBlock:
    """One irrep block of a projection matrix, as checked by
    :meth:`Symmetry.check_proj`.

    columns : proj columns in the block
    irrep : irrep label; for a pair of complex-conjugate irreps (C3, C3h,
        S4, ... ) the real pair, e.g. "E'" for E(1)' + E(2)'
    degeneracy : dimension of the (real) irrep
    partner_sets : for degeneracy > 1, the proj columns of each set of
        partner functions, one column per partner, in partner order
    transforms : for each partner set, the d x d matrix S that aligns it
        (new columns = old columns @ S); the identity when it was aligned
    misalignment : for each partner set, the largest difference between its
        transformation matrices and the reference ones before alignment
    consistent : True when all partner sets of the block transform with the
        same matrices as one another. That is what the calculation needs: F
        and G then do not couple partners, even if the common matrices are
        not MolSym's (a lone set, or every set rotated the same way).
    separably_degenerate : True for a complex-conjugate pair. MolSym has no
        real matrices for these, so the sets are aligned to the first set of
        the block, and the x-y couplings between different sets need not
        vanish (only the copy of partner x onto partner y applies).
    """

    columns: list
    irrep: str
    degeneracy: int
    partner_sets: list = field(default_factory=list)
    transforms: list = field(default_factory=list)
    misalignment: list = field(default_factory=list)
    consistent: bool = True
    separably_degenerate: bool = False


@dataclass
class ProjCheck:
    """Result of :meth:`Symmetry.check_proj`.

    proj : the projection matrix, with misaligned partner sets rotated into
        alignment when align=True (otherwise the matrix that was checked)
    blocks : one ProjBlock per irrep block
    changed : True if any partner set was rotated
    warnings : messages about blocks whose partner sets agree with one
        another but not with MolSym's convention (harmless; also logged)
    """

    proj: np.ndarray
    blocks: list
    changed: bool = False
    warnings: list = field(default_factory=list)

    @property
    def sym_sort(self):
        """sym_sort for the checked proj: one flat column list per block."""
        return [list(b.columns) for b in self.blocks]


@dataclass
class _RealIrrep:
    label: str
    d: int
    chars: np.ndarray  # real characters, one per symmetry operation
    mats: object  # (n_ops, d, d) real matrices, or None
    norm: float  # sum of chars**2: the group order, or twice it for a complex pair
    separable: bool


def _rep_matrices(P, U):
    """Matrices of the operations P[s] in the basis of the columns of U
    (P[s] @ U = U @ D[s] when the span of U is invariant)."""
    return np.einsum("ai,sij,jb->sab", LA.pinv(U), P, U)


def _leak(P, U, D):
    """Largest part of P[s] @ U outside the span of U, relative to |U|, and
    the operation where it occurs."""
    res = [LA.norm(P[s] @ U - U @ D[s]) for s in range(len(P))]
    s = int(np.argmax(res))
    return res[s] / LA.norm(U), s


def _intertwiner(D, R, tol):
    """S with D[s] @ S = S @ R[s] for every operation s, scaled to unit
    determinant (an orthogonal matrix for orthonormal partner functions).
    When it is not unique (complex-conjugate pairs) the one closest to the
    identity is taken. Returns None if there is none."""
    d = R.shape[1]
    eye = np.eye(d)
    A = np.vstack([np.kron(eye, D[s]) - np.kron(R[s].T, eye) for s in range(len(R))])
    _, sv, vt = LA.svd(A)
    null = vt[sv < tol * max(1.0, sv[0])]
    if len(null) == 0:
        return None
    basis = [v.reshape(d, d, order="F") for v in null]
    c = np.array([np.trace(b) for b in basis])
    if LA.norm(c) < 1e-8:
        c = np.eye(len(basis))[0]
    S = sum(ci * b for ci, b in zip(c, basis))
    det = abs(LA.det(S))
    if det < 1e-12:
        return None
    S = S / det ** (1.0 / d)
    if max(LA.norm(D[s] @ S - S @ R[s]) for s in range(len(R))) > tol * 10:
        return None
    return S


def _pair_label(a, b):
    a2, b2 = re.sub(r"\(\d+\)", "", a), re.sub(r"\(\d+\)", "", b)
    return a2 if a2 == b2 else a + "+" + b


def _fmt_cols(cols):
    return "[" + ", ".join(str(int(c)) for c in cols) + "]"


class Symmetry:
    """
    Construct and manipulate symmetry-adapted linear combinations (SALCs)
    of internal coordinates using the MolSym library.

    This class provides the interface between the Concordant Modes internal
    coordinate representation and MolSym symmetry analysis. It generates
    molecular symmetry information, constructs symmetry-adapted internal
    coordinates, removes redundant coordinates within each irreducible
    representation, and builds projection matrices suitable for symmetry-
    blocked vibrational analyses.

    The resulting symmetry information may be used to:

    - Generate SALCs of internal coordinates.
    - Project redundant internal coordinates into a nonredundant basis.
    - Construct symmetry-blocked projection matrices.
    - Reorder G and F matrices into symmetry block form.
    - Exploit degeneracies and irreducible representations during
      vibrational frequency calculations and Concordant Modes Analysis (CMA).

    Parameters
    ----------
    zmat : Zmat
        Molecular internal-coordinate representation containing atom
        labels, Cartesian coordinates, coordinate definitions, and
        indexing information.
    options : Options
        Runtime options controlling symmetry handling, subgroup
        selection, degeneracy treatment, projection methods, and
        coordinate generation.
    proj : ndarray
        User-supplied projection matrix. Used when
        ``options.man_proj`` is enabled to define custom symmetry
        coordinates.

    Attributes
    ----------
    zmat : Zmat
        Molecular coordinate object.
    options : Options
        User-defined runtime options.
    proj : ndarray
        Projection matrix used for manual symmetry adaptation.
    symtext : molsym.Symtext
        Molecular symmetry information generated by MolSym.
    salcs : ProjectionOp
        Symmetry-adapted linear combinations of internal coordinates.
    new_proj : ndarray
        Nonredundant symmetry projection matrix.
    salc_proj : ndarray
        Combined SALC projection matrix.
    proj_irreps : list[int]
        Number of nonredundant coordinates retained in each irreducible
        representation.
    salcblocks : list[ndarray]
        SALC blocks grouped by irreducible representation.
    sym_sort : list[list[int]]
        Ordering information used to group coordinates according to
        symmetry species.

    Notes
    -----
    The internal-coordinate symmetry workflow proceeds as follows:

    1. Build a QCSchema-like molecular description from the Z-matrix.
    2. Generate molecular symmetry information using MolSym.
    3. Construct internal-coordinate SALCs.
    4. Remove redundant coordinates within each symmetry block using SVD.
    5. Assemble a symmetry-adapted projection matrix.
    6. Optionally reorder G and F matrices into symmetry block form.

    When ``options.man_proj`` is enabled, user-generated projection
    matrices are passed directly to MolSym's projection operator instead
    of generating SALCs automatically.

    Warnings
    --------
    MolSym currently contains known issues involving linear internal
    coordinates. The implementation warns users when linear bending
    coordinates are present because SALC generation may be unreliable
    for such coordinate types.

    References
    ----------
    MolSym:
        https://github.com/NASymmetry/MolSym
    """

    def __init__(self, zmat, options, proj):
        self.zmat = zmat
        self.options = options
        self.proj = proj
        self.proj_irreps = None

    def dummy_obj(self):
        pass

    def run(self):
        _require_molsym()
        self.symtext = self._make_symtext()
        debug_print(logger, self.options.second_order)
        if not self.options.second_order:
            debug_print(logger, "internal coordinate salcs")
            self.molsym_salcs_ic()
        else:
            raise CMAError(
                "molsym_symmetry = True cannot be combined with second_order = True yet "
                "(Cartesian SALCs are not implemented correctly). Turn one of them off."
            )
            # this hasn't been implemented correctly yet. Its advisable to make it work within the C1 subgroup first...
            # self.molsym_salcs_cartesian()

    def _make_symtext(self):
        """MolSym's symmetry information for the level-B geometry (in the
        subgroup ``options.subgroup`` when that is set)."""
        mol = molsym.Molecule.from_schema(self.make_schema())
        symtext = molsym.Symtext.from_molecule(mol)
        if self.options.subgroup:
            debug_print(
                logger,
                f"The symmetry code is running in subgroup {self.options.subgroup}",
            )
            symtext = symtext.subgroup_symtext(self.options.subgroup)
        return symtext

    def molsym_salcs_cartesian(self):
        self.zmat.cartesians_b = self.symtext.mol.coords
        cart_coords = CartesianCoordinates(self.symtext)
        self.CDsalcs = ProjectionOp(self.symtext, cart_coords, project_Eckart=False)
        self.CDsalcs.sort_to("blocks")

    def molsym_salcs_ic(self):
        debug_print(
            logger,
            """
              Warning: A bug in MolSym has rendered the following code faulty if any
              type of linear coordinate is used. See https://github.com/NASymmetry/MolSym/issues/47
              """,
        )
        zmat_coords = (
            self.zmat.bond_variables
            + self.zmat.angle_variables
            + self.zmat.torsion_variables
            + self.zmat.oop_variables
            + self.zmat.linx_variables
            + self.zmat.liny_variables
        )
        self.ic_list = []
        for var in self.zmat.variables:
            new_coord = self.remove_one(self.zmat.index_dictionary[var])
            self.ic_list.append(new_coord)

        ics = []
        for i in range(len(self.ic_list)):
            ics.append([self.ic_list[i], zmat_coords[i]])
        debug_print(logger, f"The Internal Coordinates for MolSym {ics}")
        if not self.options.man_proj:
            ICs = InternalCoordinates(self.symtext, ics)
            self.salcs = ProjectionOp(self.symtext, ICs)
            self.salcs.sort_to("blocks")
            self.nbfxns = len(ics)

            self.package_salcs()

        else:
            """
            Make your own salcs via manual projection matrix, which is passed into
            the CMA code as "proj." The code below will pass it into MolSym's projection
            operator and it will return a sym_sort for it.
            """
            ICs = InternalCoordinates(self.symtext, ics)
            self.salcs, list_salc_ids = ProjectionOp(
                self.symtext, ICs, False, self.proj.T
            )
            sym_sort = []
            for ir, irrep in enumerate(self.symtext.irreps):
                if irrep.symbol in list_salc_ids:
                    sym_sort.append(
                        [i for i, x in enumerate(list_salc_ids) if x == irrep.symbol]
                    )
            self.sym_sort = sym_sort

    def make_schema(self):
        qc_obj = {
            "symbols": self.zmat.atom_list,
            "mass": [get_mass(x) for x in self.zmat.atom_list],
            "geometry": self.zmat.cartesians_b.flatten().tolist(),
        }
        return qc_obj

    def remove_one(self, coordinate_index):
        new_indices = []
        for index in coordinate_index:
            new = int(index) - 1
            new_indices.append(new)
        return new_indices

    def package_salcs(self):
        self.irreps = [
            self.salcs.irreps[i].symbol for i in range(len(self.salcs.irreps))
        ]
        sdict = dict.fromkeys(self.irreps)
        fxn_list = []
        self.salcs.salc_sets = []
        for ir, irrep in enumerate(self.symtext.irreps):
            sdict[irrep.symbol] = {}
            if len(self.salcs.salcs_by_irrep[ir]) == 0:
                ir_salcs = np.zeros((0, self.nbfxns))
                fxn_list.append([])
                self.salcs.salc_sets.append(ir_salcs)
            else:
                ir_salcs = [self.salcs[i].coeffs for i in self.salcs.salcs_by_irrep[ir]]
                ir_salcs = np.vstack(ir_salcs)
                self.salcs.salc_sets.append(ir_salcs)
                fxn_list.append(
                    [1 for i in range(0, (len(ir_salcs) // self.symtext.irreps[ir].d))]
                )

        self.irreplength = []
        if self.options.exploit_degen and not self.options.partner_functions:
            for s, SET in enumerate(self.salcs.salc_sets):
                degen = self.symtext.irreps[s].d
                if SET.shape[0] == 0:
                    self.irreplength.append(0)
                else:
                    self.irreplength.append(SET.shape[0] // degen)
        else:
            for SET in self.salcs.salc_sets:
                self.irreplength.append(SET.shape[0])

    def remove_redun(self):
        np.set_printoptions(threshold=np.inf, precision=8)
        Proj = []
        tol = 1e-5
        proj_irreps = []
        self.salcblocks = []
        for h, block in enumerate(self.b):
            proj, eigs, _ = LA.svd(block)
            proj[np.abs(proj) < tol] = 0
            proj_array = np.array(np.where(np.abs(eigs) > tol))
            newproj = proj.T[: len(proj_array[0])]
            newproj = newproj.T
            proj_irreps.append(newproj.shape[1])
            Proj.append(newproj)
            self.salcblocks.append(
                np.dot(newproj.T, self.salcs.salc_sets[h][: self.irreplength[h]])
            )

        blocked_proj = []
        for pi, p in enumerate(Proj):
            if p is None:
                continue
            else:
                blocked_proj = scipy.linalg.block_diag(blocked_proj, p)
        bloc = np.delete(blocked_proj, 0, 0)
        return bloc, proj_irreps

    def make_proj(self, s_vec):
        np.set_printoptions(threshold=np.inf, precision=10)
        debug_print(
            logger, "Project out redundant coordinates to make the nonredundant set"
        )
        self.b = []
        for h, s in enumerate(self.salcs.salc_sets):
            self.b.append(np.dot(s[: self.irreplength[h]], s_vec.B))
        self.new_proj, self.proj_irreps = self.remove_redun()
        s_vec.proj = copy.deepcopy(self.new_proj)
        sblock = []
        self.symtext.salcblocks = copy.deepcopy(self.salcblocks)
        for s, salc in enumerate(self.salcblocks):
            if salc is None:
                continue
            elif len(salc) == 0:
                continue
            else:
                sblock.append(salc)
        newsblock = []
        for s in sblock:
            newsblock.append(s)
        self.sblock = copy.deepcopy(sblock)

        self.salc_proj = np.vstack(newsblock).T

    # ------------------------------------------------------------------
    # Checking user-supplied projection matrices (man_proj)
    # ------------------------------------------------------------------
    def check_proj(self, proj=None, sym_sort=None, align=False, tol=1e-6):
        """Check that a user-supplied projection matrix is symmetry adapted
        and that the partner functions of its degenerate irreps are aligned.

        The columns of ``proj`` are coordinates written in the primitive
        internal coordinates of the zmat file (one row per primitive). The
        symmetry operations of the molecule are taken from MolSym. The check
        stops with a CMAError when

        * a ``sym_sort`` block is not closed under the symmetry operations, or
          does not contain exactly one irrep (with the number of columns that
          irrep needs);
        * a set of partner functions of a degenerate irrep does not transform
          as one copy of that irrep;
        * (without ``align``) the partner sets of a degenerate irrep do not
          all transform with the same matrices, i.e. the degenerate pairs are
          not aligned with each other.

        When the partner sets of a block all transform with the same matrices,
        any operator with the full molecular symmetry (F, G) has the same
        block for each partner and no coupling between partners, which is what
        CMA-2/3 need to skip those couplings. The convention is MolSym's irrep
        matrices (for pairs of complex-conjugate irreps, which have no real
        matrices in MolSym, those of the first set of the block). A block whose
        sets agree with one another but not with MolSym's matrices (a lone
        set, or every set rotated alike) only gets a warning, since the
        calculation is not affected. With ``align`` every set is rotated into
        MolSym's convention.

        Parameters
        ----------
        proj : ndarray, optional
            Projection matrix (primitives x coordinates); ``self.proj`` when
            not given.
        sym_sort : list, optional
            The columns of each irrep block. A block is a flat list, in which
            consecutive groups of d columns are the partner sets of a d-fold
            degenerate irrep (as in the examples, e.g. [2, 3, 8, 9, 17, 18] for
            three E pairs), or a nested list [[x1, x2, ...], [y1, y2, ...]] of
            the columns of each partner. When not given, the irrep of each
            column is determined and the columns of each irrep form a block
            (consecutive columns of a degenerate irrep are its partner sets).
        align : bool
            Rotate every partner set into MolSym's convention instead of
            stopping.
            The rotation stays within each set, so every block spans the same
            space as before.
        tol : float
            Tolerance for the (dimensionless) symmetry checks.

        Returns
        -------
        ProjCheck
        """
        _require_molsym("check_proj", "set check_proj = 'off'")
        if getattr(self, "symtext", None) is None:
            self.symtext = self._make_symtext()
        proj = np.asarray(self.proj if proj is None else proj, dtype=float)
        P = self._ic_operation_matrices()
        n_ic = P.shape[1]
        if proj.ndim != 2 or proj.shape[0] != n_ic:
            raise CMAError(
                "check_proj: proj has shape {} but the zmat file defines {} primitive "
                "internal coordinates; proj needs one row per primitive coordinate "
                "and one column per coordinate.".format(proj.shape, n_ic)
            )
        n_col = proj.shape[1]
        if LA.matrix_rank(proj) < n_col:
            raise CMAError(
                "check_proj: the {} columns of proj are linearly dependent.".format(
                    n_col
                )
            )
        irreps = self._real_irreps()
        if sym_sort is None or len(sym_sort) == 0:
            blocks = self._infer_proj_blocks(proj, P, irreps, tol)
        else:
            blocks = self._parse_sym_sort(sym_sort, n_col)

        symbols = [symel.symbol for symel in self.symtext.symels]
        new_proj = proj.copy()
        results, misaligned, warnings = [], [], []
        for b, (cols, sets) in enumerate(blocks):
            where = "sym_sort block {} (proj columns {})".format(b + 1, _fmt_cols(cols))
            U = proj[:, cols]
            D = _rep_matrices(P, U)
            leak, s = _leak(P, U, D)
            if leak > tol:
                raise CMAError(
                    "check_proj: {} is not closed under the symmetry operation {}: "
                    "part of the transformed coordinates ({:.2e}) lies outside the "
                    "block, so the block mixes irreps with coordinates of other "
                    "blocks.".format(where, symbols[s], leak)
                )
            ir = self._block_irrep(D, irreps, where, len(cols), tol)
            block = ProjBlock(
                list(cols), ir.label, ir.d, separably_degenerate=ir.separable
            )
            if ir.d > 1:
                self._check_partner_sets(
                    proj, new_proj, P, ir, cols, sets, block, where, align, tol
                )
                misaligned += [
                    (block, k) for k, m in enumerate(block.misalignment) if m > tol
                ]
            results.append(block)

        if not align:
            for block in results:
                off = [k for k, m in enumerate(block.misalignment) if m > tol]
                if not off or not block.consistent:
                    continue
                if len(block.partner_sets) == 1:
                    why = "it is the only {} set, so there is no other set for its partners to couple to".format(
                        block.irrep
                    )
                else:
                    why = "all {} {} sets transform alike, so their partners still do not couple".format(
                        len(block.partner_sets), block.irrep
                    )
                msg = (
                    "check_proj: {} partner set(s) {} do not follow MolSym's convention "
                    "for {}. This does not affect the calculation: {}. To follow the "
                    "convention, use new columns = old columns @ {} (check_proj = "
                    "'align' does this).".format(
                        block.irrep,
                        ", ".join(_fmt_cols(block.partner_sets[k]) for k in off),
                        block.irrep,
                        why,
                        "; ".join(
                            str(np.round(block.transforms[k], 4).tolist()) for k in off
                        ),
                    )
                )
                logger.warning("%s", msg)
                warnings.append(msg)

        bad = [(block, k) for block, k in misaligned if not block.consistent]
        if bad and not align:
            lines = []
            for block, k in bad:
                lines.append(
                    "  {} partner set {}: off by {:.2f}; aligned by new columns = old "
                    "columns @ {}".format(
                        block.irrep,
                        _fmt_cols(block.partner_sets[k]),
                        block.misalignment[k],
                        np.round(block.transforms[k], 4).tolist(),
                    )
                )
            raise CMAError(
                "check_proj: the partner functions of degenerate irreps are not "
                "aligned: the partner sets of {} do not all transform with the same "
                "matrices, so F and G would couple partners that symmetry keeps "
                "apart. These sets differ from MolSym's convention:\n{}\nFix the "
                "columns, or use check_proj = 'align' to rotate them.".format(
                    ", ".join(dict.fromkeys(b.irrep for b, _ in bad)),
                    "\n".join(lines),
                )
            )

        info_print(
            logger,
            "check_proj: proj is symmetry adapted ({}){}.".format(
                ", ".join(
                    "{} {}".format(blk.irrep, _fmt_cols(blk.columns)) for blk in results
                ),
                (
                    "; aligned {} partner set(s)".format(len(misaligned))
                    if misaligned and align
                    else ""
                ),
            ),
        )
        return ProjCheck(
            new_proj, results, changed=bool(misaligned and align), warnings=warnings
        )

    def _ic_operation_matrices(self):
        """P[s] for every symmetry operation s: the signed permutation that
        operation s applies to the primitive internal coordinates
        (P[s] e_i = phase * e_j when s maps coordinate i onto +-j)."""
        if getattr(self, "_ic_ops", None) is not None:
            return self._ic_ops
        ics = []
        for var in self.zmat.variables:
            name = str(var)
            if re.fullmatch(r"L\d+", name):  # MolSym calls linear bends "Lin"
                name = "Lin" + name[1:]
            ics.append([self.remove_one(self.zmat.index_dictionary[var]), name])
        try:
            fxns = InternalCoordinates(self.symtext, ics)
        except (TypeError, ValueError, IndexError) as err:
            raise CMAError(
                "check_proj: MolSym could not map the internal coordinates of the zmat "
                "file onto each other under the symmetry operations of the molecule "
                "({}: {}). Check that the geometry has the symmetry you expect and "
                "that every symmetry-equivalent coordinate is in the zmat "
                "file.".format(type(err).__name__, err)
            ) from err
        n, n_ops = len(ics), len(self.symtext)
        P = np.zeros((n_ops, n, n))
        for i in range(n):
            for s in range(n_ops):
                P[s, fxns.fxn_map[i, s], i] = fxns.phase_map[i, s]
        self._ic_ops = P
        return P

    def _real_irreps(self):
        """The real irreps of the point group: MolSym's irreps, with each
        pair of complex-conjugate irreps combined into one real 2-fold
        degenerate irrep (which has no real matrices in MolSym)."""
        st = self.symtext
        mats = [np.asarray(st.irrep_mats[ir.symbol]) for ir in st.irreps]
        chars = [np.trace(m, axis1=1, axis2=2) for m in mats]
        out, used = [], set()
        for i, ir in enumerate(st.irreps):
            if i in used:
                continue
            chi = chars[i]
            if np.max(np.abs(np.imag(chi))) > 1e-8:
                j = next(
                    (
                        j
                        for j in range(len(chars))
                        if j != i
                        and j not in used
                        and np.allclose(chars[j], np.conj(chi), atol=1e-8)
                    ),
                    None,
                )
                if j is None:
                    raise CMAError(
                        "check_proj: irrep {} has complex characters but no "
                        "complex-conjugate partner.".format(ir.symbol)
                    )
                used.add(j)
                rc = 2.0 * np.real(chi)
                out.append(
                    _RealIrrep(
                        _pair_label(ir.symbol, st.irreps[j].symbol),
                        2 * ir.d,
                        rc,
                        None,
                        float(rc @ rc),
                        True,
                    )
                )
            else:
                m = mats[i]
                real_m = np.real(m) if np.max(np.abs(np.imag(m))) < 1e-8 else None
                rc = np.real(chi)
                out.append(
                    _RealIrrep(ir.symbol, ir.d, rc, real_m, float(rc @ rc), False)
                )
            used.add(i)
        return out

    @staticmethod
    def _irrep_content(D, irreps):
        """Multiplicity of each real irrep in the representation D."""
        tr = np.real(np.trace(D, axis1=1, axis2=2))
        return [(tr @ ir.chars) / ir.norm for ir in irreps]

    def _block_irrep(self, D, irreps, where, n_cols, tol):
        mult = self._irrep_content(D, irreps)
        present = [(ir, m) for ir, m in zip(irreps, mult) if abs(m) > 1e-3]
        content = ", ".join("{:.3g} x {}".format(m, ir.label) for ir, m in present)
        if len(present) != 1:
            raise CMAError(
                "check_proj: {} contains more than one irrep ({}); each sym_sort "
                "block must hold the coordinates of a single irrep.".format(
                    where, content or "none"
                )
            )
        ir, m = present[0]
        if abs(m - round(m)) > 1e-3 or round(m) * ir.d != n_cols:
            raise CMAError(
                "check_proj: {} has irrep content {}, which does not fill its {} "
                "column(s); each copy of {} needs {} column(s).".format(
                    where, content, n_cols, ir.label, ir.d
                )
            )
        return ir

    def _check_partner_sets(
        self, proj, new_proj, P, ir, cols, sets, block, where, align, tol
    ):
        d = ir.d
        if sets is None:
            sets = [list(cols[k : k + d]) for k in range(0, len(cols), d)]
        elif any(len(pset) != d for pset in sets):
            raise CMAError(
                "check_proj: {} is a {}-fold degenerate irrep ({}) but its nested "
                "sym_sort entry does not list {} partners.".format(
                    where, d, ir.label, d
                )
            )
        ref = ir.mats
        first = None
        for k, pset in enumerate(sets):
            Uk = proj[:, pset]
            Dk = _rep_matrices(P, Uk)
            leak, _ = _leak(P, Uk, Dk)
            if leak > tol or abs(self._irrep_content(Dk, [ir])[0] - 1) > 1e-3:
                raise CMAError(
                    "check_proj: in {}, columns {} are not one set of {} partner "
                    "functions: their span is not closed under the symmetry "
                    "operations. List the partners of each set together (flat "
                    "block: consecutive groups of {}; or a nested block "
                    "[[x1, x2, ...], [y1, y2, ...]]).".format(
                        where, _fmt_cols(pset), ir.label, d
                    )
                )
            if first is None:
                first = Dk
            elif max(LA.norm(Dk[s] - first[s]) for s in range(len(first))) > tol:
                block.consistent = False
            if ref is None:  # complex pair: align to the first set
                ref = Dk
            off = max(LA.norm(Dk[s] - ref[s]) for s in range(len(ref)))
            S = np.eye(d)
            if off > tol:
                S = _intertwiner(Dk, ref, tol)
                if S is None:
                    raise CMAError(
                        "check_proj: in {}, partner set {} transforms as {} but no "
                        "change of partners within the set aligns it with the "
                        "reference matrices.".format(where, _fmt_cols(pset), ir.label)
                    )
                if align:
                    new_proj[:, pset] = Uk @ S
            block.partner_sets.append(list(pset))
            block.transforms.append(S)
            block.misalignment.append(off)

    def _infer_proj_blocks(self, proj, P, irreps, tol):
        """Blocks of columns by irrep, for check_proj without sym_sort."""
        labels = []
        for c in range(proj.shape[1]):
            u = proj[:, c]
            w = []
            for ir in irreps:
                proj_op = (ir.d / ir.norm) * np.einsum("s,sij->ij", ir.chars, P)
                w.append(float(u @ proj_op @ u / (u @ u)))
            best = int(np.argmax(w))
            if abs(w[best] - 1) > tol:
                parts = ", ".join(
                    "{} {:.3f}".format(ir.label, x)
                    for ir, x in zip(irreps, w)
                    if abs(x) > 1e-3
                )
                raise CMAError(
                    "check_proj: proj column {} is not a symmetry-adapted coordinate: "
                    "it is spread over several irreps ({}).".format(c, parts)
                )
            labels.append(best)
        blocks = []
        for idx in dict.fromkeys(labels):
            blocks.append(([c for c, l in enumerate(labels) if l == idx], None))
        return blocks

    @staticmethod
    def _parse_sym_sort(sym_sort, n_col):
        """(columns, partner sets or None) for each sym_sort block."""
        blocks, seen = [], []
        for b, block in enumerate(sym_sort):
            block = list(block)
            if len(block) and isinstance(block[0], (list, tuple, np.ndarray)):
                partners = [[int(c) for c in np.ravel(p)] for p in block]
                if len({len(p) for p in partners}) != 1:
                    raise CMAError(
                        "check_proj: sym_sort block {} is nested (one list per "
                        "partner) but the partner lists have different "
                        "lengths.".format(b + 1)
                    )
                sets = [list(t) for t in zip(*partners)]
                cols = [c for pset in sets for c in pset]
            else:
                cols, sets = [int(c) for c in np.ravel(block)], None
            blocks.append((cols, sets))
            seen += cols
        bad = [c for c in seen if c < 0 or c >= n_col]
        dup = sorted({c for c in seen if seen.count(c) > 1})
        missing = sorted(set(range(n_col)) - set(seen))
        if bad or dup or missing:
            raise CMAError(
                "check_proj: sym_sort must list each of the {} proj columns "
                "(0-{}) exactly once{}{}{}.".format(
                    n_col,
                    n_col - 1,
                    "; out of range: " + _fmt_cols(bad) if bad else "",
                    "; repeated: " + _fmt_cols(dup) if dup else "",
                    "; missing: " + _fmt_cols(missing) if missing else "",
                )
            )
        return blocks

    def create_flat_sym_sort(self, sym_sort):
        debug_print(logger, "sym_sort: ")
        debug_print(logger, sym_sort)
        self.flat_sym_sort = np.array([])
        self.flat_sym_sort_inv = np.array([])
        for i in range(len(sym_sort)):
            irrep = sym_sort[i].copy()
            if len(np.array(sym_sort[i]).shape) > 1:
                debug_print(logger, np.transpose(irrep))
                irrep = np.transpose(irrep)
            self.flat_sym_sort = np.append(self.flat_sym_sort, irrep)

        self.flat_sym_sort = self.flat_sym_sort.astype(int)

        debug_print(logger, "Flattened sym_sort: ")
        debug_print(logger, self.flat_sym_sort)
        debug_print(logger, sym_sort)
        for i in range(len(self.flat_sym_sort)):
            self.flat_sym_sort_inv = np.append(
                self.flat_sym_sort_inv, np.where(self.flat_sym_sort == i)[0][0]
            )
        # flat_sym_sort_inv = flat_sym_sort_inv[flat_sym_sort]
        self.flat_sym_sort_inv = self.flat_sym_sort_inv.astype(int)

    # Need to include degenerate logic
    def GF_sym_sort(self, F, G, sym_sort):
        Fbuff1 = np.array([])
        Fbuff2 = {}
        Gbuff1 = np.array([])
        Gbuff2 = {}

        F_sym = F[self.flat_sym_sort].copy()
        F_sym = F_sym[:, self.flat_sym_sort]
        np.set_printoptions(threshold=np.inf, precision=8, linewidth=1000)
        debug_print(logger, "Sym Force Constants:")
        debug_print(logger, F_sym)

        g_sym = G[self.flat_sym_sort].copy()
        g_sym = g_sym[:, self.flat_sym_sort]
        g_sym[np.abs(g_sym) < 1e-9] = 0
        debug_print(logger, "Sym G-Matrix:")
        debug_print(logger, sym_sort)
        debug_print(logger, g_sym)

        for i, irrep in enumerate(sym_sort):
            Fbuff1 = F.copy()
            Gbuff1 = G.copy()
            # Separate logic here to average the FC blocks of degenerate blocks
            if len(np.shape(irrep)) > 1:
                debug_print(logger, "F averaging:")
                Fbuff2[str(i)] = self._average_blocks(Fbuff1, F, irrep)
                debug_print(logger, "G averaging:")
                Gbuff2[str(i)] = self._average_blocks(Gbuff1, G, irrep)
            else:
                sym_int = np.array(irrep).astype(int)
                debug_print(logger, "sym_int: ")
                debug_print(logger, sym_int)

                Fbuff1 = F.copy()
                Fbuff1 = Fbuff1[sym_int]
                Fbuff1 = np.array(Fbuff1[:, sym_int])
                debug_print(logger, "Sym block F:")
                debug_print(logger, Fbuff1)
                Fbuff2[str(i)] = Fbuff1.copy()
                Gbuff1 = G.copy()
                Gbuff1 = Gbuff1[sym_int]
                Gbuff1 = np.array(Gbuff1[:, sym_int])
                Gbuff2[str(i)] = Gbuff1.copy()
        Fbuff3 = Fbuff2[str(0)].copy()
        Gbuff3 = Gbuff2[str(0)].copy()
        for i in range(len(sym_sort) - 1):
            if len(sym_sort[i + 1]):
                Fbuff3 = np.block(
                    [
                        [Fbuff3, np.zeros((len(Fbuff3), len(Fbuff2[str(i + 1)])))],
                        [
                            np.zeros((len(Fbuff2[str(i + 1)]), len(Fbuff3))),
                            Fbuff2[str(i + 1)],
                        ],
                    ]
                )
                Gbuff3 = np.block(
                    [
                        [Gbuff3, np.zeros((len(Gbuff3), len(Gbuff2[str(i + 1)])))],
                        [
                            np.zeros((len(Gbuff2[str(i + 1)]), len(Gbuff3))),
                            Gbuff2[str(i + 1)],
                        ],
                    ]
                )
        F = Fbuff3[self.flat_sym_sort_inv]
        F = F[:, self.flat_sym_sort_inv]
        G = Gbuff3[self.flat_sym_sort_inv]
        G = G[:, self.flat_sym_sort_inv]

        F_sym = F[self.flat_sym_sort].copy()
        F_sym = F_sym[:, self.flat_sym_sort]
        np.set_printoptions(threshold=np.inf, precision=8, linewidth=1000)
        debug_print(logger, "Sym Force Constants:")
        debug_print(logger, F_sym)

        g_sym = G[self.flat_sym_sort].copy()
        g_sym = g_sym[:, self.flat_sym_sort]
        g_sym[np.abs(g_sym) < 1e-9] = 0
        debug_print(logger, "Sym G-Matrix:")
        debug_print(logger, sym_sort)
        debug_print(logger, g_sym)
        return F, G

    def cma2_sym_sort(self, sym_sort, od_inds, irreps_b, F_inter, xi, xi_tol_i):
        total_off_diags_buff = 0
        for irrep in irreps_b:
            if len(irrep) > 1:
                for i in range(len(irrep)):
                    for j in range(i):
                        if i != j:
                            a = irrep[i]
                            b = irrep[j]
                            buff = np.abs(F_inter[a, b])
                            xi[a, b] = buff / np.sqrt(
                                np.abs(F_inter[a, a]) * np.abs(F_inter[b, b])
                            )
                            if xi[a, b] > xi_tol_i:
                                od_inds.append([a, b])
                total_off_diags_buff += (len(irrep) ** 2 - len(irrep)) / 2
        return od_inds, total_off_diags_buff

    def _average_blocks(self, Mbuff, M, irrep):

        sym_sort_T = np.array(irrep).T
        Mbuff_degen = np.zeros(len(sym_sort_T), dtype=object)
        M_sign = {}

        for j in range(len(sym_sort_T)):
            Mbuff = Mbuff[sym_sort_T[j].astype(int)]
            Mbuff = Mbuff[:, sym_sort_T[j].astype(int)]
            Mbuff_degen[j] = Mbuff
            M_sign[str(j)] = np.sign(Mbuff)
            Mbuff = M.copy()

        np.set_printoptions(threshold=np.inf, precision=6, linewidth=1000)

        M_ave = np.sum(np.abs(Mbuff_degen), axis=0) / len(sym_sort_T)

        for j in range(len(sym_sort_T)):
            Mbuff_degen[j] = np.multiply(M_ave, M_sign[str(j)])

        Mbuff = Mbuff_degen[0].copy()

        for j in range(len(sym_sort_T) - 1):
            Mbuff = np.block(
                [
                    [Mbuff, np.zeros((len(Mbuff), len(Mbuff_degen[j + 1])))],
                    [
                        np.zeros((len(Mbuff_degen[j + 1]), len(Mbuff))),
                        Mbuff_degen[j + 1],
                    ],
                ]
            )

        return Mbuff

    def create_sym_sort_disps(self, sym_sort, indices):
        sym_disps = []
        for i in sym_sort:
            if len(np.array(i).shape) > 1:
                i = np.array(i).flatten()
            for j in indices:
                if j[0] in i and j[1] in i:
                    sym_disps.append([j[0], j[1]])
        return sym_disps

    def mode_symmetry_sort(self, TED, sym_sort, freqs, percent_tol=90.0):
        ref_TED_b = TED
        sym_modes = []
        for irrep in sym_sort:
            irrep_modes = []
            irr_shape = np.array(irrep).shape
            buff_irrep = irrep

            for i in range(len(ref_TED_b.T)):
                Sum = 0
                if len(irr_shape) > 1:
                    for sub_irr in buff_irrep:
                        for j in sub_irr:
                            Sum += ref_TED_b.T[i, j]
                else:
                    for j in buff_irrep:
                        Sum += ref_TED_b.T[i, j]
                if Sum > percent_tol:
                    irrep_modes.append(i)

            if len(irrep_modes) != len(buff_irrep):
                raise CMAError(
                    "The irrep symmetry sorter could not assign the level-B modes of one "
                    "irrep (found {} modes above {}% TED, expected {}). Check sym_sort, or "
                    "run without it.".format(
                        len(irrep_modes), percent_tol, len(buff_irrep)
                    )
                )

            if len(irr_shape) > 1:
                irrep_modes = np.reshape(irrep_modes, irr_shape).tolist()
            
            sym_modes.append(irrep_modes)

        sym_freqs = copy.deepcopy(sym_modes)
        del_list = []
        for i in range(len(sym_modes)):
            s_i = sym_modes[i]
            if len(s_i) > 0:
                if len(np.array(s_i).shape) > 1:
                    for sub_irr in range(len(s_i)):
                        for j in range(len(s_i[sub_irr])):
                            index = s_i[sub_irr][j]
                            sym_freqs[i][sub_irr][j] = freqs[index].copy()
                else:
                    for j in range(len(s_i)):
                        index = sym_modes[i][j]
                        sym_freqs[i][j] = freqs[index].copy()
                sym_freqs[i].reverse()
            else:
                pass
        del_list.reverse()
        if len(del_list):
            for i in del_list:
                debug_print(logger, freqs[sym_modes[i][0]])
        # print(sym_freqs)
        flat_sym_freqs = np.array(list(self.recursive_flatten(sym_freqs)))

        return sym_modes, sym_freqs, flat_sym_freqs

    def recursive_flatten(self, x):
        if isinstance(x, (list, tuple, np.ndarray)):
            for item in x:
                yield from self.recursive_flatten(item)
        else:
            yield x
