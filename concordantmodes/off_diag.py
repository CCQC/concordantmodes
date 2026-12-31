import logging
import numpy as np
from concordantmodes.errors import CMAError
from concordantmodes.log import debug_print

logger = logging.getLogger(__name__)


class OffDiagonal:
    """Choose the off-diagonal level-A force constants for CMA-1/2/3.

    f_c     : level-C Hessian in the level-B normal-mode basis (L.T F_c L);
              needed for CMA-2/3, not for CMA-1
    freqs   : CMA-0A harmonic frequencies, as GFMethod returns them (needed for CMA-3)
    b_ind   : b_ind[k] is the index in ``freqs`` of the CMA-0 mode that belongs
              to level-B normal mode k (CMA-3). None uses freqs in the given order.
    n_modes : number of level-B normal modes; taken from f_c when not given
              (needed for CMA-1 to check the user's mode numbers)

    The returned indices are 0-based level-B mode pairs [lo, hi] with lo < hi,
    without repeats, sorted by hi and then lo.
    """

    def __init__(
        self, options, f_c=None, freqs=None, b_ind=None, n_modes=None, irreps=None
    ):
        self.options = options
        self.f_c = None if f_c is None else np.asarray(f_c)
        self.freqs = freqs
        self.b_ind = None if b_ind is None else np.asarray(b_ind, dtype=int)
        if n_modes is None and self.f_c is not None:
            n_modes = len(self.f_c)
        self.n_modes = n_modes
        self.xi = None
        self.Omega = None
        self.indices = []
        self.irreps = None
        if irreps is not None:
            self.irreps = [
                [int(m) for m in np.asarray(ir, dtype=int).ravel()]
                for ir in irreps
                if np.size(ir) > 0
            ]

    def run(self):
        method = self.options.off_diag
        if method == 1:
            self.indices = self.user_pairs(self.options.od_pairs, self.n_modes)
        elif method in (2, 3):
            self.indices = self.sort_pairs(self._diagnostic_pairs(method))
        else:
            raise CMAError(
                "off_diag = {}: OffDiagonal handles CMA-1, -2 and -3 "
                "(off_diag = 1, 2 or 3).".format(method)
            )

        debug_print(
            logger,
            "CMA-{} extra off-diagonal indices ({})".format(method, len(self.indices)),
        )
        debug_print(logger, self.indices)
        return self.indices

    def _diagnostic_pairs(self, method):
        """CMA-2 (xi) and CMA-3 (Omega) selection from the level-C Hessian."""
        n = len(self.f_c)
        d = np.sqrt(np.abs(np.diag(self.f_c)))
        with np.errstate(divide="ignore", invalid="ignore"):
            self.xi = np.abs(self.f_c) / np.outer(d, d)
        self.xi[~np.isfinite(self.xi)] = 0.0
        np.fill_diagonal(self.xi, 0.0)

        if method == 3:
            self.Omega = np.zeros_like(self.xi)
            if self.b_ind is None:
                self.b_ind = np.arange(n)
            debug_print(logger, "Level-B mode -> CMA-0 frequency index:", self.b_ind)

        pairs = []
        for i, j in zip(*np.tril_indices(n, -1)):
            if method == 2 and self.xi[i, j] > self.options.xi_tol:
                pairs.append([j, i])
            elif method == 3:
                freq_p = max(self.freqs[self.b_ind[i]], self.freqs[self.b_ind[j]])
                freq_m = min(self.freqs[self.b_ind[i]], self.freqs[self.b_ind[j]])
                self.Omega[i, j] = self.compute_Omega(
                    self.xi[i, j],
                    freq_p,
                    freq_m,
                )
                if self.Omega[i, j] > self.options.Omega_tol:
                    pairs.append([j, i])

        if self.irreps is not None:
            validated_pairs = []
            for irrep in self.irreps:
                for pair in pairs:
                    if int(pair[0]) in irrep:
                        if int(pair[1]) in irrep:
                            validated_pairs.append([int(pair[0]), int(pair[1])])

            pairs = validated_pairs
        debug_print(logger, "xi:\n", self.xi)
        return pairs

    @staticmethod
    def sort_pairs(pairs):
        """0-based pairs -> [lo, hi] (lo < hi) as plain ints, without repeats or
        diagonal entries, sorted by hi and then lo.

        lo < hi is required: ForceConstant fills FC[i, j] and then copies the
        upper triangle onto the lower one, so a pair given as [hi, lo] would be
        overwritten with zero. The fixed order keeps the Disps<A1/A2/A3>
        directory numbering independent of the order the pairs were found or
        written in (it is the order of np.tril_indices used for CMA-2/3).
        """
        out = set()
        for p in pairs:
            lo, hi = sorted((int(p[0]), int(p[1])))
            if lo != hi:
                out.add((lo, hi))
        return [[lo, hi] for lo, hi in sorted(out, key=lambda t: (t[1], t[0]))]

    @classmethod
    def user_pairs(cls, pairs, n_modes):
        """CMA-1: the user's 1-based level-B mode pairs (od_pairs) -> sorted
        0-based [lo, hi] pairs (see sort_pairs)."""
        if not len(pairs):
            raise CMAError(
                "off_diag = 1 (CMA-1) needs od_pairs: the level-B normal-mode pairs "
                "whose off-diagonal force constants should be computed, e.g. "
                "od_pairs = [[3, 7], [4, 5]]."
            )
        zero_based = []
        for p in pairs:
            i, j = int(p[0]), int(p[1])
            for k in (i, j):
                if k < 1 or (n_modes is not None and k > n_modes):
                    raise CMAError(
                        "od_pairs: mode {} does not exist; level B has {} normal modes "
                        "(numbered 1-{}).".format(k, n_modes, n_modes)
                    )
            if i == j:
                raise CMAError(
                    "od_pairs: [{0}, {0}] is a diagonal force constant; CMA-0 already "
                    "computes those.".format(i)
                )
            zero_based.append([i - 1, j - 1])
        return cls.sort_pairs(zero_based)

    @staticmethod
    def compute_Omega(xi, freq_a, freq_b):
        """CMA-3 Omega diagnostic."""
        rho = (freq_a / freq_b) ** 2
        value = rho + 1 - np.sqrt((rho - 1) ** 2 + 4 * xi**2 * rho)
        return freq_b * (1 - np.sqrt(value) / np.sqrt(2))
