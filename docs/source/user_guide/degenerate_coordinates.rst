Degenerate coordinates and MolSym's convention
==============================================

This page is for writing your own symmetry coordinates (a ``proj`` matrix
with ``man_proj = True``, for example natural internal coordinates) for a
molecule with degenerate irreducible representations (:math:`E`, :math:`T`,
...). It explains what CMA needs from the partner functions of those irreps,
which convention CMA follows, and how to write coordinates that follow it.

Why the partners must be aligned
--------------------------------

The coordinates of a :math:`d`-fold degenerate irrep come in sets of
:math:`d` partner functions: :math:`(x_1, y_1), (x_2, y_2), \ldots` for an
:math:`E` irrep. Each set can be a perfectly good :math:`E` set on its own and
still be rotated, reflected or have its partners swapped with respect to the
other sets.

When every set transforms with the *same* matrices under the symmetry
operations, the sets are **aligned**, and symmetry fixes the structure of the
force constants (and of G) in that irrep: an :math:`x` coordinate only couples
to :math:`x` coordinates, a :math:`y` coordinate only to :math:`y`
coordinates, and the :math:`x` block equals the :math:`y` block. CMA-2 and
CMA-3 can then skip every :math:`x`-:math:`y` coupling and compute the
:math:`x` block only. For the benzene coordinates of
``examples/5_benzene/molpro/CMA3A/NICs`` that leaves 10 of the 50 candidate
off-diagonal force constants in the :math:`E` irreps.

When the sets are not aligned, :math:`x`-:math:`y` couplings appear that
symmetry would otherwise remove, and the two blocks differ.

What CMA checks
---------------

Set ``check_proj`` (MolSym needed). It runs right after the zmat file is
read, before anything is computed, so it can be combined with
``geom_check`` to check a ``proj`` without running a calculation:

.. code-block:: python

   options = Options(coords="Custom", man_proj=True, check_proj="check",
                     geom_check=True, ...)
   ConcordantModes(options, proj=Proj).run(sym_sort=sym_sort)

What happens depends on what it finds:

.. list-table::
   :header-rows: 1
   :widths: 45 55

   * - Finding
     - ``check_proj = "check"``
   * - A block mixes irreps, or does not hold the irrep's number of columns
     - Error
   * - A partner set does not transform as one copy of its irrep (for example
       :math:`x` of one set listed with :math:`y` of another)
     - Error
   * - The sets of an irrep do not all transform with the same matrices
     - Error, listing each set and the rotation that aligns it
   * - The sets agree with one another but not with MolSym's matrices (a
       lone set, or every set rotated the same way)
     - Warning only: the calculation is not affected

``check_proj = "align"`` rotates every set into MolSym's convention instead
of stopping, and runs with the rotated coordinates. The rotation stays inside
each set, so every block spans the same space as before. The first two
findings are still errors, since no rotation can fix them.

For benzene's coordinates, ``check`` reports, among others::

   E_1u partner set [2, 3]: off by 1.41; aligned by new columns = old columns @ [[0.866, 0.5], [-0.5, 0.866]]

and warns about :math:`E_{1g}`, which has only one pair and so nothing to
couple to.

The convention: MolSym's irrep matrices
---------------------------------------

Only agreement *between* the sets matters for the calculation; the
convention picks one common choice, so that coordinates from different
sources can be compared. CMA uses the matrices MolSym assigns to each irrep,
which are also the matrices MolSym's own symmetry-adapted combinations
(SALCs) transform with. You can print them for your molecule:

.. code-block:: python

   import numpy as np
   from concordantmodes.options import Options
   from concordantmodes.zmat import Zmat
   from concordantmodes.symmetry import Symmetry

   options = Options(coords="Custom", man_proj=True)
   zmat = Zmat(options)
   zmat.run("zmat")
   sym = Symmetry(zmat, options, Proj)
   sym.symtext = sym._make_symtext()
   for symel, m in zip(sym.symtext.symels, sym.symtext.irrep_mats["E_1u"]):
       print("{:11s} {}".format(symel.symbol, np.round(m, 3).tolist()))

and see which atoms each operation leaves in place (this tells you where the
planes and axes are):

.. code-block:: python

   st = sym.symtext
   for s, symel in enumerate(st.symels):
       fixed = [a + 1 for a in range(len(zmat.atom_list)) if st.atom_map[a, s] == a]
       print("{:11s} fixes atoms {}".format(symel.symbol, fixed))

For benzene this gives, among others::

   C_6         [[0.5, -0.866], [0.866, 0.5]]
   sigma_v(0)  [[1.0, -0.0], [-0.0, -1.0]]
   sigma_v(0)  fixes atoms [1, 4, 7, 10]

Read the matrices like this:

* **Operations with a diagonal matrix fix the roles of the partners.** Under
  :math:`\sigma_v(0)`, the plane through atoms 1, 4, 7 and 10, the matrix is
  diag(1, -1): in every :math:`E_{1u}` set, :math:`x` must be symmetric and
  :math:`y` antisymmetric under that plane.
* **A rotation fixes the sign of** :math:`y`. :math:`C_6` acts as a rotation
  by +60 degrees, :math:`x \to 0.5\,x + 0.866\,y`. If one of your sets gives
  -0.866 here, flip the sign of its :math:`y`.

Writing aligned coordinates
---------------------------

1. **Choose the partners by the reference operation.** For each set of
   equivalent primitives, take :math:`x` symmetric and :math:`y`
   antisymmetric under the operation whose matrix is diag(1, -1). In
   benzene, the ring bonds R1-R6 (1-2, 2-3, ..., 6-1) are exchanged by
   :math:`\sigma_v(0)` as R1 and R6, R2 and R5, R3 and R4, so the aligned
   ring-stretch sets are

   ==========  ===========================  ============================
   irrep       :math:`x`                    :math:`y`
   ==========  ===========================  ============================
   E_1u        (1, 0, -1, -1, 0, 1)         (1, 2, 1, -1, -2, -1)
   E_2g        (1, -2, 1, 1, -2, 1)         (1, 0, -1, 1, 0, -1)
   ==========  ===========================  ============================

   The example uses (2, 1, -1, -2, -1, 1) and (0, 1, 1, 0, -1, -1) for
   :math:`E_{1u}`, which are symmetric and antisymmetric under a
   :math:`\sigma_d` plane through bond midpoints instead; that is the
   30-degree rotation ``check_proj`` reports.
2. **Fix the sign of** :math:`y` with one rotation of the principal axis, as
   above.
3. **Watch primitives whose sign changes under the operations** (torsions
   and out-of-plane angles change sign under reflections). The same pattern
   of coefficients does not give the same symmetry for them; check each set.
4. **Let CMA confirm it.** Run with ``check_proj = "check"`` and
   ``geom_check = True``. Or have CMA write the aligned matrix and use it from
   then on:

   .. code-block:: python

      result = sym.check_proj(Proj, sym_sort, align=True)
      np.save("Proj_aligned.npy", result.proj)

When the convention does not matter
-----------------------------------

A lone set of an irrep (benzene's :math:`E_{1g}` pair), or an irrep whose
sets are all rotated alike, couples exactly as aligned sets do, so CMA only
warns. Aligning anyway costs nothing and keeps the coordinates comparable with
MolSym's SALCs, so ``check_proj = "align"`` does it.

Groups with complex irreps
--------------------------

In :math:`C_3, C_{3h}, C_4, S_4, C_6, T, T_h` and similar groups the
:math:`E` "irreps" are pairs of complex-conjugate irreps, :math:`E(1)` and
:math:`E(2)` in MolSym, which has no real matrices for them. ``check_proj``
then treats the real pair as one irrep (reported as, for example, ``E'``) and
aligns every set with the first set of its block. Two limits apply:

* A rotation of a set within itself does not change how it transforms, so
  it is neither detected nor needed. Swapped or reflected partners are
  detected.
* Symmetry still makes the :math:`x` and :math:`y` blocks equal, but
  :math:`x_k`-:math:`y_l` couplings between *different* sets need not vanish
  in these groups.
