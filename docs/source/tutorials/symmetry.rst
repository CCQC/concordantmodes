Using symmetry
==============

Force constants between coordinates of different symmetry species
(irreducible representations) vanish by symmetry, so they need not be
computed. CMA can exploit this in two ways.

Automatic: MolSym
-----------------

With ``molsym_symmetry = true`` CMA uses the MolSym package to determine the
point group and build symmetry-adapted linear combinations (SALCs) of the
internal coordinates, and only computes force constants within each
symmetry block. Install MolSym first (``pip install -e ".[symmetry]"``).

This follows ``examples/3_Ammonia/molpro/CMA0A`` (:math:`C_{3v}` ammonia with
three stretches, three bends and three out-of-plane coordinates):

.. literalinclude:: ../../../examples/3_Ammonia/molpro/CMA0A/zmat
   :caption: zmat

.. code-block:: toml
   :caption: cma.toml

   coords = "Custom"
   molsym_symmetry = true
   program_a = "molpro"
   program_b = "molpro"
   cart_insert_a = 7
   cart_insert_b = 7

.. code-block:: console

   $ cma run
   Level B: wrote 27 molpro inputs to DispsB/

Without symmetry the same input needs 43 level-B calculations. The final
frequencies are labelled with their irreducible representation and
degeneracy.

``subgroup`` runs the analysis in a subgroup of the full point group (for
example ``"C2v"``), and ``exploit_pm_symm`` / ``only_TSIR`` skip further
displacements that are equivalent by symmetry.

Manual: your own symmetry coordinates
-------------------------------------

You can also supply symmetry coordinates yourself, from a Python script
(``examples/2_Methanol/molpro/CMA0A/manual_sym``). The projection matrix
``Proj`` turns the twelve primitive internal coordinates into symmetry
coordinates, and ``sym_sort`` lists which of them belong to each irreducible
representation (here :math:`A'` and :math:`A''` of :math:`C_s` methanol):

.. literalinclude:: ../../../examples/2_Methanol/molpro/CMA0A/manual_sym/main.py
   :caption: main.py
   :lines: 5-

With ``man_proj = True`` CMA uses ``Proj`` instead of building its own
coordinates, and with ``sym_sort`` it only computes force constants between
coordinates of the same irreducible representation.

Checking a hand-built projection matrix
---------------------------------------

Hand-built coordinates are easy to get subtly wrong. With ``check_proj``
(MolSym needed) CMA checks ``Proj`` against the symmetry operations of the
molecule before anything is computed, also together with ``geom_check``:

* every ``sym_sort`` block must be closed under the symmetry operations and
  hold a single irreducible representation (without ``sym_sort``, every
  column must belong to a single irrep, and the blocks are found for you);
* for a degenerate irrep, each set of partner functions (consecutive groups
  of *d* columns in a flat block, or a nested block
  ``[[x1, x2, ...], [y1, y2, ...]]``) must transform as one copy of the irrep;
* the partner sets must be *aligned*: all of them must transform with the
  same matrices, MolSym's irrep matrices (for pairs of complex-conjugate
  irreps, as in :math:`C_3` or :math:`C_{3h}`, those of the first set). Only
  then do F and G have the same block for each partner and no coupling
  between partners.

``check_proj = "check"`` stops with a message that lists each misaligned set
and the rotation that fixes it; ``check_proj = "align"`` applies those
rotations (within each set, so every block spans the same space) and runs
with the aligned coordinates. The same check is available from Python as
``Symmetry.check_proj(proj, sym_sort, align=...)``.

The benzene natural internal coordinates of
``examples/5_benzene/molpro/CMA3A/NICs`` are symmetry adapted, but several
of their :math:`E` pairs are rotated by 30 or 90 degrees with respect to the
others; ``check_proj = "align"`` puts them in line. See
:doc:`../user_guide/degenerate_coordinates` for the convention and how to
write coordinates that follow it.
