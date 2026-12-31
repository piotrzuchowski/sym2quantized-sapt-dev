# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

A SymPy-based package for second-quantized operator algebra in **SAPT** (Symmetry-Adapted
Perturbation Theory of intermolecular interactions). It extends SymPy's `sympy.physics.secondquant`
module to handle the **double Fermi vacuum** — the product of two independent Fermi vacuums, one per
monomer (A and B) of a dimer/complex. Standard Wick's theorem assumes a single vacuum; the core of
this package is a generalized Wick's theorem and dummy-index machinery for the two-vacuum case, used
to derive closed-form SAPT energy expressions.

The importable package name is `sym2quantized_sapt` (distribution name `py-quantized-sapt`).
The stray `src/py_quantized_sapt.egg-info/` is leftover build metadata, not a second package.

## Commands

```shell
# Environment + editable install (setup.py is the single source of truth;
# the `dev` extra carries pytest/coverage/black/pylint/pre-commit/build)
python3 -m pip install -e ".[dev]"

# or: conda env create -f environment.yml && conda activate sym2quantized-sapt

# Fast tests (the example-runner and other heavy cases are marked `slow` and skipped by default)
python3 -m pytest ./tests/

# Full suite including slow tests — note the custom `--slow` flag (see tests/conftest.py),
# NOT pytest's built-in `-m` marker selection
python3 -m pytest ./tests/ --slow

# Single test
python3 -m pytest tests/test_sapt_disp.py::test_can_evaluate_sapt_disp_20_energy
# pytest imports the package from this checkout's src/ (`pythonpath` in
# pyproject.toml), whatever is installed; scripts run directly need the
# editable install of this checkout, or PYTHONPATH=src

# Run a derivation script directly
python3 examples/sapt_pol20.py

# Lint / format (black line length is 79; both run in CI via pre-commit)
pre-commit run -a
python3 -m pylint --rcfile=.pylintrc src/
```

CI runs on Python 3.8 (GitHub Actions, `.github/workflows/ci.yml`). Supported range is `>=3.8,<3.13`.

## Version sensitivity

This package subclasses and reuses SymPy `secondquant` internals (`NO`, `contraction`,
`TensorSymbol`, `Dagger`, dummy-substitution logic), so it is tightly coupled to SymPy's
implementation. `setup.py` caps it at `sympy>=1.8.0,<1.13.0` — 1.13 changed `Float`/`int`
equality and breaks coefficient formatting in `code_generator`. Treat SymPy upgrades as breaking
until proven otherwise. Tests assert on exact `latex()` output strings, so they double as
regression guards against SymPy behavior changes.

## Index convention (load-bearing)

Everything keys off SymPy `Dummy` symbols carrying assumptions. Two orthogonal axes:

- **Monomer:** `is_molA=True` or `is_molB=True`. Contractions and KroneckerDeltas across monomers
  evaluate to zero; this is what makes the double-vacuum algebra work.
- **Fermi level:** `above_fermi=True` (particle/virtual), `below_fermi=True` (hole/occupied), or
  neither (general).

Canonical dummy names produced by `substitute_dummies_double_vac`:
`a`=particle-A, `i`=hole-A, `p`=general-A; `b`=particle-B, `j`=hole-B, `q`=general-B (with
`_1, _2, …` suffixes). Create indices with e.g. `symbols("a", is_molA=True, above_fermi=True, cls=Dummy)`.
Spin-tagged indices (`is_alpha` / `is_beta`) are renamed only within their spin, and the spins of
one kind share the counter (α holes `i`, `i_1`; β holes `i_2`, `i_3`). `.name` must never repeat
across spins, because `generate_einsum` identifies indices by name; the bar over a β index
(`\bar{i}_2`, `open_shell.index_latex`) is added in LaTeX output only.
→ `docs/notes/spin-tag-renaming.md`
On the spin-tag route, **name tensors plainly** (`t`, `v`): the tags carry the spin, and
`generate_einsum` appends one spin letter per axis to the array name (`t_rraa_abab`).
Permutation symmetries stay valid, since the spin moves with the index. Per-sector names such
as `t_ab` are an obsolete workaround from when array names were spin-blind.

`substitute_dummies_double_vac(expr, pretty_indices={...})` overrides those names. **That option is
for `latex()` output only — never feed a renamed expression to `generate_einsum`.** Code generation
applies its own psi4numpy mapping (below) on top, so custom names are mangled (`alpha` → `rlphr`)
and names already in the psi4numpy alphabet collapse onto each other: renaming particle-A to `r` and
hole-A to `a` makes both come out as `r`, and the emitted einsum silently contracts the wrong
indices instead of raising. `tests/test_code_generator.py::test_psi4_indices_name_collision` pins
this as `xfail`.

## Typical derivation pipeline

1. Build an operator expression from `DoubleVacuumTensorSymbol` (amplitudes/integrals like
   `v^{pr}_{qs}`) times fermion operators `A, Ad, B, Bd` (imported from `operators`).
   `sapt_utils` provides ready-made builders (`get_V_operator`, `get_Pn_operator`, `get_R_nm`, …).
2. `wicks_double_vac(expr, keep_only_fully_contracted=True)` — apply generalized Wick's theorem,
   evaluate deltas, and canonicalize dummies so equivalent terms collapse.
   `engine="graph"` (here and in `get_R_nm`) does the same with nauty pruning and graph-canonical
   merging, orders of magnitude faster for MP4-size expressions; needs `pynauty` (`graph` extra).
   → `docs/notes/graph-wick.md`
3. `spin_integration(expr)` — RHF spin integration (multiplies each term by `2**(#loops)`).
   **Never on a spin-tagged (UHF) expression:** tags already resolve the spin, so every loop
   would be counted twice; `spin_integration` raises `ValueError` on it
   (`open_shell.has_spin_tags`).
4. Output: `latex(expr)` / `utils.format_expr` for formulas, or `code_generator.generate_einsum`
   for runnable `np.einsum` code (uses psi4numpy index naming: a→r, b→s, i→a, j→b, applied by
   `generate_einsum` itself — the expression must still carry the canonical names at this point).

`examples/sapt_pol20.py` is the canonical end-to-end demonstration (E_pol(10), E_ind(20), E_disp(20)).

**One operator object per factor.** The builders in `sapt_utils` mint fresh `Dummy` indices on
every call, and two factors of a product that hold the *same* `Dummy` are summed over one index
instead of two. So an operator appearing twice in a product has to be built twice:

```python
V = get_V_operator()
expr = V * get_R_nm(1, 1, V)                            # WRONG - one V, shared p, q, r, s
expr = get_V_operator() * get_R_nm(1, 1, get_V_operator())   # right
```

Reusing one object turns the product into a product of traces — `V * V` loses
`v^{ab}_{ij} v^{ij}_{ab}` entirely and keeps only `(v^{ij}_{ij})^2`. Nothing raises. Pinned by
`test_reusing_one_operator_object_in_a_product_collapses_it`. Reusing an operator across
*separate* expressions is fine (`examples/sapt_pol20.py` does it), as is adding terms that share
dummies — the hazard is a single product.

The one deliberate exception is inside `get_R_nm`, which uses its `a_part`/`b_part` twice on
purpose: the resolvent is `sum |ai,bj><ai,bj| / e`, so both sides must carry the same excitation
indices.

**Free vs. summed indices.** A `Dummy` index is a summation index; a plain `Symbol` is free. The
distinction is load-bearing: `get_a_operator`/`get_b_operator` build *free* indices, because the
exchange operator is contracted with overlap integrals by its caller. Building them as `Dummy` makes
the operator identically zero for `n >= 2` — an antisymmetric product summed over a symmetric index
range — and silently collapses everything derived from it; that was a real bug, fixed after 507e35a
and pinned by `test_generated_indicies_are_free`. `get_Pn_operator` and `get_R_nm` do use `Dummy`,
correctly: they contract their own indices within the expression they build.

**Denominators are not graph vertices.** Loop counting (`spin_integration`,
`spin_integration_uhf`) treats every tensor as a Goldstone/Hugenholtz vertex and traces its
`(upper_k, lower_k)` slot pairs as lines, except tensors built with `is_graph_vertex=False`. `get_R_nm` sets that flag on its denominator `e`, whose pairing is arbitrary
under its symmetries. A denominator *multiplied* in without the flag merges separate loops:
`<W R_(2,0) W>` gives `1.5A − B` instead of `2A − B`, and the UHF opposite-spin sector halves.
Nothing raises. Dividing by it (`v / e`) is safe, since a `Pow` is never traced. Pinned by
`tests/test_spin_integrator.py`.

## Module map (`src/sym2quantized_sapt/`)

- `operators.py` — `AnnihilateFermion_A/B`, `CreateFermion_A/B` subclassing SymPy fermion ops +
  a `DoubleFermiVaccum` mixin carrying `is_molA`/`is_molB`. Exported aliases `A, Ad, B, Bd`.
- `double_fermi_vac.py` — **the core.** `wicks_double_vac` (main entry), `NO_double_vac`
  (normal-ordering split into A/B parts), `contraction_double_vac` (same-monomer contractions only),
  `evaluate_deltas_double_vac` (Einstein-summation delta evaluation respecting monomer tags),
  `substitute_dummies_double_vac` (term canonicalization — key to collapsing equivalent terms),
  `get_fully_contracted`, `commutator`, `anticommutator`.
  `_get_ordered_dummies_double_vac` decides the canonical order; it collects dummies in
  `preorder_traversal` order on purpose, because its sort key is not total and a set would hand
  the tie-break to per-process hash randomization. Do not turn it back into `term.atoms(Dummy)`.
- `tensors.py` — `DoubleVacuumTensorSymbol` (symbol + upper/lower index tuples + optional
  permutation symmetries applied at construction + `is_graph_vertex` flag).
- `sapt_utils.py` — operator builders: interaction `V`, exchange operators `get_a/b_operator`,
  permutation operators `get_P2/P4/Pn_operator`, resolvent superoperator `get_R_nm`.
- `spin_integrator/` — spin summation after Wick's theorem.
  - `__init__.py` — `spin_integration` (RHF) + `_loop_partition` / `_count_loops`
    (Goldstone-diagram loops; the partition is what spin bookkeeping keys off).
    It must not import `.uhf`, which imports these helpers back.
  - `uhf.py` — **per-loop UHF route, a frozen proof of concept: not maintained, don't extend
    it** (its known limitations are listed as won't-fix in the notes page).
    `spin_integration_uhf` (one spin label per loop, `2**loops` spin-blocked copies),
    `rhf_collapse` (its consistency gate), block naming (`_blocked` / `_split_block`,
    `SPIN_LABELS`). Blocks are labelled per slot pair (`t_ab`), non-vertex tensors per index
    (`e_ab_ba`). → `docs/notes/uhf-spin-summation.md`
- `open_shell.py` — **spin-tag UHF route, the supported one**: `opposite_spins`,
  `shared_spin_tag`, which `double_fermi_vac` consults so contractions and deltas vanish across
  opposite spins and a delta's surviving index keeps the tag (`_merge_delta_indices` stays in
  the core), `index_latex` (β index printed with a bar), used by the tensor and operator
  printers, and `has_spin_tags`, with which `spin_integration` refuses tagged input. New UHF
  work goes here; it shares no code with the frozen per-loop route (the two agree on UMP2).
  `get_R_nm` works on tagged input unchanged. → `docs/notes/spin-tags.md`
- `sinfinitizer.py` — `sinfinitizer`: expands overlap integrals (S^∞), wiring tensors together in
  all ways and assigning signs from loop/hole-line parity.
- `diagrams.py` — `get_only_linked`: keeps only connected (linked) terms via graph traversal.
- `code_generator.py` — `generate_einsum`: SymPy expression → `np.einsum` source string.
  `density_fitting=True` factorizes every ERI named exactly `v` (intermolecular or
  monomer-only) into two three-index arrays (`v_abrs` → `Qar, Qbs`), one auxiliary index per
  ERI; no other tensor is touched, including spin blocks `v_ab`.
  → `docs/notes/density-fitting.md`
  Array names come from one function, `_array_names`: `symbol_<space letters>`, plus one spin
  letter per axis for a spin-tagged tensor (`t_rraa_abab`, density-fitting factors `Qar_aa`),
  plus the renames (`v_A` → `vA`). A tensor with both tagged and untagged indices raises.
  `array_table(expr, density_fitting=…)` describes every array under exactly those names.
- `graph_canonicalizer.py` — `canonicalize` / `term_key`: nauty canonical form of a term
  (tensor–column–slot–index graph, symmetries as gadgets), merging and canonical names. Used by
  `engine="graph"`; works on any SymPy-route output too.
- `graph_wick.py` — `wick`: the `engine="graph"` Wick engine (plain-data recursion with the rules
  of `contraction_double_vac` / `evaluate_deltas_double_vac`, orbit pruning with signed
  automorphisms, projection-index symmetry for `get_R_nm`, `normal_ordered`, `linked`).
  Imported lazily, so the package works without `pynauty`. → `docs/notes/graph-wick.md`
- `utils.py` — `format_expr` (LaTeX align formatting), `timeit` decorator.

## Conventions

- `TODO.md` is a human-maintained list of goals only. Investigation notes and post-mortems go in
  `docs/notes/`, one file per topic, and `TODO.md` links to them — do not grow `TODO.md` with detail.
- `examples/*.py` are executable derivation scripts; `tests/test_examples.py` runs each (except the
  `EXAMPLES_BLACKLIST`, currently empty) as a subprocess under the `slow` marker and asserts a zero
  exit code. Adding an example automatically adds it to that slow test.
- The Polish-flavored spellings in identifiers/docstrings (`DoubleFermiVaccum`, `Prepers`,
  `indicies`, `coresponding`) are established API names — match existing spelling rather than
  "correcting" it, or you will break imports and tests.
