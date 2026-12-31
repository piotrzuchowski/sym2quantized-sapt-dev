# Graph Wick engine (`engine="graph"`)

`wicks_double_vac(expr, keep_only_fully_contracted=True, engine="graph")`
and `get_R_nm(n, m, operator, engine="graph")` replace the SymPy
contraction recursion and `substitute_dummies_double_vac` by two modules
built on nauty (through `pynauty`, the `graph` extra):

- `graph_canonicalizer.py` — `canonicalize(expr)`, `term_key(term)`.
  Every term becomes a vertex-coloured graph (tensor — column — slot —
  index). Index vertices are coloured by monomer, Fermi level and spin;
  free `Symbol`s and untagged `Dummy`s are coloured individually and never
  renamed. A tensor's declared symmetries are built into its gadget, so the
  automorphisms of the gadget are exactly the declared group: simultaneous
  column permutations (`t^{ij}_{ab} = t^{ji}_{ba}`) or independent
  permutations of the rows (the denominator `e`); any other group raises
  `NotImplementedError`. Two terms get the same key exactly when they are
  equal up to renaming summation indices; the names come from nauty's
  canonical labelling and follow `substitute_dummies_double_vac`
  (`a, i, p, b, j, q`, spins of one kind sharing the counter). Operators
  left in a term are coloured by position (never reordered: conservative).
- `graph_wick.py` — `wick(expr, ...)`, the fully contracted Wick expansion
  with merging.

`substitute_dummies_double_vac` misses merges that need a non-trivial
relabelling (MP4 triples: 256 terms where 144 are distinct). Since the
SymPy route keeps every term exactly, both routes give the same sum: on
random tensors and term by term after merging both with the canonicaliser.

## The engine

1. Operators become plain data (monomer, creator/annihilator, Fermi
   level, spin). Full contractions are enumerated in the order of
   `_get_contractions_double_vac` (first operator with each allowed partner,
   sign `(-1)^(operators in between)`), with the rules of
   `contraction_double_vac`.
2. Contracted indices are merged with union-find, together with deltas
   already in the term (inside `get_R_nm` deltas between tagged and
   untagged indices stay unevaluated and are resolved by the next Wick
   step). The surviving index follows `evaluate_deltas_double_vac`: the more
   specific one; on a tie the one occurring only in its operator, since it
   may be referenced outside (the projection indices of `get_R_nm`); two
   general indices become a new particle/hole; a spin tag passes to an
   internal survivor, and a delta is kept when its single-use survivor
   would need a tag.
3. Each contraction is fingerprinted from the tensor slots without
   building SymPy objects; one SymPy term per fingerprint, coefficients
   accumulated.

### Pruning

- **Orbit pruning** (SeQuant's topological optimisation, Gaudel et al.,
  arXiv:2511.09943, Sec. II D 3). At every step the first remaining
  operator `i` is contracted with one partner per orbit of the
  automorphism group of the partially contracted term, times the orbit's
  multiplicity. The graph is directed: tensors with their gadgets, a line
  vertex per contraction made (particle/hole), the remaining operators
  attached to their indices (`i` in its own colour), and an edge `a → b`
  for every pair of remaining operators, `a` before `b`, that may fail to
  anticommute (one creator and one annihilator of one monomer, compatible
  levels and spins, not in one normal-ordered tensor). An automorphism is
  then a relabelling of dummies that reorders the remaining string by
  anticommutations only, so the branch of partner `g(j)` is `parity(g)`
  times the branch of `j`. Signs are propagated along nauty's generators;
  opposite signs on one partner mean an odd element in the stabiliser, and
  the orbit sums to zero (pinned by `test_odd_automorphism_cancels`).
- **Projection indices** (`external=` of `wick`, passed by `get_R_nm`).
  Indices occurring once keep their identity, which inside a resolvent
  breaks every symmetry that moves the projection indices. But they are
  summed right after against `Dagger(projector) * e`, which is symmetric in
  each group (holes / particles of each monomer) up to the sign of the
  permutation. So within a group they are interchangeable: an automorphism
  counts with parity(remaining operators) × parity(on the groups), and
  terms related by such permutations are merged with the relative sign read
  off nauty's canonical labelling; a term with an odd automorphism on the
  groups is dropped (it vanishes after the multiplication). **The output of
  `wick(..., external=...)` is correct only after that multiplication**,
  which `get_R_nm` always does.
- **`normal_ordered=("v",)`**: operators of one tensor named there are never
  contracted with each other, as `{...}` would do. The SymPy route has no
  such option (it contracts everything in a bare string), so the default
  is `()`, which reproduces it.
- **`linked=True`** (`wicks_double_vac` only): a branch is abandoned as soon
  as a connected piece of the graph vertices has no uncontracted operator
  left while other pieces exist. Graph vertices are tensors with
  `is_graph_vertex`; denominators do not join pieces, unlike
  `get_only_linked`, which walks through them. Use it only on a final
  expectation value: inside a resolvent, pieces are joined by later steps.

## Restrictions

- Fully contracted terms only (`keep_only_fully_contracted=True`), deltas
  always evaluated (`simplify_kronecker_deltas` is ignored).
- `NO(...)` factors are refused: write the string bare and name the tensor
  in `normal_ordered`.
- Two free `Symbol`s joined by a contraction, or a free index that would
  have to take a spin tag or become more specific, raise
  `NotImplementedError` instead of guessing.
- Tensor symmetry groups other than column or row products raise
  `NotImplementedError`.

## Timing and checks

Times of whole derivations (`<W R W ... W>` chains, RSPT; SAPT dispersion
after Rybak, Jeziorski, Szalewicz, JCP 95, 6576 (1991)), SymPy route +
merging against `engine="graph"`, on one laptop core:

| | SymPy route | graph engine |
|---|---|---|
| MP3 | 1.6 s | 0.05 s |
| E(220)disp T | 6.3 s | 0.14 s |
| MP4 D | 21 s | 0.58 s |
| MP4 T | 355 s | 1.7 s |
| MP4 Q | stopped after > 3 h | 5.2 s |

Every term of these results is identical (fingerprint and coefficient) to
the SymPy route's after merging. MP4 S, D, T and Q, generated with
`generate_einsum`, reproduce Psi4's conventional MP4 of H2O (6-31G and
cc-pVDZ, all electrons) to 3e-16. Those checks live outside this
repository; `tests/test_graph_wick.py` covers the rules on small inputs
(exchange operators, general–general contractions, spin tags through the
resolvent, free indices, odd automorphisms, orbit multiplicities, linked
pruning, two-monomer resolvents, the MP3 chain).
