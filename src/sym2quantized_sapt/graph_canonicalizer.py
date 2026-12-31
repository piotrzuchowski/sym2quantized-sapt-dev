"""Graph-canonical merging of terms (nauty, through pynauty).

Replaces `substitute_dummies_double_vac` after Wick's theorem and delta
evaluation. Every term is turned into a vertex-coloured graph:

    tensor vertex -- (column vertex) -- slot vertex -- index vertex

* An index vertex is coloured by everything the index runs over (monomer,
  Fermi level, spin), so an index is only ever renamed onto one of the same
  class. Free indices (plain ``Symbol``) and ``Dummy`` indices without a
  monomer tag are coloured individually and are never renamed.
* A tensor's declared permutation symmetries are built into its gadget, so
  that the automorphisms of the gadget are exactly the declared group:
    - simultaneous permutations of (upper_k, lower_k) columns
      (e.g. t^{ij}_{ab} = t^{ji}_{ba}): one vertex per column, columns of one
      orbit share a colour;
    - independent permutations of the upper and of the lower row
      (e.g. the resolvent denominator e): slots of one orbit share a colour.
  Any other group is refused (``NotImplementedError``), never approximated.
* Operators left in a term (not fully contracted) are coloured by their
  position in the string, so they are never reordered: such terms merge
  only when their strings agree position by position. That is
  conservative: it can miss a merge, never make a wrong one.

nauty (through pynauty) gives a certificate - two terms are equal up to a
renaming of summation indices exactly when their keys agree - and a
canonical labelling, from which the new index names are taken. The names
follow `substitute_dummies_double_vac`: a, a_1, ... particles of A, i holes
of A, p general of A, b / j / q for B; the spins of one kind share the
counter, untagged first, then alpha, then beta.

DoubleVacuumTensorSymbol symmetries are unsigned, and a fully contracted
term holds no operators, so renaming never produces a sign.
"""

from collections import Counter, defaultdict
from functools import lru_cache

import pynauty
from sympy import Add, Dummy, KroneckerDelta, Mul, Pow, S
from sympy.physics.secondquant import NO, FermionicOperator

from .double_fermi_vac import (
    _INDEX_KINDS,
    _index_class,
    _index_kind,
    _spin_rank,
)
from .tensors import DoubleVacuumTensorSymbol

__all__ = ["canonicalize", "term_key", "CanonicalizationError"]

_DEFAULT_NAMES = {
    "above_molA": "a",
    "above_molB": "b",
    "below_molA": "i",
    "below_molB": "j",
    "general_molA": "p",
    "general_molB": "q",
}


class CanonicalizationError(TypeError):
    """A factor of a term that the canonicaliser does not understand."""


# ---------------------------------------------------------------- groups


def _compose(g, h):
    """(g h) acting on positions: first h, then g."""
    return tuple(h[k] for k in g)


def _closure(gens, n):
    ident = tuple(range(n))
    group = {ident}
    frontier = [ident]
    while frontier:
        new = []
        for x in frontier:
            for g in gens:
                y = _compose(g, x)
                if y not in group:
                    group.add(y)
                    new.append(y)
        frontier = new
    return group


def _orbits(group, n):
    orbit_of = list(range(n))
    for k in range(n):
        orbit_of[k] = min(g[k] for g in group)
    return orbit_of


def _is_full_symmetric_on_orbits(group, n):
    """Whether the group is the direct product of the symmetric groups of
    its orbits, the only case a colouring can represent exactly."""
    orbit_of = _orbits(group, n)
    size = 1
    for count in Counter(orbit_of).values():
        for f in range(2, count + 1):
            size *= f
    return len(group) == size, orbit_of


@lru_cache(maxsize=None)
def _gadget(nu, nl, symmetries):
    """Classify the declared symmetry group of a tensor.

    Returns ("columns", column_orbits) or ("rows", upper_orbits,
    lower_orbits)."""
    pairs = [
        (tuple(int(x) for x in u), tuple(int(x) for x in l))
        for u, l in symmetries
    ]
    n = nu + nl
    gens = [u + tuple(nu + x for x in l) for u, l in pairs]
    group = _closure(gens, n)

    if nu == nl and all(
        g[:nu] == tuple(x - nu for x in g[nu:]) for g in group
    ):
        col_group = {g[:nu] for g in group}
        ok, orbit_of = _is_full_symmetric_on_orbits(col_group, nu)
        if ok:
            return ("columns", tuple(orbit_of))

    up = {g[:nu] for g in group}
    lo = {tuple(x - nu for x in g[nu:]) for g in group}
    if len(group) == len(up) * len(lo):
        ok_u, orb_u = _is_full_symmetric_on_orbits(up, nu)
        ok_l, orb_l = _is_full_symmetric_on_orbits(lo, nl)
        if ok_u and ok_l:
            return ("rows", tuple(orb_u), tuple(orb_l))

    raise NotImplementedError(
        f"symmetry group {symmetries} of a ({nu},{nl}) tensor is neither "
        "a column nor a row product of symmetric groups"
    )


# ---------------------------------------------------------------- terms


def _is_renamed(index):
    return isinstance(index, Dummy) and _index_kind(index.assumptions0)


def _index_colour(index):
    if _is_renamed(index):
        return "idx|" + repr(_index_class(index))
    # free Symbol or an untagged Dummy: identity matters, never renamed
    kind = "dummy" if isinstance(index, Dummy) else "free"
    extra = index.dummy_index if isinstance(index, Dummy) else ""
    return (
        f"fix|{kind}|{index.name}|{extra}|{sorted(index.assumptions0.items())}"
    )


class _Graph:
    def __init__(self):
        self.colours = []
        self.edges = defaultdict(set)
        self.index_vertex = {}

    def vertex(self, colour):
        self.colours.append(colour)
        return len(self.colours) - 1

    def edge(self, x, y):
        self.edges[x].add(y)
        self.edges[y].add(x)

    def index(self, idx):
        if idx not in self.index_vertex:
            self.index_vertex[idx] = self.vertex(_index_colour(idx))
        return self.index_vertex[idx]


def _add_tensor(graph, tensor, colour):
    upper, lower = tuple(tensor.upper), tuple(tensor.lower)
    gadget = _gadget(
        len(upper),
        len(lower),
        tuple((tuple(u), tuple(l)) for u, l in tensor.symmetries),
    )
    t = graph.vertex(colour)
    if gadget[0] == "columns":
        orbit_of = gadget[1]
        for k, (u, l) in enumerate(zip(upper, lower)):
            c = graph.vertex(f"{colour}|col{orbit_of[k]}")
            graph.edge(t, c)
            su = graph.vertex(f"{colour}|col{orbit_of[k]}|u")
            sl = graph.vertex(f"{colour}|col{orbit_of[k]}|l")
            graph.edge(c, su)
            graph.edge(c, sl)
            graph.edge(su, graph.index(u))
            graph.edge(sl, graph.index(l))
    else:
        _, orb_u, orb_l = gadget
        for row, idxs, orbs in (("u", upper, orb_u), ("l", lower, orb_l)):
            for idx, orb in zip(idxs, orbs):
                s = graph.vertex(f"{colour}|{row}{orb}")
                graph.edge(t, s)
                graph.edge(s, graph.index(idx))


def _tensor_colour(tensor, exponent=1):
    return (
        f"T|{tensor.symbol}|{len(tensor.upper)},{len(tensor.lower)}|"
        f"{tuple(tensor.symmetries)}|{tensor.is_graph_vertex}|^{exponent}"
    )


def _add_factor(graph, factor, scalars, op_position):
    if isinstance(factor, DoubleVacuumTensorSymbol):
        _add_tensor(graph, factor, _tensor_colour(factor))
    elif isinstance(factor, KroneckerDelta):
        t = graph.vertex("delta")
        for idx in factor.args:
            s = graph.vertex("delta|slot")
            graph.edge(t, s)
            graph.edge(s, graph.index(idx))
    elif isinstance(factor, Pow) and isinstance(
        factor.base, DoubleVacuumTensorSymbol
    ):
        _add_tensor(
            graph, factor.base, _tensor_colour(factor.base, factor.exp)
        )
    elif isinstance(factor, FermionicOperator):
        t = graph.vertex(f"op|{type(factor).__name__}|{op_position[0]}")
        op_position[0] += 1
        graph.edge(t, graph.index(factor.args[0]))
    elif isinstance(factor, NO):
        start = graph.vertex(f"NO|{op_position[0]}")
        op_position[0] += 1
        for op in Mul.make_args(factor.args[0]):
            if not isinstance(op, FermionicOperator):
                raise CanonicalizationError(f"in NO: {op!r}")
            t = graph.vertex(f"op|{type(op).__name__}|{op_position[0]}")
            op_position[0] += 1
            graph.edge(start, t)
            graph.edge(t, graph.index(op.args[0]))
    elif not factor.atoms(Dummy) and factor.is_commutative:
        scalars.append(factor)
    else:
        raise CanonicalizationError(f"cannot canonicalize factor {factor!r}")


def term_key(term):
    """(key, canonical_order, coefficient, rest) of one term.

    ``key`` is equal for two terms exactly when they are equal up to a
    renaming of their summation indices (and the numerical coefficient).
    ``canonical_order`` lists the renamed indices in canonical order."""
    coeff, rest = term.as_coeff_Mul()
    graph = _Graph()
    scalars = []
    op_position = [0]
    for factor in Mul.make_args(rest):
        if factor == S.One:
            continue
        _add_factor(graph, factor, scalars, op_position)

    scalar_key = tuple(sorted(str(s) for s in scalars))
    n = len(graph.colours)
    if n == 0:
        return (scalar_key,), [], coeff, rest

    distinct = sorted(set(graph.colours))
    cells = {c: set() for c in distinct}
    for v, c in enumerate(graph.colours):
        cells[c].add(v)
    g = pynauty.Graph(
        n,
        directed=False,
        adjacency_dict={k: sorted(v) for k, v in graph.edges.items()},
        vertex_coloring=[cells[c] for c in distinct],
    )
    certificate = pynauty.certificate(g)
    colour_profile = tuple((c, len(cells[c])) for c in distinct)
    key = (scalar_key, colour_profile, certificate)

    label = pynauty.canon_label(g)  # label[k] = vertex at canonical place k
    place = {v: k for k, v in enumerate(label)}
    order = sorted(
        (idx for idx in graph.index_vertex if _is_renamed(idx)),
        key=lambda idx: place[graph.index_vertex[idx]],
    )
    return key, order, coeff, rest


def _naming_order(index_class):
    assumptions = dict(index_class)
    kind = _index_kind(assumptions)
    return (_INDEX_KINDS.index(kind), _spin_rank(assumptions), index_class)


def canonicalize(expr, names=None):
    """Merge the terms of ``expr`` that are equal up to a renaming of
    summation indices, and give the indices canonical names.

    Use it in place of ``substitute_dummies_double_vac``, on the output of
    ``wicks_double_vac(..., substitute_dummies=False)``. The result can go
    on to ``get_only_linked``, ``spin_integration`` and ``generate_einsum``.
    """
    names = dict(_DEFAULT_NAMES, **(names or {}))
    groups = {}
    for term in Add.make_args(expr.expand()):
        if term == S.Zero:
            continue
        key, order, coeff, rest = term_key(term)
        if key in groups:
            groups[key][0] += coeff
        else:
            groups[key] = [coeff, rest, order]

    # one pool per index class, as large as the most indices of the class
    # in one term; classes of one kind share the name counter
    pool_sizes = Counter()
    for coeff, rest, order in groups.values():
        for cls, count in Counter(_index_class(i) for i in order).items():
            pool_sizes[cls] = max(pool_sizes[cls], count)
    pools = {}
    counters = dict.fromkeys(_INDEX_KINDS, 0)
    for cls in sorted(pool_sizes, key=_naming_order):
        assumptions = dict(cls)
        kind = _index_kind(assumptions)
        pool = []
        for _ in range(pool_sizes[cls]):
            k = counters[kind]
            name = names[kind] if k == 0 else f"{names[kind]}_{k}"
            pool.append(Dummy(name, **assumptions))
            counters[kind] += 1
        pools[cls] = pool

    out = []
    for coeff, rest, order in groups.values():
        if coeff == 0:
            continue
        taken = Counter()
        mapping = {}
        for idx in order:
            cls = _index_class(idx)
            mapping[idx] = pools[cls][taken[cls]]
            taken[cls] += 1
        out.append(coeff * rest.xreplace(mapping))
    return Add(*out)
