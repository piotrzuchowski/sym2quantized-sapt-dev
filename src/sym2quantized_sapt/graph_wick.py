"""Fully contracted Wick's theorem on plain data, with graph pruning.

``wick`` replaces ``wicks_double_vac(expr, keep_only_fully_contracted=True,
substitute_dummies=False)`` followed by merging of equal terms; it is
reached through ``wicks_double_vac(..., engine="graph")`` and
``get_R_nm(..., engine="graph")``. Same rules as the SymPy route:

1. Operators are reduced to plain data (monomer, creator or annihilator,
   Fermi level, spin). Full contractions are enumerated recursively in
   the order of ``_get_contractions_double_vac``: the first operator with
   each allowed partner, sign (-1)^(operators in between). Allowed, as in
   ``contraction_double_vac``: same monomer, not opposite spins;
   annihilator-creator if neither index is occupied (a particle line),
   creator-annihilator if neither is virtual (a hole line).
2. Contracted indices are merged with union-find, together with deltas
   already in the term, and the surviving index follows
   ``evaluate_deltas_double_vac``: the more specific index survives; with
   equal information the one occurring only in its operator (it may be
   referenced outside, as the projection indices of ``get_R_nm``); two
   general indices become a new particle / hole index; a spin tag passes
   to an internal survivor, while a delta is kept when its single-use
   survivor would have to take a tag.
3. Every contraction is fingerprinted with nauty from the tensor slots
   (the graph of ``graph_canonicalizer``) without building SymPy objects;
   one SymPy term is built per fingerprint and coefficients accumulate.

Pruning (``_Search``):

* topological: at every step the first remaining operator is contracted
  with one partner per orbit of the automorphism group of the partially
  contracted term, times the orbit's signed multiplicity (SeQuant,
  Gaudel et al., arXiv:2511.09943, Sec. II D 3).
* normal_ordered: operators of one tensor named there are never
  contracted with each other.
* linked: branches that can no longer give a linked term are abandoned.
* external (used by ``get_R_nm``): the projection indices are
  interchangeable within their groups, with the sign of the permutation,
  because the caller sums them against Dagger(projector) * e.

See docs/notes/graph-wick.md.
"""

from collections import Counter

import pynauty
from sympy import Add, Dummy, KroneckerDelta, Mul, Pow, S, Symbol
from sympy.physics.secondquant import NO, FermionicOperator

from .operators import (
    AnnihilateFermion_A,
    AnnihilateFermion_B,
    CreateFermion_A,
    CreateFermion_B,
)
from .tensors import DoubleVacuumTensorSymbol as DVT

from .graph_canonicalizer import _Graph, _add_tensor, _tensor_colour

_OPS = {
    CreateFermion_A: ("A", True),
    AnnihilateFermion_A: ("A", False),
    CreateFermion_B: ("B", True),
    AnnihilateFermion_B: ("B", False),
}


def _level(idx):
    a = idx.assumptions0
    return (
        "o" if a.get("below_fermi") else "v" if a.get("above_fermi") else "g"
    )


def _spin(idx):
    a = idx.assumptions0
    return "a" if a.get("is_alpha") else "b" if a.get("is_beta") else ""


def _pair_rule(x, y):
    """level of the contracted line for x before y, or None"""
    (mx, cx, lx, sx), (my, cy, ly, sy) = x, y
    if mx != my or (sx and sy and sx != sy):
        return None
    if not cx and cy:  # annihilator, creator: particles
        return None if "o" in (lx, ly) else "v"
    if cx and not cy:  # creator, annihilator: holes
        return None if "v" in (lx, ly) else "o"
    return None


class _Token:
    """a merged index that does not exist yet as a Dummy: a new particle
    or hole of two general indices, or a survivor that takes a spin tag"""

    __slots__ = ("assumptions", "name", "_dummy")

    def __init__(self, name, assumptions):
        self.name, self.assumptions, self._dummy = name, assumptions, None

    def dummy(self):
        if self._dummy is None:
            self._dummy = Dummy(self.name, **self.assumptions)
        return self._dummy


def _assumptions(idx):
    return {
        k: v
        for k, v in idx.assumptions0.items()
        if k
        in (
            "is_molA",
            "is_molB",
            "above_fermi",
            "below_fermi",
            "is_alpha",
            "is_beta",
        )
    }


_ZERO = object()


def _resolve(pairs, count):
    """Merge index classes. pairs: (x, y, level or None) from contractions
    (level = particle 'v' / hole 'o' line) and from deltas already in the
    term (None). Returns (rep, kept) - rep maps every merged index to its
    representative (an index or a _Token), kept lists deltas left
    unevaluated - or _ZERO when a class is empty (occupied with virtual,
    two monomers, opposite spins)."""
    parent = {}

    def find(z):
        parent.setdefault(z, z)
        while parent[z] is not z:
            parent[z] = parent[parent[z]]
            z = parent[z]
        return z

    restrict = {}
    for x, y, lev in pairs:
        rx, ry = find(x), find(y)
        if rx is not ry:
            parent[rx] = ry
        if lev is not None:
            restrict[find(y)] = restrict.get(find(y), set()) | {lev}
    classes = {}
    for z in parent:
        classes.setdefault(find(z), []).append(z)
    lev_of = {}
    for root in list(restrict):
        lev_of[find(root)] = lev_of.get(find(root), set()) | restrict[root]

    rep, kept = {}, []
    for root, members in classes.items():
        levels = {_level(z) for z in members} - {"g"} | lev_of.get(root, set())
        monos = {
            "A" if z.assumptions0.get("is_molA") else "B" for z in members
        }
        tags = {_spin(z) for z in members} - {""}
        if len(levels) > 1 or len(monos) > 1 or len(tags) > 1:
            return _ZERO
        level = levels.pop() if levels else "g"
        tag = tags.pop() if tags else ""
        free = [z for z in members if not isinstance(z, Dummy)]
        if free:
            if len(free) > 1:
                raise NotImplementedError(f"two free indices joined: {free}")
            f = free[0]
            if _level(f) != level and level != "g":
                raise NotImplementedError(
                    f"free index {f} less specific than its class"
                )
            if tag and not _spin(f):
                raise NotImplementedError(f"free index {f} would take a tag")
            for z in members:
                rep[z] = f
            continue
        cands = [z for z in members if _level(z) == level]
        if not cands:  # all general, line restricted
            a = _assumptions(members[0])
            a.pop("is_alpha", None)
            a.pop("is_beta", None)
            a["above_fermi" if level == "v" else "below_fermi"] = True
            if tag:
                a["is_alpha" if tag == "a" else "is_beta"] = True
            tok = _Token("a" if level == "v" else "i", a)
            for z in members:
                rep[z] = tok
            continue
        external = [z for z in cands if count[z] == 1]
        if len(external) > 1:
            kept += list(zip(members, members[1:]))
            continue
        surv = external[0] if external else cands[0]
        if tag and not _spin(surv):
            if count[surv] == 1:
                kept += list(zip(members, members[1:]))
                continue
            a = _assumptions(surv)
            a["is_alpha" if tag == "a" else "is_beta"] = True
            surv = _Token(surv.name, a)
        for z in members:
            rep[z] = surv
    return rep, kept


class _ClassGraph(_Graph):
    """index vertices are merged classes; fixed classes keep their identity;
    ext: index -> group number, indices interchangeable within a group"""

    def __init__(self, rep, fixed, ext=None):
        super().__init__()
        self.rep, self.fixed, self.ext = rep, fixed, ext or {}

    def index(self, idx):
        r = self.rep.get(idx, idx)
        if r not in self.index_vertex:
            if r in self.ext:
                colour = f"ext|{self.ext[r]}"
            elif isinstance(r, _Token):
                colour = "idx|" + repr(sorted(r.assumptions.items()))
            elif r in self.fixed or not isinstance(r, Dummy):
                colour = f"fix|{id(r)}"
            else:
                colour = "idx|" + repr(sorted(_assumptions(r).items()))
            self.index_vertex[r] = self.vertex(colour)
        return self.index_vertex[r]


def _key(graph, scalar_key):
    n = len(graph.colours)
    if n == 0:
        return (scalar_key,)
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
    return (
        scalar_key,
        tuple((c, len(cells[c])) for c in distinct),
        pynauty.certificate(g),
    )


def _nauty(graph, directed=False):
    n = len(graph.colours)
    distinct = sorted(set(graph.colours))
    cells = {c: set() for c in distinct}
    for v, c in enumerate(graph.colours):
        cells[c].add(v)
    g = pynauty.Graph(
        n,
        directed=directed,
        adjacency_dict={k: sorted(v) for k, v in graph.edges.items()},
        vertex_coloring=[cells[c] for c in distinct],
    )
    return g, tuple((c, len(cells[c])) for c in distinct)


def _group_parity(position, groups):
    """product over groups of the parity of the order of their members'
    positions (vertex -> integer)"""
    sign = 1
    for grp in groups:
        sign *= _parity_of_sequence([position[v] for v in grp])
    return sign


def _parity_of_sequence(seq):
    order = sorted(range(len(seq)), key=seq.__getitem__)
    return _parity(dict(enumerate(order)))


def _key_signed(graph, scalar_key, groups):
    """key with external groups coloured by group, the sign of the term
    relative to its canonical form (parity of the canonical order of each
    group's members), and whether an automorphism permutes some group's
    members oddly (then the symmetrised term vanishes)."""
    g, profile = _nauty(graph)
    vgroups = []
    for grp in groups:
        if any(x not in graph.index_vertex for x in grp):
            raise NotImplementedError("a projection index left the term")
        vgroups.append([graph.index_vertex[x] for x in grp])
    lab = pynauty.canon_label(g)
    position = {v: k for k, v in enumerate(lab)}
    key = (scalar_key, profile, pynauty.certificate(g))
    return key, _group_parity(position, vgroups), g, vgroups


def _perm_parity_on_groups(gen, vgroups):
    """parity of an automorphism (vertex -> image) on the group members;
    it maps every group onto itself"""
    sign = 1
    for grp in vgroups:
        sign *= _parity({v: gen[v] for v in grp})
    return sign


def _odd_automorphism(g, vgroups):
    return any(
        _perm_parity_on_groups(gen, vgroups) < 0
        for gen in pynauty.autgrp(g)[0]
    )


def _split(term):
    coeff, rest = term.as_coeff_Mul()
    tensors, ops, scalars = [], [], []
    for f in Mul.make_args(rest):
        if f == S.One:
            continue
        if isinstance(f, FermionicOperator):
            ops.append(f)
        elif isinstance(f, NO):
            raise NotImplementedError("NO(...) factors: write the string bare")
        elif isinstance(f, (DVT, KroneckerDelta)) or (
            isinstance(f, Pow) and isinstance(f.base, DVT)
        ):
            tensors.append(f)
        elif f.is_commutative and not f.atoms(Dummy):
            scalars.append(f)
        else:
            raise NotImplementedError(f"factor {f!r}")
    return coeff, tensors, ops, scalars


def _add_graph_factor(graph, f):
    if isinstance(f, DVT):
        _add_tensor(graph, f, _tensor_colour(f))
    elif isinstance(f, Pow):
        _add_tensor(graph, f.base, _tensor_colour(f.base, f.exp))
    else:  # KroneckerDelta
        t = graph.vertex("delta")
        for idx in f.args:
            s = graph.vertex("delta|slot")
            graph.edge(t, s)
            graph.edge(s, graph.index(idx))


def _conflict(x, y, gx, gy):
    """True if the two operators may fail to anticommute: one creator and
    one annihilator of one monomer, levels and spins compatible, not in
    the same normal-ordered tensor. Automorphisms must keep the order of
    every such pair."""
    (mx, cx, lx, sx), (my, cy, ly, sy) = x, y
    if mx != my or cx == cy or {lx, ly} == {"o", "v"}:
        return False
    if sx and sy and sx != sy:
        return False
    return not (gx is not None and gx == gy)


def _parity(perm):
    """+1 / -1 for a permutation given as a dict"""
    seen, sign = set(), 1
    for start in perm:
        if start in seen:
            continue
        length, k = 0, start
        while k not in seen:
            seen.add(k)
            k = perm[k]
            length += 1
        if length % 2 == 0:
            sign = -sign
    return sign


class _Search:
    """Recursive full contraction of one term.

    topological: at every step the first remaining operator i is
    contracted only with one partner per orbit of the automorphism group
    of the partially contracted term (tensors with their symmetries,
    contraction lines, remaining operators with i singled out, directed
    edges keeping the order of every pair of operators that may fail to
    anticommute). An automorphism is a relabelling of dummy indices that
    maps the remaining string to a reordering of itself made of
    anticommutations only, so the branch of partner j' = g(j) equals
    parity(g) times the branch of j. The orbit contributes
    (sum of the parities) x branch(j); an orbit whose stabiliser holds an
    odd element contributes zero.

    linked: a branch is abandoned as soon as some connected piece of the
    graph vertices (tensors with is_graph_vertex; denominators do not join
    pieces) has no uncontracted operator
    left while other pieces exist."""

    def __init__(
        self,
        tensors,
        in_deltas,
        info,
        idxs,
        group,
        fixed,
        topological,
        linked,
        ext=None,
    ):
        self.info, self.idxs, self.group = info, idxs, group
        ext = ext or {}
        # interchangeable external indices (resolvent projectors): the
        # caller multiplies by Dagger(projector) * e, which changes sign
        # with every odd permutation within a group, so an automorphism
        # counts with parity(remaining operators) x parity(on the groups)
        groups = {}
        for x, gnum in ext.items():
            groups.setdefault(gnum, []).append(x)
        self.ext_groups = [grp for grp in groups.values() if len(grp) > 1]
        self.topological, self.linked = topological, linked
        n = len(info)
        self.conf = [
            [_conflict(info[a], info[b], group[a], group[b]) for b in range(n)]
            for a in range(n)
        ]
        self.allowed = [[None] * n for _ in range(n)]
        for a in range(n):
            for b in range(a + 1, n):
                if group[a] is not None and group[a] == group[b]:
                    continue
                self.allowed[a][b] = _pair_rule(info[a], info[b])
        self.nodes = self.zero_orbits = self.odd_images = 0
        if topological:
            g = _ClassGraph({}, fixed, ext)
            for f in tensors:
                _add_graph_factor(g, f)
            for d in in_deltas:
                _add_graph_factor(g, d)
            for x in idxs:
                g.index(x)
            self.base = g
            self.ext_vertices = [
                [g.index_vertex[x] for x in grp] for grp in self.ext_groups
            ]
            self.op_colour = [f"op|{m}|{c}|{l}|{sp}" for m, c, l, sp in info]
        if linked:
            verts = [
                set(f.upper) | set(f.lower)
                for f in tensors
                if isinstance(f, DVT)
                and f.is_graph_vertex
                and (len(f.upper) + len(f.lower))
            ]
            self.n_vert = len(verts)
            # a vertex without indices (V_0) is a piece of its own that no
            # contraction can join: with any other vertex, unlinked
            self.n_scalar = sum(
                1
                for f in tensors
                if isinstance(f, DVT)
                and f.is_graph_vertex
                and not (len(f.upper) + len(f.lower))
            )
            parent = {}
            for t, ix in enumerate(verts):
                for x in ix:
                    parent.setdefault(("t", t), ("t", t))
                    self._union(parent, ("t", t), x)
            for d in in_deltas:
                self._union(parent, d.args[0], d.args[1])
            self.link_base = parent

    @staticmethod
    def _find(parent, z):
        parent.setdefault(z, z)
        while parent[z] != z:
            parent[z] = parent[parent[z]]
            z = parent[z]
        return z

    def _union(self, parent, x, y):
        rx, ry = self._find(parent, x), self._find(parent, y)
        if rx != ry:
            parent[rx] = ry

    def _unlinkable(self, rem, ps):
        if self.n_scalar and self.n_vert + self.n_scalar > 1:
            return True
        if self.n_vert < 2:
            return False
        parent = dict(self.link_base)
        for a, b, _ in ps:
            self._union(parent, self.idxs[a], self.idxs[b])
        roots = {self._find(parent, ("t", t)) for t in range(self.n_vert)}
        if len(roots) < 2:
            return False
        live = {self._find(parent, self.idxs[k]) for k in rem}
        return not roots <= live

    def _orbits(self, rem, ps, i, cands):
        """[(j, multiplicity)] one per orbit of the candidates"""
        g0 = self.base
        colours = list(g0.colours)
        out = {v: set(w) for v, w in g0.edges.items()}

        def vertex(c):
            colours.append(c)
            return len(colours) - 1

        def edge(x, y):
            out.setdefault(x, set()).add(y)
            out.setdefault(y, set()).add(x)

        iv = g0.index_vertex
        for a, b, lev in ps:
            line = vertex(f"line|{lev}")
            edge(line, iv[self.idxs[a]])
            edge(line, iv[self.idxs[b]])
        opv = {}
        for k in rem:
            opv[k] = vertex("op|current" if k == i else self.op_colour[k])
            edge(opv[k], iv[self.idxs[k]])
        for x, a in enumerate(rem):
            for b in rem[x + 1 :]:
                if self.conf[a][b]:
                    out.setdefault(opv[a], set()).add(opv[b])
        cells = {}
        for v, c in enumerate(colours):
            cells.setdefault(c, set()).add(v)
        graph = pynauty.Graph(
            len(colours),
            directed=True,
            adjacency_dict={v: sorted(w) for v, w in out.items()},
            vertex_coloring=[cells[c] for c in sorted(cells)],
        )
        gens = pynauty.autgrp(graph)[0]
        back = {v: k for k, v in opv.items()}
        perms = []
        for gen in gens:
            pi = {k: back[gen[opv[k]]] for k in rem}
            if any(pi[k] != k for k in cands):
                par = _parity(pi)
                if self.ext_vertices:
                    par *= _perm_parity_on_groups(gen, self.ext_vertices)
                perms.append((pi, par))
        if not perms:
            return [(j, 1) for j in cands]
        result, done = [], set()
        for j in cands:
            if j in done:
                continue
            sign = {j: 1}
            stack, bad = [j], False
            while stack:
                x = stack.pop()
                for pi, par in perms:
                    y = pi[x]
                    s = sign[x] * par
                    if y not in sign:
                        sign[y] = s
                        stack.append(y)
                    elif sign[y] != s:
                        bad = True
            done |= set(sign)
            self.zero_orbits += bad
            self.odd_images += sum(1 for v in sign.values() if v < 0)
            if not bad:
                mult = sum(sign.values())
                if mult:
                    result.append((j, mult))
        return result

    def run(self):
        """yields (weight, [(a, b, level), ...])"""
        yield from self._rec(list(range(len(self.info))), [], 1)

    def _rec(self, rem, ps, weight):
        self.nodes += 1
        if self.linked and self._unlinkable(rem, ps):
            return
        if not rem:
            yield weight, ps
            return
        i = rem[0]
        pos, cands = {}, []
        for k in range(1, len(rem)):
            j = rem[k]
            if self.allowed[i][j] is not None:
                pos[j] = k
                cands.append(j)
        if not cands:
            return
        if self.topological and len(cands) > 1:
            orbits = self._orbits(rem, ps, i, cands)
        else:
            orbits = [(j, 1) for j in cands]
        for j, mult in orbits:
            k = pos[j]
            sign = -1 if (k - 1) % 2 else 1
            yield from self._rec(
                rem[1:k] + rem[k + 1 :],
                ps + [(i, j, self.allowed[i][j])],
                weight * sign * mult,
            )


def wick(
    expr,
    term_filter=None,
    stats=None,
    normal_ordered=(),
    topological=True,
    linked=False,
    external=(),
):
    """Fully contracted Wick expansion of ``expr`` with deltas evaluated
    and equal terms merged (representatives keep their own index names).

    normal_ordered: tensor names (e.g. ("v",)) whose operator strings are
    normal ordered: operators whose indices sit in one such tensor are
    never contracted with each other.
    topological: one contraction per orbit of equivalent partners, with
    its multiplicity (see `_Search`).
    linked: drop unlinked terms during the recursion (only for a final
    expectation value whose unlinked terms are not wanted).
    external: groups of indices occurring once (the projection indices of
    a resolvent: holes and particles of each monomer) that the caller sums
    against a factor symmetric in each group up to the sign of the
    permutation, as Dagger(projector) * e. Terms related by permutations
    within the groups are then merged with that sign, and orbit pruning
    uses these permutations too. The result is correct only after that
    multiplication."""
    ext = {x: g for g, grp in enumerate(external) for x in grp}
    groups = [tuple(grp) for grp in external if len(grp) > 1]
    acc = {}
    order = []
    n_pair = 0
    for term in Add.make_args(expr.expand()):
        if term == S.Zero:
            continue
        coeff, tensors, ops, scalars = _split(term)
        scalar_key = tuple(sorted(str(s) for s in scalars))
        in_deltas = [f for f in tensors if isinstance(f, KroneckerDelta)]
        tensors = [f for f in tensors if not isinstance(f, KroneckerDelta)]
        count = Counter()
        for f in tensors + in_deltas + ops:
            for idx in f.atoms(Symbol):
                count[idx] += 1
        fixed = {i for i, c in count.items() if c == 1 and i not in ext}
        base_pairs = [(d.args[0], d.args[1], None) for d in in_deltas]
        if not ops:
            res = _resolve(base_pairs, count)
            reps = [] if res is _ZERO else [(res[0], res[1], 1)]
        else:
            info = []
            for op in ops:
                mono, cre = _OPS[type(op)]
                idx = op.args[0]
                info.append((mono, cre, _level(idx), _spin(idx)))
            idxs = [op.args[0] for op in ops]
            if len(set(idxs)) != len(idxs):
                raise NotImplementedError("an index in two operators")
            group = [None] * len(idxs)
            if normal_ordered:
                where = {}
                for f in tensors:
                    if isinstance(f, DVT) and str(f.symbol) in normal_ordered:
                        for idx in tuple(f.upper) + tuple(f.lower):
                            where.setdefault(idx, id(f))
                group = [where.get(x) for x in idxs]
            if sum(1 for c in info if c[1]) * 2 != len(info):
                continue
            search = _Search(
                tensors,
                in_deltas,
                info,
                idxs,
                group,
                fixed,
                topological,
                linked,
                ext,
            )
            reps = []
            for sign, ps in search.run():
                res = _resolve(
                    base_pairs + [(idxs[i], idxs[j], lev) for i, j, lev in ps],
                    count,
                )
                if res is not _ZERO:
                    reps.append((res[0], res[1], sign))
            if stats is not None:
                for k in ("nodes", "zero_orbits", "odd_images"):
                    stats[k] = stats.get(k, 0) + getattr(search, k)
        for rep, deltas, sign in reps:
            n_pair += 1
            g = _ClassGraph(rep, fixed, ext)
            for f in tensors:
                _add_graph_factor(g, f)
            for x, y in deltas:
                _add_graph_factor(g, KroneckerDelta(x, y))
            if groups and len(g.colours):
                key, lsign, ng, vgroups = _key_signed(g, scalar_key, groups)
            else:
                key, lsign, ng = _key(g, scalar_key), 1, None
            c = coeff * sign * lsign
            if key in acc:
                if acc[key] is not None:
                    acc[key][0] += c
                continue
            if ng is not None and _odd_automorphism(ng, vgroups):
                acc[key] = None
                continue
            sub = {
                k: (v.dummy() if isinstance(v, _Token) else v)
                for k, v in rep.items()
            }
            body = Mul(
                *[f.xreplace(sub) for f in tensors],
                *scalars,
                *[KroneckerDelta(x, y) for x, y in deltas],
            )
            if term_filter is not None and not term_filter(body):
                acc[key] = None
                continue
            acc[key] = [c, body, lsign]
            order.append(key)
    if stats is not None:
        stats["pairings"] = stats.get("pairings", 0) + n_pair
        stats["kept"] = stats.get("kept", 0) + sum(
            1 for k in order if acc[k] is not None and acc[k][0] != 0
        )
    return Add(
        *[
            acc[k][0] * acc[k][2] * acc[k][1]
            for k in order
            if acc[k] is not None and acc[k][0] != 0
        ]
    )
