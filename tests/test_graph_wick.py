"""engine="graph": the graph canonicaliser and the Wick engine with nauty
pruning, checked against the SymPy route term by term (graph fingerprint
and coefficient, after merging both results with the canonicaliser)."""
import itertools

import pytest
from sympy import Add, Dummy, Rational, S, Symbol, symbols
from sympy.physics.secondquant import Dagger

pytest.importorskip("pynauty")

from sym2quantized_sapt.diagrams import get_only_linked  # noqa: E402
from sym2quantized_sapt.double_fermi_vac import (  # noqa: E402
    wicks_double_vac,
)
from sym2quantized_sapt.graph_canonicalizer import (  # noqa: E402
    canonicalize,
    term_key,
)
from sym2quantized_sapt.graph_wick import wick  # noqa: E402
from sym2quantized_sapt.operators import A, Ad, B, Bd  # noqa: E402
from sym2quantized_sapt.sapt_utils import (  # noqa: E402
    get_P2_operator,
    get_P4_operator,
    get_R_nm,
    get_V_operator,
)
from sym2quantized_sapt.tensors import (  # noqa: E402
    DoubleVacuumTensorSymbol as DVT,
)

PAIR = [((0, 1), (0, 1)), ((1, 0), (1, 0))]
PERMS2 = tuple(itertools.product([(0, 1), (1, 0)], repeat=2))


def _idx(names, mono="A", **kw):
    tag = {"A": {"is_molA": True}, "B": {"is_molB": True}}[mono]
    return symbols(names, cls=Dummy, **tag, **kw)


def W(mono="A"):
    """1/2 v^{pp'}_{qq'} c+_q c+_q' c_p' c_p, bare string"""
    c, cd = (A, Ad) if mono == "A" else (B, Bd)
    p, p2, q, q2 = _idx("p p2 q q2", mono)
    return (
        Rational(1, 2)
        * DVT("v", (p, p2), (q, q2), PAIR)
        * cd(q)
        * cd(q2)
        * c(p2)
        * c(p)
    )


def T2(mono="A"):
    """1/2 t^{ii'}_{aa'} c+_a c+_a' c_i' c_i"""
    c, cd = (A, Ad) if mono == "A" else (B, Bd)
    i, i2 = _idx("i i2", mono, below_fermi=True)
    a, a2 = _idx("a a2", mono, above_fermi=True)
    return (
        Rational(1, 2)
        * DVT("t", (i, i2), (a, a2), PAIR)
        * cd(a)
        * cd(a2)
        * c(i2)
        * c(i)
    )


def nterms(e):
    return 0 if e == 0 else len(Add.make_args(e))


def fingerprints(e):
    d = {}
    for t in Add.make_args(e):
        if t != S.Zero:
            k, _, c, _ = term_key(t)
            d[k] = d.get(k, 0) + float(c)
    return {k: v for k, v in d.items() if abs(v) > 1e-14}


def same(e1, e2):
    f1, f2 = fingerprints(canonicalize(e1)), fingerprints(canonicalize(e2))
    assert f1.keys() == f2.keys()
    for k in f1:
        assert abs(f1[k] - f2[k]) < 1e-12


def sympy_wick(expr):
    return wicks_double_vac(
        expr, keep_only_fully_contracted=True, substitute_dummies=False
    )


def self_contracted(term):
    return any(
        isinstance(f, DVT)
        and str(f.symbol) == "v"
        and set(f.upper) & set(f.lower)
        for f in term.args
    )


# ------------------------------------------------------------ canonicaliser


def test_relabelled_copies_merge():
    def term():
        i = _idx("i", below_fermi=True)
        a = _idx("a", above_fermi=True)
        j = _idx("j", "B", below_fermi=True)
        b = _idx("b", "B", above_fermi=True)
        return DVT("v", (a, b), (i, j)) * DVT("t", (i, j), (a, b))

    out = canonicalize(term() + term() + 3 * term())
    assert nterms(out) == 1 and out.as_coeff_Mul()[0] == 5


def test_column_and_row_symmetries_differ():
    # w(a1 a2, i1 i2) against w(a1 a2, i2 i1): equal when the partner
    # permutes its rows independently (denominator e), not when it only
    # swaps whole columns (amplitude t)
    perms = list(itertools.permutations(range(2)))
    rows = tuple(itertools.product(perms, perms))
    for sym, flag, n in ((rows, False, 1), (PAIR, True, 2)):
        i1, i2, k1, k2 = _idx("i1 i2 k1 k2", below_fermi=True)
        a1, a2, c1, c2 = _idx("a1 a2 c1 c2", above_fermi=True)
        e = DVT("e", (i1, i2), (a1, a2), sym, is_graph_vertex=flag) * DVT(
            "w", (a1, a2), (i1, i2)
        ) + DVT("e", (k1, k2), (c1, c2), sym, is_graph_vertex=flag) * DVT(
            "w", (c1, c2), (k2, k1)
        )
        assert nterms(canonicalize(e)) == n


def test_free_indices_and_spins_are_kept_apart():
    I = Symbol("I", is_molA=True, below_fermi=True)
    Af = Symbol("A", is_molA=True, above_fermi=True)
    i1, i2 = _idx("i1 i2", below_fermi=True)
    e = DVT("f", (Af,), (i1,)) * DVT("g", (i1,), (I,)) + DVT(
        "f", (I,), (i2,)
    ) * DVT("g", (i2,), (Af,))
    assert nterms(canonicalize(e)) == 2
    i = _idx("i", below_fermi=True, is_alpha=True)
    a = _idx("a", above_fermi=True, is_alpha=True)
    k = _idx("k", below_fermi=True, is_beta=True)
    c = _idx("c", above_fermi=True, is_beta=True)
    out = canonicalize(
        DVT("f", (a,), (i,)) * DVT("g", (i,), (a,))
        + DVT("f", (c,), (k,)) * DVT("g", (k,), (c,))
    )
    assert sorted(d.name for d in out.atoms(Dummy)) == [
        "a",
        "a_1",
        "i",
        "i_1",
    ]


# ------------------------------------------------------- against SymPy route


def test_exchange_operator():
    i = _idx("i", below_fermi=True)
    a = _idx("a", above_fermi=True)
    expr = (
        get_V_operator()
        * get_P2_operator()
        * DVT("t_B", (i,), (a,))
        * Ad(a)
        * A(i)
    )
    same(wick(expr), sympy_wick(expr))


def test_general_general_contractions():
    expr = get_V_operator() * get_V_operator()
    same(wick(expr), sympy_wick(expr))


def test_free_indices_in_a_projection():
    I = Symbol("I", is_molA=True, below_fermi=True)
    Af = Symbol("A", is_molA=True, above_fermi=True)
    expr = Ad(I) * A(Af) * W() * T2()
    same(wick(expr), sympy_wick(expr))
    assert {I, Af} <= canonicalize(wick(expr)).free_symbols


def test_wicks_double_vac_engine_option():
    expr = (Dagger(T2()) * W() * T2()).expand()
    ref = wicks_double_vac(expr, keep_only_fully_contracted=True)
    out = wicks_double_vac(
        expr, keep_only_fully_contracted=True, engine="graph"
    )
    same(out, ref)
    with pytest.raises(NotImplementedError):
        wicks_double_vac(expr, engine="graph")
    with pytest.raises(ValueError):
        wicks_double_vac(expr, linked=True)


SPIN = {"a": {"is_alpha": True}, "b": {"is_beta": True}}


def W_tagged():
    terms = []
    for s1, s2 in itertools.product("ab", repeat=2):
        p, q = _idx("p q", **SPIN[s1])
        p2, q2 = _idx("p2 q2", **SPIN[s2])
        terms.append(
            Rational(1, 2)
            * DVT("v", (p, p2), (q, q2))
            * Ad(q)
            * Ad(q2)
            * A(p2)
            * A(p)
        )
    return Add(*terms)


def test_spin_tagged_ump2_through_the_resolvent():
    # untagged projection indices meet tagged ones: inside the resolvent
    # deltas stay unevaluated, the outer step resolves them
    ref = wicks_double_vac(
        W_tagged() * get_R_nm(2, 0, W_tagged()),
        keep_only_fully_contracted=True,
    )
    out = wicks_double_vac(
        W_tagged() * get_R_nm(2, 0, W_tagged(), engine="graph"),
        keep_only_fully_contracted=True,
        engine="graph",
    )
    same(out, ref)
    assert out != 0


def _mp3(engine):
    x1 = get_R_nm(2, 0, W(), engine=engine)
    x2 = get_R_nm(2, 0, W() * x1, engine=engine)
    return wicks_double_vac(
        W() * x2, keep_only_fully_contracted=True, engine=engine
    )


def test_mp3_chain():
    # projector symmetry inside the resolvents, orbit pruning everywhere
    ref, out = _mp3("sympy"), _mp3("graph")
    same(out, ref)
    assert nterms(out) > 0


def test_normal_ordered_option_drops_self_contractions():
    x1 = get_R_nm(2, 0, W(), engine="graph", normal_ordered=("v",))
    out = wicks_double_vac(
        W() * x1,
        keep_only_fully_contracted=True,
        engine="graph",
        normal_ordered=("v",),
    )
    ref = wicks_double_vac(
        W() * get_R_nm(2, 0, W()), keep_only_fully_contracted=True
    )
    ref = Add(*[t for t in Add.make_args(ref) if not self_contracted(t)])
    same(out, ref)


def test_two_monomer_resolvent():
    # R_(2,1): projector groups of A and B
    def X():
        return (get_V_operator() * T2("A")).expand()

    ref = wicks_double_vac(
        (Dagger(X()) * get_R_nm(2, 1, X())).expand(),
        keep_only_fully_contracted=True,
    )
    out = wicks_double_vac(
        (Dagger(X()) * get_R_nm(2, 1, X(), engine="graph")).expand(),
        keep_only_fully_contracted=True,
        engine="graph",
    )
    same(out, ref)
    assert out != 0


# ------------------------------------------------------------------ pruning


def test_odd_automorphism_cancels():
    # k <-> l is a symmetry of g and swaps the annihilators A(l) A(k): the
    # contractions of Ad(i) with A(k) and with A(l) cancel
    i, j, k, l = _idx("i j k l", below_fermi=True)
    a, b, c, d = _idx("a b c d", above_fermi=True)
    expr = (
        DVT("e", (i, j), (a, b), PERMS2)
        * DVT("g", (k, l), (c, d), PERMS2)
        * Ad(i)
        * Ad(j)
        * A(b)
        * A(a)
        * Ad(c)
        * Ad(d)
        * A(l)
        * A(k)
    )
    st = {}
    assert wick(expr, stats=st) == 0
    assert wick(expr, topological=False) == 0
    assert canonicalize(sympy_wick(expr)) == 0
    assert st["zero_orbits"] + st["odd_images"] > 0


def test_orbit_multiplicity():
    expr = (Dagger(T2()) * W() * T2()).expand()
    st0, st1 = {}, {}
    same(wick(expr, stats=st1), wick(expr, topological=False, stats=st0))
    assert st1["nodes"] < st0["nodes"]
    assert st1["pairings"] < st0["pairings"]


def _connected(term):
    verts = [
        set(f.upper) | set(f.lower)
        for f in term.args
        if isinstance(f, DVT) and f.is_graph_vertex
    ]
    seen, stack = {0}, [0]
    while stack:
        m = stack.pop()
        for n, v in enumerate(verts):
            if n not in seen and verts[m] & v:
                seen.add(n)
                stack.append(n)
    return len(seen) == len(verts)


def test_linked_pruning():
    # W T2 W T2 has only unlinked terms; T2+ W T2 W has both kinds
    expr = W() * T2() * W() * T2()
    assert nterms(canonicalize(wick(expr, normal_ordered=("v",)))) > 0
    assert wick(expr, normal_ordered=("v",), linked=True) == 0
    expr = (Dagger(T2()) * W() * T2() * W()).expand()
    full = canonicalize(wick(expr, normal_ordered=("v",)))
    linked = wick(expr, normal_ordered=("v",), linked=True)
    kept = Add(*[t for t in Add.make_args(full) if _connected(t)])
    same(linked, kept)
    assert 0 < nterms(kept) < nterms(full)


def sigma():
    """t^{ij}_{ab} a+_a a_i b+_b b_j"""
    i = _idx("i", below_fermi=True)
    a = _idx("a", above_fermi=True)
    j = _idx("j", "B", below_fermi=True)
    b = _idx("b", "B", above_fermi=True)
    return DVT("t", (i, j), (a, b)) * Ad(a) * A(i) * Bd(b) * B(j)


def test_linked_drops_index_free_vertex():
    # <V P4 sigma>: V_0 has no indices, so V_0 <P4 sigma> is unlinked
    expr = get_V_operator() * get_P4_operator() * sigma()
    full = canonicalize(wick(expr))
    linked = wick(expr, linked=True)
    same(linked, get_only_linked(full))
    assert not any("V_0" in str(t) for t in Add.make_args(linked))
    assert nterms(canonicalize(linked)) == 79
