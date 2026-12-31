from collections import Counter

from sympy.physics.secondquant import (
    AnnihilateFermion,
    CreateFermion,
    NO,
    contraction,
)

from sympy import (
    S,
    Expr,
    Add,
    Mul,
    KroneckerDelta,
    Dummy,
    sympify,
    latex,
)
from sympy import expand as sy_expand
from sympy.core.traversal import preorder_traversal

from sym2quantized_sapt.open_shell import (
    opposite_spins,
    shared_spin_tag,
)

from .operators import (
    AnnihilateFermion_A,
    AnnihilateFermion_B,
    CreateFermion_A,
    CreateFermion_B,
    DoubleFermiVaccum,
)
from .tensors import DoubleVacuumTensorSymbol


class NO_double_vac:
    """
    Normal ordering brackets for double Fermi vaccum.

    Assumes arg consits only is_molA, is_molB or commuting
    parts.
    """

    def __new__(cls, arg):
        arg = sympify(arg)
        arg = arg.expand()
        if isinstance(arg, Add):
            return Add(*[NO_double_vac(elem) for elem in arg.args])

        elif isinstance(arg, Mul):
            # separating coefficient from arg
            comuting_part, seq = arg.args_cnc()
            if comuting_part:
                coeff = Mul(*comuting_part)
                if not seq:
                    return coeff
            else:
                coeff = S.One

            # Some terms in the sequence may be already normaly ordered
            ordered = []
            part_A = []
            part_B = []
            for elem in seq:
                if isinstance(elem, NO):
                    ordered.append(elem)
                elif elem.is_molA:
                    part_A.append(elem)
                elif elem.is_molB:
                    part_B.append(elem)
                # elem neither is_molA, is_molB, NO nor commuting
                else:
                    print("Something went wrong:")
                    print(elem, "coresponds to neither molecule A nor B!")

            # apply normal ordering brackets to parts A and B separately
            return coeff * NO(Mul(*part_A)) * NO(Mul(*part_B)) * Mul(*ordered)

        # arg is neither Add nor Mul
        else:
            return arg


def contraction_double_vac(X, Y):
    """
    Calculates contraction for operators corresponding
    to either molecule A or molecule B.

    Indices tagged with opposite spins (``is_alpha`` / ``is_beta``)
    never contract; untagged indices contract with anything, as
    before.
    """

    if isinstance(X, DoubleFermiVaccum) and isinstance(Y, DoubleFermiVaccum):
        if opposite_spins(X.state, Y.state):
            return S.Zero

        if isinstance(X, AnnihilateFermion_A) and isinstance(
            Y, CreateFermion_A
        ):
            if Y.state.assumptions0.get("below_fermi"):
                return S.Zero
            if X.state.assumptions0.get("below_fermi"):
                return S.Zero
            if Y.state.assumptions0.get("above_fermi"):
                return KroneckerDelta(X.state, Y.state)
            if X.state.assumptions0.get("above_fermi"):
                return KroneckerDelta(X.state, Y.state)

            return KroneckerDelta(X.state, Y.state) * KroneckerDelta(
                Y.state,
                Dummy(
                    "a",
                    is_molA=True,
                    above_fermi=True,
                    **shared_spin_tag(X.state, Y.state),
                ),
            )

        if isinstance(X, CreateFermion_A) and isinstance(
            Y, AnnihilateFermion_A
        ):
            if Y.state.assumptions0.get("above_fermi"):
                return S.Zero
            if X.state.assumptions0.get("above_fermi"):
                return S.Zero
            if Y.state.assumptions0.get("below_fermi"):
                return KroneckerDelta(X.state, Y.state)
            if X.state.assumptions0.get("below_fermi"):
                return KroneckerDelta(X.state, Y.state)

            return KroneckerDelta(X.state, Y.state) * KroneckerDelta(
                Y.state,
                Dummy(
                    "i",
                    is_molA=True,
                    below_fermi=True,
                    **shared_spin_tag(X.state, Y.state),
                ),
            )

        if isinstance(X, AnnihilateFermion_B) and isinstance(
            Y, CreateFermion_B
        ):
            if Y.state.assumptions0.get("below_fermi"):
                return S.Zero
            if X.state.assumptions0.get("below_fermi"):
                return S.Zero
            if Y.state.assumptions0.get("above_fermi"):
                return KroneckerDelta(X.state, Y.state)
            if X.state.assumptions0.get("above_fermi"):
                return KroneckerDelta(X.state, Y.state)

            return KroneckerDelta(X.state, Y.state) * KroneckerDelta(
                Y.state,
                Dummy(
                    "b",
                    is_molB=True,
                    above_fermi=True,
                    **shared_spin_tag(X.state, Y.state),
                ),
            )

        if isinstance(X, CreateFermion_B) and isinstance(
            Y, AnnihilateFermion_B
        ):
            if Y.state.assumptions0.get("above_fermi"):
                return S.Zero
            if X.state.assumptions0.get("above_fermi"):
                return S.Zero
            if Y.state.assumptions0.get("below_fermi"):
                return KroneckerDelta(X.state, Y.state)
            if X.state.assumptions0.get("below_fermi"):
                return KroneckerDelta(X.state, Y.state)

            return KroneckerDelta(X.state, Y.state) * KroneckerDelta(
                Y.state,
                Dummy(
                    "j",
                    is_molB=True,
                    below_fermi=True,
                    **shared_spin_tag(X.state, Y.state),
                ),
            )

        else:
            return S.Zero

    else:
        return contraction(X, Y)


def _merge_delta_indices(expr, survivor, killed, indicies):
    """
    Replaces ``killed`` with ``survivor`` in ``expr``, keeping the spin tag.

    The survivor of a delta is chosen by fermi level information only.
    If ``killed`` carries a spin tag the survivor lacks, both are replaced
    with a copy of the survivor that carries it; otherwise the term would
    sum over both spins. Returns None when that copy is not allowed (the
    survivor is free and renaming it would change the result); the delta
    must then stay unevaluated.

    Helper function.
    """
    tag = shared_spin_tag(survivor, killed)
    survivor_tagged = survivor.assumptions0.get(
        "is_alpha"
    ) or survivor.assumptions0.get("is_beta")

    if not tag or survivor_tagged:
        return expr.subs(killed, survivor)

    if not (isinstance(survivor, Dummy) and indicies[survivor]):
        return None

    tagged = Dummy(survivor.name, **{**survivor.assumptions0, **tag})

    return expr.subs({killed: tagged, survivor: tagged})


def evaluate_deltas_double_vac(expr):
    """
    Function evaluating KroneckerDelta symbols in the expression assuming
    Einstein summation (the sum is over repeated index).

    Substiution are evaluated for double Fermi vaccum case. Therefore indicies
    in KronecerDelta should have an assumptions:
    - is_molA=True if this index applies only to part A of the complex,
    - is_molB=True if this index applies only to part B of the complex.

    A delta between indices tagged with opposite spins (``is_alpha`` /
    ``is_beta``) is zero, as is a cross-monomer one.
    """

    if isinstance(expr, Add):
        return Add(*[evaluate_deltas_double_vac(arg) for arg in expr.args])

    elif isinstance(expr, Mul):
        deltas = []
        indicies = {}
        for elem in expr.args:
            for s in elem.free_symbols:
                if s in indicies:
                    indicies[s] += 1
                else:
                    indicies[s] = 0
            if isinstance(elem, KroneckerDelta):
                deltas.append(elem)

        for d in deltas:
            # Indicies tagged with opposite spins. Delta is zero.
            if opposite_spins(d.killable_index, d.preferred_index):
                return S.Zero

            # Now we have to check if killable and preferred apply
            # to the same part of the complex.
            killable_molA = d.killable_index.assumptions0.get("is_molA")
            killable_molB = d.killable_index.assumptions0.get("is_molB")
            preferred_molA = d.preferred_index.assumptions0.get("is_molA")
            preferred_molB = d.preferred_index.assumptions0.get("is_molB")

            if (killable_molA and preferred_molA) or (
                killable_molB and preferred_molB
            ):
                if d.killable_index.is_Symbol and indicies[d.killable_index]:
                    # Method killabel_index returns index containing less information
                    # regarding fermi level. If both contain the same amount of information
                    # alphabetical order is used to determine wich is preferred.
                    merged = _merge_delta_indices(
                        expr, d.preferred_index, d.killable_index, indicies
                    )
                    if merged is None:
                        continue
                    expr = merged
                    if len(deltas) > 1:
                        return evaluate_deltas_double_vac(expr)

                elif (
                    d.preferred_index.is_Symbol
                    and indicies[d.preferred_index]
                    and d.indices_contain_equal_information
                ):
                    # Here we have situation where the preferred_index appers somewhere
                    # else in the expression. We can change
                    merged = _merge_delta_indices(
                        expr, d.killable_index, d.preferred_index, indicies
                    )
                    if merged is None:
                        continue
                    expr = merged
                    if len(deltas) > 1:
                        return evaluate_deltas_double_vac(expr)

                else:
                    pass
            # Indicies correspond to diffrent parts of the complex! Delta is zero.
            else:
                return S.Zero

        return expr
    # Not Mul nor Add.
    else:
        return expr


def _get_contractions_double_vac(string, keep_only_fully_contracted=False):
    """
    Finds all posible contractions for given
    touple of fermionic operators. Returns Add object.

    Helper function.
    """

    if keep_only_fully_contracted:
        result = []
    else:
        result = [NO_double_vac(Mul(*string))]

    for i in range(len(string) - 1):
        for j in range(i + 1, len(string)):
            c = contraction_double_vac(string[i], string[j])

            if c:
                signchange = (j - i + 1) % 2
                if signchange:
                    coeff = S.NegativeOne * c
                else:
                    coeff = c

                # Operators posible for next level recursion
                string_next_level = string[i + 1 : j] + string[j + 1 :]

                if string_next_level:
                    result.append(
                        coeff
                        * NO_double_vac(
                            Mul(*string[:i])
                            * _get_contractions_double_vac(
                                string_next_level,
                                keep_only_fully_contracted=keep_only_fully_contracted,
                            )
                        )
                    )

                else:
                    result.append(coeff * NO_double_vac(Mul(*string[:i])))

        if keep_only_fully_contracted:
            break

    return Add(*result)


def _wicks_graph(
    expr,
    keep_only_fully_contracted,
    substitute_dummies,
    normal_ordered,
    linked,
):
    if not keep_only_fully_contracted:
        raise NotImplementedError(
            "engine='graph' gives fully contracted terms only: pass "
            "keep_only_fully_contracted=True"
        )
    from .graph_wick import wick

    ans = wick(expr, normal_ordered=normal_ordered, linked=linked)
    if substitute_dummies:
        from .graph_canonicalizer import canonicalize

        ans = canonicalize(ans)
    return ans


def wicks_double_vac(
    expr,
    expand=True,
    keep_only_fully_contracted=False,
    substitute_dummies=True,
    simplify_kronecker_deltas=True,
    engine="sympy",
    normal_ordered=(),
    linked=False,
):
    """
    Returns Wicks Theorem expansion of a given expresion.

    engine="graph" uses ``graph_wick.wick`` (plain-data recursion with
    nauty pruning and merging, needs pynauty): fully contracted terms
    only, deltas always evaluated, and with ``substitute_dummies`` the
    terms are merged and renamed by ``graph_canonicalizer.canonicalize``
    instead of ``substitute_dummies_double_vac``. Options of that engine
    only: ``normal_ordered`` (tensor names, e.g. ("v",), whose operator
    strings are normal ordered: operators of one such tensor are never
    contracted with each other) and ``linked`` (drop unlinked terms during
    the recursion; graph vertices joined through shared indices,
    denominators excluded). NO(...) factors are refused there: write the
    string bare and name the tensor in ``normal_ordered``.
    """

    if engine == "graph":
        return _wicks_graph(
            expr,
            keep_only_fully_contracted,
            substitute_dummies,
            normal_ordered,
            linked,
        )
    if engine != "sympy":
        raise ValueError(f"unknown engine {engine!r}")
    if normal_ordered or linked:
        raise ValueError(
            "normal_ordered and linked are options of engine='graph'"
        )

    expr = sy_expand(expr)

    if isinstance(expr, Add):
        ans = Add(
            *[
                wicks_double_vac(
                    arg,
                    expand=expand,
                    keep_only_fully_contracted=keep_only_fully_contracted,
                    substitute_dummies=False,
                    simplify_kronecker_deltas=simplify_kronecker_deltas,
                )
                for arg in expr.args
            ]
        )
        if substitute_dummies:
            ans = substitute_dummies_double_vac(ans)
        return ans

    elif isinstance(expr, Mul):
        # Commuting and not-commuting parts
        com_part = []
        NO_part = []
        string = []
        for elem in expr.args:
            if elem.is_commutative:
                com_part.append(elem)
            elif isinstance(elem, NO):
                NO_part.append(elem)
            else:
                string.append(elem)

        string = tuple(string)
        n = len(string)

        if n == 0:
            ans = expr

        elif n == 1:
            if keep_only_fully_contracted:
                return S.Zero
            else:
                ans = expr

        else:
            # Finding all contractions
            ans = _get_contractions_double_vac(
                string,
                keep_only_fully_contracted=keep_only_fully_contracted,
            )
            ans = Mul(*com_part, *NO_part) * ans

        if expand:
            ans = ans.expand()
        if simplify_kronecker_deltas:
            ans = evaluate_deltas_double_vac(ans)
        if substitute_dummies:
            ans = substitute_dummies_double_vac(ans)

        return ans

    else:
        return expr


def get_fully_contracted(expr):
    """
    Leaves only fully contracted terms in a normal ordered expression.
    """

    expr = sy_expand(expr)

    if isinstance(expr, Add):
        return Add(*[get_fully_contracted(term) for term in expr.args])

    elif isinstance(expr, Mul):
        is_contr = True
        for term in expr.args:
            if (
                isinstance(term, NO)
                or isinstance(term, AnnihilateFermion)
                or isinstance(term, CreateFermion)
            ):
                is_contr = False
                break

        if is_contr:
            return expr
        else:
            return S.Zero

    else:
        return expr


def _get_ordered_dummies_double_vac(term: Expr):
    """
    Returns ordered list of dummy indices from term.

    Is nesessary for consistent substitution of dummies betwent terms,
    which allows for substitiution of equivalent terms.
    """

    factors = Mul.make_args(term)

    def _get_idx_type(idx):
        if isinstance(idx, Dummy):
            assum = idx.assumptions0

            if assum.get("is_molA"):
                if assum.get("above_fermi"):
                    return "a"

                elif assum.get("below_fermi"):
                    return "i"

                else:
                    return "p"

            if assum.get("is_molB"):
                if assum.get("above_fermi"):
                    return "b"

                elif assum.get("below_fermi"):
                    return "j"

                else:
                    return "q"

        else:
            return latex(idx)

    def _get_tensors_with_dummy(dummy):
        representations = []
        tensors_pos = []
        dummy_pos = []

        for f in factors:
            if dummy in f.atoms(Dummy):
                if isinstance(f, DoubleVacuumTensorSymbol):
                    upper = f.upper
                    lower = f.lower

                    rep = f"{f.symbol}({list(map(_get_idx_type, upper))},{list(map(_get_idx_type, lower))})"
                    representations.append(rep)

                    f_pos = factors.index(f)
                    tensors_pos.append(f_pos)

                    pos = ""
                    if dummy in upper:
                        pos += f"u{upper.index(dummy)}"
                    if dummy in lower:
                        pos += f"l{lower.index(dummy)}"
                    dummy_pos.append(pos)

                elif isinstance(f, AnnihilateFermion_A):
                    rep = f"a({_get_idx_type(dummy)})"
                    representations.append(rep)

                    pos = "l0"
                    dummy_pos.append(pos)

                elif isinstance(f, AnnihilateFermion_B):
                    rep = f"b({_get_idx_type(dummy)})"
                    representations.append(rep)

                    pos = "l0"
                    dummy_pos.append(pos)

                elif isinstance(f, CreateFermion_A):
                    rep = f"ad({_get_idx_type(dummy)})"
                    representations.append(rep)

                    pos = "u0"
                    dummy_pos.append(pos)

                elif isinstance(f, CreateFermion_B):
                    rep = f"bd({_get_idx_type(dummy)})"
                    representations.append(rep)

                    pos = "u0"
                    dummy_pos.append(pos)

                elif isinstance(f, NO):
                    for farg in f.args:
                        if isinstance(farg, Mul):
                            for fmularg in farg.args:
                                if isinstance(fmularg, AnnihilateFermion_A):
                                    rep = f"a({_get_idx_type(dummy)})"
                                    representations.append(rep)

                                    pos = "l0"
                                    dummy_pos.append(pos)

                                elif isinstance(fmularg, AnnihilateFermion_B):
                                    rep = f"b({_get_idx_type(dummy)})"
                                    representations.append(rep)

                                    pos = "l0"
                                    dummy_pos.append(pos)

                                elif isinstance(fmularg, CreateFermion_A):
                                    rep = f"ad({_get_idx_type(dummy)})"
                                    representations.append(rep)

                                    pos = "u0"
                                    dummy_pos.append(pos)

                                elif isinstance(fmularg, CreateFermion_B):
                                    rep = f"bd({_get_idx_type(dummy)})"
                                    representations.append(rep)

                                    pos = "u0"
                                    dummy_pos.append(pos)

                                else:
                                    raise TypeError(
                                        f"Unexpected object of type {type(fmularg)} inside NO(Mul)!"
                                    )

                        else:
                            raise TypeError(
                                f"Unexpected object of type {type(farg)} inside NO! Expected Mul."
                            )

        return tuple(representations), tuple(tensors_pos), tuple(dummy_pos)

    def _get_key(dummy):
        idx_type = _get_idx_type(dummy)
        tensors_rep, tensors_pos, dummy_pos = _get_tensors_with_dummy(dummy)

        return (idx_type, *tensors_rep, *tensors_pos, *dummy_pos)

    # NOTE: we do it similarly as in Basic.atoms()
    # but we keep the order of preorder_traversal()
    # this order should influence the substitution order
    nodes = preorder_traversal(term)
    dummies = dict.fromkeys(node for node in nodes if isinstance(node, Dummy))
    dummies = list(dummies)
    ordered = sorted(dummies, key=_get_key)

    # CHECK: all dummies must have a unique non-random key
    # dummy_key_dict = {d: _get_key(d) for d in dummies}
    # if len(dummies) != len(set(dummy_key_dict.values())):
    #     print("\n======DEBUG======")
    #     print(term)
    #     print(dummies)
    #     for dummy in dummy_key_dict:
    #         print(f"{dummy}: {dummy_key_dict[dummy]}")
    #     print("====END_DEBUG====\n")

    return ordered


#: naming keys of `substitute_dummies_double_vac`, in the order its
#: renaming pools are named
_INDEX_KINDS = (
    "above_molA",
    "below_molA",
    "general_molA",
    "above_molB",
    "below_molB",
    "general_molB",
)


def _index_kind(assumptions):
    """
    The naming key ("above_molA", ..., "general_molB") of an index with
    these assumptions, or None when it carries no monomer assumption and
    is not renamed.

    Helper function.
    """
    if assumptions.get("is_molA"):
        monomer = "molA"
    elif assumptions.get("is_molB"):
        monomer = "molB"
    else:
        return None

    if assumptions.get("above_fermi"):
        return f"above_{monomer}"
    if assumptions.get("below_fermi"):
        return f"below_{monomer}"
    return f"general_{monomer}"


def _spin_rank(assumptions):
    """
    Untagged, alpha, beta: the order in which the renaming pools of one
    kind are named.

    Helper function.
    """
    if assumptions.get("is_alpha"):
        return 1
    if assumptions.get("is_beta"):
        return 2
    return 0


def _index_class(index):
    """
    Everything an index is renamed by: two indices may only be renamed
    onto each other when all their assumptions agree (same monomer, Fermi
    level and spin), i.e. when they run over the same orbitals.

    Helper function.
    """
    return tuple(sorted(index.assumptions0.items()))


def substitute_dummies_double_vac(expr, pretty_indices=None):
    """
    Substiutute Dummy indicies systematicaly across the expresion
    making it posible to idenify terms that only differ due to index names.

    Always creates new Dummy indicies with the following manner:
    a, a_1, a_2, ... - particle indicies of molecule A,
    b, b_1, b_2, ... - particle indicies of molecule B,
    i, i_1, i_2, ... - hole indicies of molecule A,
    j, j_1, j_2, ... - hole indicies of molecule B,
    p, p_1, p_2, ... - general idnicies of molecule A,
    q, q_1, q_2, ... - general idnicies of molecule B.

    Spin-tagged indices (``is_alpha`` / ``is_beta``) are renamed within
    their spin only: an alpha index never becomes a beta one. The spins of
    one kind share the name counter, untagged first, then alpha, then
    beta (alpha holes i, i_1, beta holes i_2, i_3), so that no two indices
    share a name: `code_generator.generate_einsum` identifies indices by
    name. A beta index is printed with a bar (\\bar{i}_2) in LaTeX only;
    see `open_shell.index_latex`.

    NOTE: pretty_indices is NOT compatible with code generation!
    `code_generator.generate_einsum` renames the canonical names to the
    psi4numpy convention itself (a -> r, b -> s, i -> a, j -> b), so an
    expression renamed here is renamed a second time. Custom names get
    mangled ("alpha" -> "rlphr"), and names taken from the psi4numpy
    alphabet collapse onto each other: renaming with
    {"above_molA": "r", "below_molA": "a"} makes both of those indices
    come out as "r", and the generated einsum silently contracts the
    wrong indices instead of raising. Use pretty_indices for latex()
    output only, and hand code generation the default names.

    For custom indices names provide 'pretty_indices' dict:
    pretty_indices = {
        "above_molA": "custom_index_name",
        "above_molB": "custom_index_name",
        "below_molA": "custom_index_name",
        "below_molB": "custom_index_name",
        "general_molA": "custom_index_name",
        "general_molB": "custom_index_name",
    }
    """

    # default names
    names = {
        "above_molA": "a",
        "above_molB": "b",
        "below_molA": "i",
        "below_molB": "j",
        "general_molA": "p",
        "general_molB": "q",
    }

    # if pretty_indices update names
    if pretty_indices is not None:
        names.update(pretty_indices)

    expr = expr.expand()
    terms = Add.make_args(expr)

    # One pool of new indices per index class, as large as the most
    # indices of that class in a single term.
    pool_sizes = {}
    for term in terms:
        in_term = Counter(
            _index_class(d)
            for d in term.atoms(Dummy)
            if _index_kind(d.assumptions0)
        )
        for index_class, count in in_term.items():
            pool_sizes[index_class] = max(
                pool_sizes.get(index_class, 0), count
            )

    def _naming_order(index_class):
        assumptions = dict(index_class)
        kind = _index_kind(assumptions)
        return (_INDEX_KINDS.index(kind), _spin_rank(assumptions), index_class)

    # The classes of one kind share its name counter, so an alpha and a
    # beta index are never given the same name.
    pools = {}
    counters = dict.fromkeys(_INDEX_KINDS, 0)
    for index_class in sorted(pool_sizes, key=_naming_order):
        assumptions = dict(index_class)
        kind = _index_kind(assumptions)

        pool = []
        for _ in range(pool_sizes[index_class]):
            if counters[kind] == 0:
                name = names[kind]
            else:
                name = names[kind] + f"_{counters[kind]}"
            pool.append(Dummy(name, **assumptions))
            counters[kind] += 1

        pools[index_class] = pool

    new_terms = []
    for term in terms:
        ordered = _get_ordered_dummies_double_vac(term)
        available = {
            index_class: iter(pool) for index_class, pool in pools.items()
        }

        subsdict = {}
        for d in ordered:
            if _index_kind(d.assumptions0):
                subsdict[d] = next(available[_index_class(d)])

        subslist = []
        final_subs = []
        for k, v in subsdict.items():
            if k == v:
                continue
            if v in subsdict:
                # We check if the sequence of substitutions end quickly.  In
                # that case, we can avoid temporary symbols if we ensure the
                # correct substitution order.
                if subsdict[v] in subsdict:
                    # (x, y) -> (y, x),  we need a temporary variable
                    x = Dummy("x")
                    subslist.append((k, x))
                    final_subs.append((x, v))
                else:
                    # (x, y) -> (y, a),  x->y must be done last
                    # but before temporary variables are resolved
                    final_subs.insert(0, (k, v))
            else:
                subslist.append((k, v))
        subslist.extend(final_subs)
        new_terms.append(term.subs(subslist))

    return Add(*new_terms)


def commutator(A, B):
    """
    Commutator of two operators A and B.
    """

    comm = A * B - B * A
    comm = sy_expand(comm)

    return comm


def anticommutator(A, B):
    """
    Commutator of two operators A and B.
    """

    comm = A * B + B * A
    comm = sy_expand(comm)

    return comm
