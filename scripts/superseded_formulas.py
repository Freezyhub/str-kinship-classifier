"""The Colab's per-locus indices, exactly as cell 23 of the notebook wrote them.

This is superseded arithmetic. It is kept here, outside the kinship package
and never imported by the app, for one purpose: measuring what the
corrections to kinship/paternity.py actually changed. Deleting it would make
that measurement unreproducible, and quoting a figure nobody can reproduce is
worse than quoting none.

Two expressions below are wrong, and both are marked:

  * parent_child, PQ vs PQ - exactly 1/2 too large
  * half_sib, P vs P       - the reciprocal of the right answer

See kinship.paternity.FORMULA_NOTES, and scripts/measure_correction.py for
what they cost.
"""


def shared(g1, g2):
    return set(g1) & set(g2)


def homo(g):
    return g[0] == g[1]


def parent_child(locus, g1, g2, f):
    if g1 is None or g2 is None:
        return None
    sh = shared(g1, g2)
    if not sh:
        return 0.0
    h1, h2 = homo(g1), homo(g2)
    s1, s2 = set(g1), set(g2)
    if h1 and h2:
        if g1[0] != g2[0]:
            return 0.0
        p = f.get(locus, g1[0])
        return None if not p else 1.0 / p
    if not h1 and not h2:
        if s1 == s2:
            a, b = sorted(s1)
            p, q = f.get(locus, a), f.get(locus, b)
            if not p or not q:
                return None
            return (p + q + 2 * p * q) / (4 * p * q)   # wrong: +1/2
        if len(sh) == 1:
            p = f.get(locus, next(iter(sh)))
            return None if not p else 1.0 / (4.0 * p)
        return 0.0
    if h1 ^ h2 and len(sh) == 1:
        p = f.get(locus, next(iter(sh)))
        return None if not p else 1.0 / (2.0 * p)
    return 0.0


def full_sib(locus, g1, g2, f):
    if g1 is None or g2 is None:
        return None
    sh = shared(g1, g2)
    if not sh:
        return 0.25
    h1, h2 = homo(g1), homo(g2)
    s1, s2 = set(g1), set(g2)
    if h1 and h2 and g1[0] == g2[0]:
        p = f.get(locus, g1[0])
        return None if not p else (1 + p) ** 2 / ((2 * p) ** 2)
    if h1 ^ h2 and len(sh) == 1:
        p = f.get(locus, next(iter(sh)))
        return None if not p else (1 + p) / (4 * p)
    if not h1 and not h2:
        if s1 == s2:
            a, b = sorted(s1)
            p, q = f.get(locus, a), f.get(locus, b)
            if not p or not q:
                return None
            return (1 + p + q + 2 * p * q) / (8 * p * q)
        if len(sh) == 1:
            p = f.get(locus, next(iter(sh)))
            return None if not p else (1 + 2 * p) / (8 * p)
        return 0.25
    return 0.25


def half_sib(locus, g1, g2, f):
    """The piecewise branch, including the reciprocal at P-P."""
    if g1 is None or g2 is None:
        return None
    sh = shared(g1, g2)
    if not sh:
        return 0.5
    h1, h2 = homo(g1), homo(g2)
    s1, s2 = set(g1), set(g2)
    if h1 and h2 and g1[0] == g2[0]:
        p = f.get(locus, g1[0])
        return None if not p else 2 * p / (1 + p)   # wrong: the reciprocal
    if h1 ^ h2 and len(sh) == 1:
        p = f.get(locus, next(iter(sh)))
        return None if not p else (1 + 2 * p) / (4 * p)
    if not h1 and not h2:
        if s1 == s2:
            a, b = sorted(s1)
            p, q = f.get(locus, a), f.get(locus, b)
            if not p or not q:
                return None
            return (p + q + 4 * p * q) / (8 * p * q)
        if len(sh) == 1:
            p = f.get(locus, next(iter(sh)))
            return None if not p else (1 + 4 * p) / (8 * p)
        return 0.5
    return 0.5


def avuncular(locus, g1, g2, f):
    pc = parent_child(locus, g1, g2, f)
    return None if pc is None else (pc + 1.0) / 2.0


FUNCTIONS = {"parent_child": parent_child, "full_sibs": full_sib,
             "half_sibs": half_sib, "avuncular": avuncular}
