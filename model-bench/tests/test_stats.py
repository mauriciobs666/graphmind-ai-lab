"""§5 test 6 — `stats`. Every number here comes from `docs/plans/small-model-benchmarking-ml.md`.

Not one figure in this file is a literal invented by the implementation or restated from the plan:
the note is the single source of truth for every formula, constant, threshold and tolerance
(plan §3.9, §7). Section citations are given per test so a reader can check the source.

The centre of gravity is `-ml` §3.4's six binding rules, which exist so that "the anti-conservative
version does not typecheck, and the honest one is the only one that runs".
"""

from __future__ import annotations

import dataclasses
import inspect
import math
import re
from fractions import Fraction

import pytest

import modelbench.stats as stats_module
from modelbench.stats import (
    _Z_95,
    ALPHA_FAMILY,
    LEVEL_CI95_HI,
    LEVEL_CI95_LO,
    LEVEL_P50,
    LEVEL_P95,
    SUPPORT_DIFF_PROPORTIONS,
    BootstrapResult,
    ContinuousVerdict,
    DuplicateAnalysisUnit,
    PairedOutcomes,
    Rule7Violation,
    UnattainablePower,
    _family_ci_levels,
    _support_clamp,
    _widen,
    alpha_used,
    b_min,
    cluster_bootstrap,
    conservative_envelope,
    continuous_verdict,
    design_effect,
    effective_n,
    envelope_arms,
    exact_paired_quantiles,
    floor_clause,
    format_floor_pp,
    holm_steps,
    mcnemar_exact,
    mean_bootstrap_interval,
    min_detectable_difference,
    min_detectable_difference_exact,
    mover_d_interval,
    observable_floor,
    paired_bootstrap,
    paired_cluster_bootstrap,
    percentile,
    resolving_power,
    unattainable_clause,
    verdict,
    width_inflation,
    wilson_interval,
)

# `-ml` §3.2c — the five worked (a, b, c, d) rows, **as republished at 10 significant decimal
# places in the note's v1.5** (review m-ML-1). Bounds are in percentage points; the p-values are
# exact rationals and are written as rationals so no decimal expansion is load-bearing.
#
# The precision and the tolerance below are one decision, not two: v1.2-v1.4 published these bounds
# at 4 dp *of a percentage point* (1e-6 as a proportion) while mandating a 1e-9 *proportion*
# tolerance in the same subsection, so the published `3.1763` sat 1.31e-7 from the true
# `3.1762869443...` — 131x the tolerance it was meant to be asserted against, and no implementation
# could satisfy it. 10 dp of a pp is 1e-12 as a proportion, three orders inside the mandate.
REGRESSION_FIXTURES = [
    # a,  b, c,  d,   diff_pp,  lo_pp,          hi_pp,           mcnemar_p
    (34, 6, 0, 0, +15.0, 3.1762869443, 29.0723243665, Fraction(1, 32)),
    (30, 6, 0, 4, +15.0, 3.8506738324, 27.7026867131, Fraction(1, 32)),
    (33, 6, 1, 0, +12.5, -0.9864868353, 26.8581964973, Fraction(1, 8)),
    (20, 8, 2, 10, +15.0, 0.1708978316, 28.7785182732, Fraction(7, 64)),
    (72, 10, 2, 1, +9.4, 1.4800198994, 18.2130920778, Fraction(79, 2048)),
]


# --- the pinned constant (`-ml` §3.2a, gate M-1) ------------------------------------------------


def test_z_95_is_the_notes_constant_and_not_1_96() -> None:
    assert _Z_95 == 1.959963984540054
    assert _Z_95 != 1.96


def test_z_is_keyword_only_and_defaults_to_the_pinned_constant() -> None:
    """`nlq_scoring.py`'s own shape: one module constant, `z` keyword-only (`-ml` §3.2a)."""
    params = inspect.signature(wilson_interval).parameters
    assert params["z"].kind is inspect.Parameter.KEYWORD_ONLY
    assert params["z"].default == _Z_95


def test_z_95_matches_the_inverse_normal_cdf() -> None:
    """It is Φ⁻¹(0.975), which is what makes 1.96 a typographic rounding rather than a rival.

    **The tolerance is deliberate and must not be tightened to `==`** (review n-ML-3): the pinned
    literal is the 16-significant-digit *decimal* of that double, not the double itself, so
    `_Z_95 = 1.959963984540054` and `NormalDist().inv_cdf(0.975) = 1.9599639845400536` differ by
    4.44e-16 — two ULPs. The fixtures are untouched by it either way (total float error against the
    60-digit truth is <= 1.44e-16), but a future "tighten the tolerances" pass turning this into an
    equality would fail in a module nobody changed.
    """
    from statistics import NormalDist

    assert _Z_95 != NormalDist().inv_cdf(0.975)
    assert abs(_Z_95 - NormalDist().inv_cdf(0.975)) < 1e-12


# --- Wilson (`-ml` §3.2a, §4.4's computed widths) -----------------------------------------------


@pytest.mark.parametrize(
    "successes,n,lo,hi",
    [
        # `-ml` §4.4's per-position widths, computed there at z = 1.959963984540054
        (0, 12, 0.000, 0.242),
        (12, 12, 0.758, 1.000),
        (0, 8, 0.000, 0.324),
        (0, 4, 0.000, 0.490),
        (4, 4, 0.510, 1.000),
        # `-ml` §3.1's worked case
        (40, 40, 0.912, 1.000),
        (34, 40, 0.709, 0.929),
    ],
)
def test_wilson_reproduces_the_notes_worked_intervals(successes, n, lo, hi) -> None:
    got_lo, got_hi = wilson_interval(successes, n)
    assert round(got_lo, 3) == lo
    assert round(got_hi, 3) == hi


def test_wilson_rejects_a_zero_denominator() -> None:
    with pytest.raises(ValueError):
        wilson_interval(0, 0)


# --- McNemar exact (`-ml` §3.2b) ----------------------------------------------------------------


@pytest.mark.parametrize("a,b,c,d,diff_pp,lo_pp,hi_pp,p", REGRESSION_FIXTURES)
def test_mcnemar_reproduces_the_regression_fixtures(a, b, c, d, diff_pp, lo_pp, hi_pp, p) -> None:
    """`-ml` §3.2c — 'assert to 1e-12 absolute. It is exact; a looser tolerance hides an
    implementation that is not.'"""
    assert abs(mcnemar_exact(b, c) - p) < 1e-12


def test_mcnemar_with_no_discordant_pairs_is_one() -> None:
    assert mcnemar_exact(0, 0) == 1.0


@pytest.mark.parametrize(
    "alpha,floor_table",
    [
        # `-ml` §3.2b / §9.1 — the small-sample floor, "the single most useful number for the
        # whole tool": minimum `b` to reach p <= alpha, per discordant count `c`.
        (0.05, {0: 6, 1: 8, 2: 10, 3: 12, 4: 13}),
        (0.025, {0: 7, 1: 9, 2: 11}),
    ],
)
def test_the_small_sample_floor_table(alpha, floor_table) -> None:
    for c, expected_b in floor_table.items():
        assert mcnemar_exact(expected_b, c) <= alpha
        assert mcnemar_exact(expected_b - 1, c) > alpha


# --- MOVER-D (`-ml` §3.2c) ----------------------------------------------------------------------


@pytest.mark.parametrize("a,b,c,d,diff_pp,lo_pp,hi_pp,p", REGRESSION_FIXTURES)
def test_mover_d_reproduces_the_regression_fixtures(a, b, c, d, diff_pp, lo_pp, hi_pp, p) -> None:
    """`-ml` §3.2c's mandate, restored: **1e-9 absolute on the proportion** (review m-ML-1).

    The margin, stated correctly (the shipped docstring was three orders out): `z = 1.96` moves
    these bounds by ~3e-4 pp = ~3e-6 as a proportion, which is ~3 000x — about three orders — above
    this tolerance. That is what makes the pinned constant load-bearing rather than decorative, and
    `test_the_pinned_z_constant_is_load_bearing_at_this_tolerance` asserts it directly.
    """
    lo, hi = mover_d_interval(a, b, c, d)
    assert abs(lo - lo_pp / 100) < 1e-9
    assert abs(hi - hi_pp / 100) < 1e-9


def test_the_pinned_z_constant_is_load_bearing_at_this_tolerance() -> None:
    """`-ml` §3.2a — the largest divergence is on the `34,6,0,0` row; it must be visible here.

    At the mandated 1e-9 proportion tolerance the rounded constant fails on **every** bound, not
    just this one, so the assertion is not a lucky single row.
    """
    for a, b, c, d, _diff, lo_pp, hi_pp, _p in REGRESSION_FIXTURES:
        rounded_z = mover_d_interval(a, b, c, d, z=1.96)
        assert abs(rounded_z[0] - lo_pp / 100) > 1e-9
        assert abs(rounded_z[1] - hi_pp / 100) > 1e-9


def test_mover_d_clamps_a_negative_radicand_and_a_bound_outside_a_probability() -> None:
    """P4-11 — `mover_d_interval`'s three clamps were untested, the unclosed twin of P3-15.

    The docstring calls them *"required, not cosmetic"*, and that was the only claim of its kind in
    the module with no test: replacing `max(0.0, lo_rad)` with `abs(lo_rad)` and dropping the
    `[-1, 1]` clamps both survived the suite. Both are reachable — swept here over every
    `(a, b, c, d)` with `n <= 60`: **6** tables drive the lower radicand negative (magnitude
    ~3e-17) and **14** produce a bound outside `[-1, 1]` (magnitude ~2e-16). Sub-display, exactly
    P3-15's finding — and MOVER-D is no longer only the `mcnemar-exact` path's instrument: note
    v1.8's conservative envelope puts it on **every** path, so its guards now carry more traffic
    than when they were written.

    Without the radicand clamp `math.sqrt` raises `ValueError`; without the `[-1, 1]` clamp the
    interval reports a difference of proportions outside the range one can take.
    """
    lo, hi = mover_d_interval(1, 0, 0, 1)         # lower radicand is -2.78e-17 here
    assert lo == 0.0 and hi == 0.0

    lo, hi = mover_d_interval(0, 0, 25, 0)        # unclamped lower bound is -1.0000000000000002
    assert lo == -1.0
    lo, hi = mover_d_interval(0, 25, 0, 0)        # unclamped upper bound is +1.0000000000000002
    assert hi == 1.0
    # ...and the clamps are not flattening an ordinary interval on the way past
    lo, hi = mover_d_interval(34, 6, 0, 0)
    assert -1.0 < lo < hi < 1.0


@pytest.mark.parametrize("a,b,c,d,diff_pp,lo_pp,hi_pp,p", REGRESSION_FIXTURES)
def test_the_paired_difference_is_b_minus_c_over_n(a, b, c, d, diff_pp, lo_pp, hi_pp, p) -> None:
    n = a + b + c + d
    assert round((b - c) / n * 100, 1) == diff_pp


def test_mover_d_clamps_a_negative_radicand() -> None:
    """`-ml` §3.2c — 'the max(0.0, …) clamps are required, not cosmetic'."""
    lo, hi = mover_d_interval(40, 0, 0, 0)
    assert -1.0 <= lo <= hi <= 1.0


# --- Rule 1: the paired table is constructible only from independent analysis units --------------


def test_from_units_builds_the_table() -> None:
    rows = [("u1", True, True), ("u2", True, False), ("u3", False, True), ("u4", False, False)]
    outcomes = PairedOutcomes.from_units("item", rows)
    assert outcomes.table == (1, 1, 1, 1)
    assert outcomes.n_units == 4
    assert outcomes.unit_kind == "item"


def test_from_units_raises_on_a_repeated_analysis_unit_id() -> None:
    """`-ml` §3.4 Rule 1 / §9.2(a) — 48 rows from 12 script ids, the shape the gate rejected."""
    rows = [(f"S-{i % 12:02d}", True, False) for i in range(48)]
    with pytest.raises(DuplicateAnalysisUnit):
        PairedOutcomes.from_units("conversation", rows)


def test_direct_construction_cannot_bypass_the_duplicate_guard() -> None:
    """Rule 1 says `from_units` is the only constructor; the guard holds on any route regardless."""
    with pytest.raises(DuplicateAnalysisUnit):
        PairedOutcomes(
            unit_kind="conversation",
            unit_ids=("S-01", "S-01"),
            a_correct=(True, False),
            b_correct=(False, True),
        )


# --- Rule 2: resolving power's inputs have no defaults -------------------------------------------


@pytest.mark.parametrize(
    "omitted", ["unit_kind", "design_effect", "basis", "alpha_family", "alpha_mdd"]
)
def test_resolving_power_inputs_are_keyword_only_with_no_default(omitted: str) -> None:
    """`-ml` §3.4 Rule 2 / §9.2(b) — 'the absence of a default is itself the test'.

    A default of 1.0 for `design_effect` would rebuild gate B-1 by omission: the caller who forgets
    clustering is exactly the caller the gate found.
    """
    kwargs = {
        "unit_kind": "conversation",
        "design_effect": 1.0,
        "basis": "by-construction",
        "alpha_family": 0.05,
        "alpha_mdd": 0.05,
    }
    kwargs.pop(omitted)
    with pytest.raises(TypeError):
        resolving_power(12, **kwargs)

    params = inspect.signature(resolving_power).parameters
    assert params[omitted].kind is inspect.Parameter.KEYWORD_ONLY
    assert params[omitted].default is inspect.Parameter.empty


def test_resolving_power_reports_effective_units() -> None:
    rp = resolving_power(
        48, unit_kind="conversation", design_effect=4.0, basis="assumed",
        alpha_family=0.05, alpha_mdd=0.05,
    )
    assert rp.n_effective == 12.0
    assert rp.n_units == 48


# --- Rule 3: MDD is exact and rounded up ---------------------------------------------------------


@pytest.mark.parametrize(
    "n_eff,exact_pp,printed_pp,floor_pp",
    [
        # `-ml` §7.1's table, α = 0.05. The exact column is shown there so nobody re-derives it.
        # The floor column is the note's **v1.5** one: 15.7 at n=38 and 7.0 at n=85, truncated.
        (12.0, 57.794, "57.8", "50.0"),
        (15.0, 47.559, "47.6", "40.0"),
        (20.0, 36.646, "36.7", "30.0"),
        (30.0, 25.075, "25.1", "20.0"),
        (38.0, 20.009, "20.1", "15.7"),
        (40.0, 19.046, "19.1", "15.0"),
        (48.0, 15.972, "16.0", "12.5"),
        (60.0, 12.857, "12.9", "10.0"),
        (85.0, 9.142, "9.2", "7.0"),
        (120.0, 6.509, "6.6", "5.0"),
    ],
)
def test_mdd_and_floor_reproduce_the_notes_table(n_eff, exact_pp, printed_pp, floor_pp) -> None:
    """The floor is asserted **through the formatter the report prints with**, never re-rounded.

    Re-rounding inside the test (`round(observable_floor(...) * 100, 1)`) reproduces the very
    defect being fixed: it asserts the presentation layer's arithmetic against itself, so a test
    can stay green while the printed line says something the value does not support. Rule 3 gives
    the two directions — MDD **up**, floor **down** — and `format_floor_pp` is the one place the
    floor's direction lives.
    """
    assert abs(min_detectable_difference_exact(n_eff, alpha=0.05) * 100 - exact_pp) < 5e-4
    assert f"{min_detectable_difference(n_eff, alpha=0.05) * 100:.1f}" == printed_pp
    assert format_floor_pp(observable_floor(n_eff, alpha=0.05)) == floor_pp


@pytest.mark.parametrize(
    "n_eff,mdd_pp,floor_pp",
    # `-ml` **v1.6** §7.1/§7.3 — the MDD column at the family-adjusted α = 0.025 (unchanged), and
    # the floor beside it at the **unadjusted** α = 0.05 (review M-ML-6). v1.2–v1.5's second floor
    # column (58.3 / 46.6 / 23.3 / 17.5) is deleted: it asserted impossibilities that are
    # attainable, since a member tested at a 0.05 Holm step reaches significance at `6/n`.
    [
        (12.0, "65.6", "50.0"),
        (15.0, "54.2", "40.0"),
        (30.0, "28.7", "20.0"),
        (40.0, "21.9", "15.0"),
    ],
)
def test_the_mdd_takes_the_family_alpha_and_the_floor_the_unadjusted_one(
    n_eff, mdd_pp, floor_pp
) -> None:
    """The two bounds on one printed line take **opposite** αs, on purpose (`-ml` v1.6 Rule 3).

    The MDD claims *"resolves >= X with 80% power"*, which is true only at the tightest step a
    member can be required to clear, α/k. The floor claims *"below Y nothing can reach significance
    at any observed outcome"*, which is true only at the **loosest** step it can face, the
    unadjusted α — printed at α/k it is `7/n`, and at n=40 a rank-2 member with b=6, c=0 clears its
    0.05 Holm step at p=0.031 while its 15.0 pp sits below the printed 17.5. Same falsity class as
    the `15.8` withdrawn in v1.5.
    """
    assert f"{min_detectable_difference(n_eff, alpha=0.025) * 100:.1f}" == mdd_pp
    assert format_floor_pp(observable_floor(n_eff, alpha=0.05)) == floor_pp


def test_resolving_power_computes_each_bound_at_its_own_alpha() -> None:
    """M-ML-6 in one object: `ResolvingPower` carries both αs and uses each where it belongs.

    The mutation this exists to kill is the delivered one — `observable_floor(n_eff,
    alpha=alpha_mdd)` — which printed 17.5 pp at n=40, k=2 and made the floor's own sentence false.
    """
    rp = resolving_power(
        40, unit_kind="item", design_effect=1.0, basis="by-construction",
        alpha_family=0.05, alpha_mdd=0.025,
    )
    assert rp.alpha_family == 0.05
    assert rp.alpha_mdd == 0.025
    assert rp.observable_floor == 6 / 40            # b_min(0.05), never b_min(0.025) = 7
    assert format_floor_pp(rp.observable_floor) == "15.0"
    assert f"{rp.mdd80 * 100:.1f}" == "21.9"        # and the MDD is still at α/k


def test_the_floor_truncation_is_guarded_against_the_bin_edge() -> None:
    """The guard stays; its justification changed with v1.6, and the wording follows it.

    `7/40 = 0.175` is `174.99999999999997` bins in IEEE doubles, so naive truncation prints
    **17.4** where the value is 17.5. That cell was the α=0.025, n=40 floor — **the column v1.6
    deleted** (M-ML-6) — so this guard is now **defensive, not a regression pin on a published
    figure**: swept over `n <= 2000` with the floor's `b_min = 6`, naive truncation never misfires.
    It is kept because `b_min` is a function of α, not the constant 6 (`-ml` §3.4 Rule 3a): any
    future α reopens the hazard, and the cost is one term.

    It is pinned **by the code's own expression**. `math.floor(x / precision)` and
    `math.floor(x * 1000)` are not interchangeable — the double nearest `0.001` is slightly above
    it, so the division rounds down across the bin edge where the multiplication does not — and
    testing the expression the code does not use is exactly how the original sweep missed this.
    """
    import math

    assert math.floor((7 / 40) / 0.001) == 174  # the code's expression: the wrong bin
    assert math.floor((7 / 40) * 1000) == 175  # an equivalent-looking one: no hazard to find
    assert format_floor_pp(7 / 40) == "17.5"  # guarded, whatever alpha put a 7 there
    # and the truncation is against the caller's `precision`, not a hardcoded 1000: the two agree
    # at the printed precision and nowhere else, which is what makes an "equivalent-looking"
    # rewrite of the expression invisible to a test that only ever passes the default.
    assert format_floor_pp(0.1234, precision=0.01) == "12.0"

    # Every floor the note now prints is `6/n`, and at that numerator the hazard is absent over
    # the whole range any pack could reach. This is what makes the guard defensive.
    for n in range(1, 2001):
        assert math.floor((6 / n) / 0.001 + 1e-12) == math.floor((6 / n) / 0.001)
    for n, expected in [
        (12, "50.0"), (15, "40.0"), (20, "30.0"), (30, "20.0"), (40, "15.0"),
        (48, "12.5"), (60, "10.0"), (120, "5.0"),
    ]:
        assert format_floor_pp(6 / n) == expected


def test_the_floor_truncates_and_never_ceilings_an_inexact_value() -> None:
    """Rule 3's reason, as an assertion: at n=38 the attainable `b=6, c=0` outcome IS significant.

    `6/38 = 15.789` pp reaches `p = 1/32 <= 0.05`, so a printed floor of `15.8` would be a sentence
    falsified by a table the same report can render. Truncation to 15.7 keeps it true.
    """
    exact = observable_floor(38.0, alpha=0.05)
    printed = float(format_floor_pp(exact))
    assert printed <= exact * 100
    assert mcnemar_exact(6, 0) <= 0.05
    assert (6 / 38) * 100 >= printed


def test_the_floor_at_exactly_b_min_effective_units_is_still_attainable() -> None:
    """Review m-ML-7 — `floor_clause`'s `> 1.0` boundary was load-bearing and untested: mutating
    it to `>= 1.0` survived all 314 tests while printing two false clauses at `n_eff == b_min`.

    At `n_eff = 6` with `alpha_family = 0.05` the floor is exactly `6/6 = 1.0`. The `exceeds the
    units available` form would claim no observed difference can reach significance — but `b=6,
    c=0` on 6 units is a 100 pp difference at `p = 0.031`, which does. The strict `>` is what keeps
    the attainable form, and this pins the boundary from both sides.
    """
    rp = resolving_power(
        6, unit_kind="item", design_effect=1.0, basis="by-construction",
        alpha_family=0.05, alpha_mdd=0.05,
    )
    assert rp.observable_floor == 1.0
    assert mcnemar_exact(b_min(0.05), 0) <= 0.05  # the outcome the mutant declares impossible
    clause = floor_clause(rp)
    assert clause.startswith("differences below 100.0 pp cannot reach significance")
    assert "exceeds" not in clause

    # ...and one effective unit fewer is genuinely unattainable, so the other form is not dead.
    thin = resolving_power(
        5, unit_kind="item", design_effect=1.0, basis="by-construction",
        alpha_family=0.05, alpha_mdd=0.05,
    )
    assert thin.observable_floor > 1.0
    assert "exceeds the 5 effective units available" in floor_clause(thin)


def test_mdd_is_ceilinged_so_the_printed_number_actually_delivers_its_power() -> None:
    """`-ml` §3.4 Rule 3 / §9.3 — rounding to nearest would print 19.0 pp, whose measured power is
    0.798, below the 0.80 the sentence claims. 19.1 pp gives 0.8023."""
    from modelbench.stats import _mcnemar_power

    printed = min_detectable_difference(40.0, alpha=0.05)
    assert round(printed * 100, 1) == 19.1
    assert _mcnemar_power(40, printed, alpha=0.05) >= 0.80
    assert _mcnemar_power(40, 0.190, alpha=0.05) < 0.80


def test_mdd_is_not_a_constant() -> None:
    """S1 done-condition 5, first half — it returns different values for different n."""
    values = {min_detectable_difference(float(n), alpha=0.05) for n in (12, 20, 40, 85)}
    assert len(values) == 4


def test_mdd_is_not_the_eight_over_n_rule_of_thumb() -> None:
    """`-ml` §3.4 Rule 3 — 8/n gives 20.0 pp where the note says 19.1 pp; it is not code."""
    assert round(min_detectable_difference(40.0, alpha=0.05) * 100, 1) != round(8 / 40 * 100, 1)


def test_mdd_refuses_a_bare_observation_count() -> None:
    """S1 done-condition 5, the B-1 detector; `-ml` §3.4 Rule 2 and §9.3.

    `min_detectable_difference` takes `n_effective: float`, never `n: int`, so passing a raw
    observation count is a visible mislabel at the call site rather than an invisible one inside
    the function. This is the assertion that would have caught v1.1's
    `min_detectable_difference(48)` printing 16.7 pp for a clustered pack whose honest figure is
    57.8 pp.
    """
    with pytest.raises(TypeError):
        min_detectable_difference(48, alpha=0.05)
    with pytest.raises(TypeError):
        min_detectable_difference_exact(48, alpha=0.05)
    assert min_detectable_difference(48.0, alpha=0.05) > 0


# --- Rule 4: verdict() asserts its preconditions and refuses --------------------------------------


def _outcomes(a: int, b: int, c: int, d: int, unit_kind: str = "item") -> PairedOutcomes:
    rows: list[tuple[str, bool, bool]] = []
    for i in range(a):
        rows.append((f"a{i}", True, True))
    for i in range(b):
        rows.append((f"b{i}", True, False))
    for i in range(c):
        rows.append((f"c{i}", False, True))
    for i in range(d):
        rows.append((f"d{i}", False, False))
    return PairedOutcomes.from_units(unit_kind, rows)


def _rp(
    n: int,
    unit_kind: str = "item",
    deff: float = 1.0,
    basis: str = "by-construction",
    alpha_mdd: float = 0.05,
    alpha_family: float = 0.05,
):
    return resolving_power(
        n, unit_kind=unit_kind, design_effect=deff, basis=basis,
        alpha_family=alpha_family, alpha_mdd=alpha_mdd,
    )


def test_verdict_requires_the_resolving_power_to_belong_to_this_table() -> None:
    """`-ml` §3.4 Rule 4 precondition 1 / §9.2(c)."""
    with pytest.raises(ValueError):
        verdict(_outcomes(34, 6, 0, 0), resolving=_rp(39), metric_name="m", family=["m"])


def test_verdict_requires_matching_unit_kinds() -> None:
    """Rule 4 precondition 2."""
    with pytest.raises(ValueError):
        verdict(
            _outcomes(34, 6, 0, 0),
            resolving=_rp(40, unit_kind="conversation"),
            metric_name="m",
            family=["m"],
        )


def test_verdict_requires_the_family_adjusted_alpha() -> None:
    """Rule 4 precondition 3 — a k-member family cannot be reported at alpha=0.05 by oversight."""
    with pytest.raises(ValueError):
        verdict(
            _outcomes(34, 6, 0, 0),
            resolving=_rp(40, alpha_mdd=0.05),
            metric_name="m",
            family=["m", "other"],
        )
    # the same call at alpha = 0.05/2 is accepted
    verdict(
        _outcomes(34, 6, 0, 0),
        resolving=_rp(40, alpha_mdd=0.025),
        metric_name="m",
        family=["m", "other"],
    )


def test_verdict_correction_k_defaults_to_len_family_and_matches_the_omitted_path() -> None:
    """§3.2.1 — `correction_k=None` (the default) reproduces today's one call site exactly: the
    precondition-3 check against `len(family)`, asserted both by omitting the keyword and by
    passing it explicitly equal to `len(family)` (`-ml` review's own stated test obligation)."""
    with pytest.raises(ValueError):
        verdict(
            _outcomes(34, 6, 0, 0), resolving=_rp(40, alpha_mdd=0.05), metric_name="m",
            family=["m", "other"], correction_k=None,
        )
    v_omitted = verdict(
        _outcomes(34, 6, 0, 0), resolving=_rp(40, alpha_mdd=0.025), metric_name="m",
        family=["m", "other"],
    )
    v_explicit = verdict(
        _outcomes(34, 6, 0, 0), resolving=_rp(40, alpha_mdd=0.025), metric_name="m",
        family=["m", "other"], correction_k=2,
    )
    assert v_omitted.text == v_explicit.text


def test_verdict_correction_k_decouples_the_divisor_from_the_familys_own_length() -> None:
    """§3.2.1 — FR-8's candidate axis needs a correction size independent of `len(family)`: a
    16-candidate ladder's `alpha_mdd = alpha_family / 16` fails precondition 3 against a 1-member
    `family` today, and is accepted once `correction_k=16` names the real divisor — `family` keeps
    its only remaining job, the `metric_name in family` membership check, untouched."""
    with pytest.raises(ValueError):
        verdict(
            _outcomes(34, 6, 0, 0), resolving=_rp(40, alpha_mdd=0.05 / 16), metric_name="m",
            family=["m"],
        )
    v = verdict(
        _outcomes(34, 6, 0, 0), resolving=_rp(40, alpha_mdd=0.05 / 16), metric_name="m",
        family=["m"], correction_k=16,
    )
    assert v.metric_name == "m"
    # membership is still checked against `family`, unaffected by `correction_k`
    with pytest.raises(ValueError):
        verdict(
            _outcomes(34, 6, 0, 0), resolving=_rp(40, alpha_mdd=0.05 / 16), metric_name="unlisted",
            family=["m"], correction_k=16,
        )


def test_verdict_requires_the_metric_to_be_in_the_family() -> None:
    with pytest.raises(ValueError):
        verdict(_outcomes(34, 6, 0, 0), resolving=_rp(40), metric_name="unlisted", family=["m"])


def test_verdict_requires_a_design_effect_of_at_least_one() -> None:
    """Rule 4 precondition 4."""
    with pytest.raises(ValueError):
        verdict(
            _outcomes(34, 6, 0, 0), resolving=_rp(40, deff=0.5), metric_name="m", family=["m"]
        )


# --- the three verdict strings (`-ml` §3.2e), which AC-4 is checked against -----------------------


def test_distinguishable_renders_the_notes_first_string() -> None:
    """AC-4's counter-case: 40/40 vs 34/40 IS distinguishable, and the old marginal-overlap rule
    got it backwards (`-ml` §3.1, plan S1 done-condition 3)."""
    v = verdict(_outcomes(34, 6, 0, 0), resolving=_rp(40), metric_name="cleanThroughTurn4",
                family=["cleanThroughTurn4"])
    assert v.distinguishable is True
    assert v.text == (
        "A is better than B on cleanThroughTurn4: +15.0 pp (95% CI [3.2, 29.1] pp), "
        "n=40 paired items (unit: item, design effect 1.00), McNemar exact p=0.031 (b=6, c=0)."
    )
    assert "not distinguishable at this sample size" not in v.text.lower()


def test_not_distinguishable_renders_the_notes_second_string() -> None:
    v = verdict(_outcomes(33, 6, 1, 0), resolving=_rp(40), metric_name="cleanThroughTurn4",
                family=["cleanThroughTurn4"])
    assert v.distinguishable is False
    assert v.text == (
        "Not distinguishable at this sample size. Observed difference +12.5 pp, "
        "95% CI [-1.0, 26.9] pp covers zero (b=6, c=1, McNemar exact p=0.125). "
        "This pack resolves differences of >=19.1 pp with 80% power at n=40 effective items "
        "(40 units, design effect 1.00, by-construction, alpha=0.05); the observed 12.5 pp is "
        "below that. Neither model is ranked above the other."
    )


def test_instruments_disagree_renders_both_components_in_prose() -> None:
    """`-ml` §3.2e verdict 3 — 'real and not rare'. McNemar decides; MOVER-D quantifies."""
    v = verdict(_outcomes(20, 8, 2, 10), resolving=_rp(40), metric_name="m", family=["m"])
    assert v.distinguishable is False
    assert v.text == (
        "Not distinguishable at this sample size. The effect-size interval [0.2, 28.8] pp "
        "excludes zero but the exact paired test does not reach alpha=0.05 (b=8, c=2, p=0.109). "
        "Reported as not distinguishable: the exact test is the decision rule."
    )


def test_the_better_arm_is_named_when_b_wins() -> None:
    """The stated difference and its interval must describe the SAME direction.

    Re-orienting the difference to the winner while leaving the interval in A-minus-B orientation
    prints `+15.0 pp (95% CI [-29.1, -3.2] pp)` — a positive effect with a wholly negative
    interval, which is not a hard failure anywhere but is exactly the kind of internally
    contradictory line a measuring instrument must not emit.
    """
    v = verdict(_outcomes(34, 0, 6, 0), resolving=_rp(40), metric_name="m", family=["m"],
                a_label="cand", b_label="incumbent")
    assert v.text == (
        "incumbent is better than cand on m: +15.0 pp (95% CI [3.2, 29.1] pp), "
        "n=40 paired items (unit: item, design effect 1.00), McNemar exact p=0.031 (b=0, c=6)."
    )


@pytest.mark.parametrize(
    ("b", "c", "winner", "loser"), [(6, 0, "incumbent", "cand"), (0, 6, "cand", "incumbent")]
)
def test_the_arm_with_fewer_errors_is_named_when_lower_is_better(b, c, winner, loser) -> None:
    """GAL-F0023 — on an error rate `b` counts items only A got wrong, so the arm with the higher
    rate loses. The figure and interval are the winner's margin, positive, as for any metric."""
    v = verdict(_outcomes(34, b, c, 0), resolving=_rp(40), metric_name="m", family=["m"],
                a_label="cand", b_label="incumbent", lower_is_better=True)
    assert v.text == (
        f"{winner} is better than {loser} on m: +15.0 pp (95% CI [3.2, 29.1] pp), "
        f"n=40 paired items (unit: item, design effect 1.00), McNemar exact p=0.031 (b={b}, c={c})."
    )


def test_lower_is_better_moves_only_the_named_winner() -> None:
    """`diff`/`ci` stay A-minus-B on the raw rate (`report._polarity_corrected` reads them so), and
    a sentence that names no winner does not change."""
    def both(table):
        return [
            verdict(_outcomes(*table), resolving=_rp(40), metric_name="m", family=["m"],
                    lower_is_better=polarity)
            for polarity in (False, True)
        ]

    raw, lower = both((34, 6, 0, 0))
    assert lower.diff == raw.diff == pytest.approx(0.15)
    assert lower.ci == raw.ci and lower.ci[0] > 0
    assert lower.distinguishable and raw.distinguishable
    # covers zero; excludes zero without significance — neither sentence names a winner
    for table in ((33, 6, 1, 0), (33, 1, 6, 0), (20, 8, 2, 10)):
        raw, lower = both(table)
        assert not raw.distinguishable
        assert lower == raw


def test_a_negative_observed_difference_keeps_its_sign_when_not_distinguishable() -> None:
    """The non-significant strings stay in A-minus-B orientation, sign included, so the printed
    difference always sits inside the printed interval."""
    v = verdict(_outcomes(33, 1, 6, 0), resolving=_rp(40), metric_name="m", family=["m"])
    assert "Observed difference -12.5 pp, 95% CI [-26.9, 1.0] pp covers zero" in v.text


def test_an_observed_difference_above_the_mdd_renders_the_notes_alternate_clause() -> None:
    """M-ML-7 / P3-2 — the closing clause was fixed prose and false on 17% of the tables that
    printed it. `-ml` v1.7 §3.2e mandates the alternate wording verbatim, discordance counts
    included: they are the reason the two numbers point opposite ways, and without them the
    sentence reads as the instrument contradicting itself.

    This is §7.1's *normal case for a model swap* — a candidate that wins more than it loses
    without strictly dominating — not a corner.
    """
    v = verdict(_outcomes(1, 13, 5, 1), resolving=_rp(20), metric_name="m", family=["m"])
    assert v.distinguishable is False
    assert "is below that" not in v.text
    assert (
        "This pack resolves differences of >=36.7 pp with 80% power at n=20 effective items "
        "(20 units, design effect 1.00, by-construction, alpha=0.05); the observed 40.0 pp is "
        "at or above that, but the MDD assumes strict dominance and this comparison is not "
        "strictly "
        "dominant (b=13, c=5), so the difference required for 80% power at this discordance mix "
        "is larger (§7.1)."
    ) in v.text


def test_the_alternate_clause_names_the_discordance_split_of_the_losing_direction() -> None:
    """The note's own second case, `(n=30, b=5, c=13)` — the candidate *loses* more than it wins,
    and the counts printed must be this table's, not the winning direction's."""
    v = verdict(_outcomes(6, 5, 13, 6), resolving=_rp(30), metric_name="m", family=["m"])
    assert (
        "the observed 26.7 pp is at or above that, but the MDD assumes strict dominance"
    ) in v.text
    assert "not strictly dominant (b=5, c=13)" in v.text


def test_the_rendered_power_is_the_power_the_mdd_was_computed_at() -> None:
    """Review n-ML-6 — `"80% power"` was hard-coded in three rendered strings while `power` is a
    `resolving_power` parameter, so a caller who passed 0.90 got three sentences claiming a power
    the figure beside them does not have."""
    rp = resolving_power(
        40, unit_kind="item", design_effect=1.0, basis="by-construction",
        alpha_family=0.05, alpha_mdd=0.05, power=0.90,
    )
    v = verdict(_outcomes(33, 6, 1, 0), resolving=rp, metric_name="m", family=["m"])
    assert "90% power" in v.text
    assert "80% power" not in v.text
    # ...and the unattainable replacement, the other sentence that names it.
    thin = resolving_power(
        5, unit_kind="item", design_effect=1.0, basis="by-construction",
        alpha_family=0.05, alpha_mdd=0.05, power=0.90,
    )
    assert thin.mdd80 is None
    assert "no effect size attains 90% power." in unattainable_clause(thin, "items")


def test_an_observed_difference_below_the_mdd_keeps_the_notes_original_clause() -> None:
    """The conditional's other branch stays exactly as `-ml` §3.2e verdict 2 publishes it."""
    v = verdict(_outcomes(33, 6, 1, 0), resolving=_rp(40), metric_name="m", family=["m"])
    assert "the observed 12.5 pp is below that." in v.text
    assert "strictly dominant" not in v.text


def test_verdict_carries_the_marginal_overlap_diagnostic() -> None:
    """FR-15's literal rule survives as a printed diagnostic, never as the verdict (`-ml` §3.2)."""
    v = verdict(_outcomes(34, 6, 0, 0), resolving=_rp(40), metric_name="m", family=["m"])
    assert v.marginal_overlap is True
    assert v.distinguishable is True


def test_the_marginal_overlap_diagnostic_can_say_no() -> None:
    """P4-8 — no test anywhere asserted the diagnostic is ever `False`.

    `tests/test_report.py` asserted only that the label substring is present, and the single
    `stats` assertion on the value was `is True`, so inverting the printed yes/no and computing
    both margins from the **same arm** both survived the suite. `-ml` §3.1 says the rule is inert
    in this lab's regime — which caps the severity and is exactly why the one number it does print
    has to be right rather than merely present.

    At 40/40 against 20/40 the two Wilson intervals are disjoint by a wide margin, so a diagnostic
    computing both margins from one arm cannot reproduce it.
    """
    v = verdict(_outcomes(20, 20, 0, 0), resolving=_rp(40), metric_name="m", family=["m"])
    a_lo, a_hi = wilson_interval(40, 40)
    b_lo, b_hi = wilson_interval(20, 40)
    assert b_hi < a_lo                       # genuinely disjoint, not a boundary case
    assert v.marginal_overlap is False


# --- Rule 4's branch: clustering moves the decision off McNemar -----------------------------------


def test_a_design_effect_above_one_moves_the_decision_to_the_bootstrap() -> None:
    """`-ml` §3.4 Rule 4 / §9.2(d) — McNemar is anti-conservative and must not decide."""
    v = verdict(
        _outcomes(34, 6, 0, 0),
        resolving=_rp(40, deff=2.0, basis="measured"),
        metric_name="m",
        family=["m"],
    )
    assert v.decided_by == "conservative-envelope"
    assert "Decided by the conservative envelope on the paired difference — MOVER-D and the "\
        "exact paired bootstrap, the wider of the two at each bound — widened by " \
        "sqrt(DEFF)=1.41 for the declared clustering, in conjunction with McNemar's exact test" \
        in v.text


def test_an_assumed_basis_also_moves_the_decision_off_mcnemar() -> None:
    """Plan §5 test 12b's fail-safe: a probe that did not run yields `assumed`, and `assumed` must
    move the decision onto the conservative envelope even at a design effect of exactly 1.0."""
    v = verdict(
        _outcomes(34, 6, 0, 0),
        resolving=_rp(40, deff=1.0, basis="assumed"),
        metric_name="m",
        family=["m"],
    )
    assert v.decided_by == "conservative-envelope"


@pytest.mark.parametrize("basis", ["assumed", "measured"])
def test_the_fail_safe_path_names_the_basis_and_not_a_widening_that_did_not_happen(basis) -> None:
    """Review P3-3 — the trailing label said *"widened by sqrt(DEFF)=1.00 for the declared
    clustering"* on the path **every** comparison takes until S2's determinism probe lands. At
    `design_effect == 1.0` nothing was widened and no clustering was declared: what displaced
    McNemar is the unverified basis, and the sentence never named it.
    """
    v = verdict(
        _outcomes(34, 6, 0, 0),
        resolving=_rp(40, deff=1.0, basis=basis),
        metric_name="m",
        family=["m"],
    )
    assert "for the declared clustering" not in v.text
    # `-ml` v1.8 §3.2e(f) variant 2, published verbatim (review m-ML-10). The shipped wording was
    # prose invented in code, and its rationale half still said *"under clustering McNemar rejects
    # too readily"* on a comparison declaring **no** clustering — P3-3's own defect surviving in
    # the half P3-3 did not touch. The published variant gives the reason that is true here and
    # re-attaches the `because` clause to the instrument choice rather than to the widening.
    assert (
        "Decided by the conservative envelope on the paired difference — MOVER-D and the exact "
        "paired bootstrap, the wider of the two at each bound — the instrument here "
        f"because this comparison's design effect is {basis} rather than established by "
        "construction — with no widening applied (sqrt(DEFF)=1.00), in conjunction with "
        "McNemar's exact test (p=0.031) as a necessary condition: a design effect that was never "
        "established cannot license the exact test to carry a verdict, so it may withhold one but "
        "never carries one on its own."
    ) in v.text
    assert "under clustering McNemar rejects too readily" not in v.text


def test_a_real_widening_still_names_the_clustering_it_corrected_for() -> None:
    """The other side of P3-3's conditional: where the design effect *is* above 1.0 the widening
    happened and the original wording is true, so it must survive."""
    v = verdict(
        _outcomes(34, 6, 0, 0),
        resolving=_rp(40, deff=2.0, basis="measured"),
        metric_name="m",
        family=["m"],
    )
    # `-ml` v1.8 §3.2e(f) variant 1, published verbatim — the clustering rationale is true here.
    assert (
        "Decided by the conservative envelope on the paired difference — MOVER-D and the exact "
        "paired bootstrap, the wider of the two at each bound — widened by "
        "sqrt(DEFF)=1.41 for the declared clustering, in conjunction with McNemar's exact test "
        "(p=0.031) as a necessary condition: under clustering McNemar rejects too readily, so it "
        "may withhold a verdict but never carries one on its own."
    ) in v.text
    assert "no widening applied" not in v.text


def test_a_measured_basis_at_deff_one_also_moves_the_decision_off_mcnemar() -> None:
    """P2-1 — Rule 4's branch condition is `by-construction`, and the third enum value was untested.

    `mcnemar_may_decide` widened to `basis in ("by-construction", "measured")` — letting a measured
    basis into the McNemar seat at `design_effect == 1.0` — survived all 296 tests: `"assumed"` was
    covered at this boundary and `"measured"` was not. It became reachable in the fix round
    (`report.py` now preserves the weaker of the two *actual* bases instead of collapsing to
    `"assumed"`), and S2's runner is what will start producing it.

    A measured DEFF of exactly 1.0 is an estimate that came back at 1.0, not a design that makes it
    1.0 — the distinction Rule 4 is drawing is *provenance*, not magnitude.
    """
    v = verdict(
        _outcomes(34, 6, 0, 0),
        resolving=_rp(40, deff=1.0, basis="measured"),
        metric_name="m",
        family=["m"],
    )
    assert v.decided_by == "conservative-envelope"


def test_mcnemar_decides_only_at_deff_one_and_by_construction() -> None:
    v = verdict(_outcomes(34, 6, 0, 0), resolving=_rp(40), metric_name="m", family=["m"])
    assert v.decided_by == "mcnemar-exact"


# --- Rule 5: the design effect is a variance ratio, not a width ratio -----------------------------


def test_design_effect_is_the_squared_width_ratio() -> None:
    """`-ml` §3.4 Rule 5 — v1.1 called the ratio itself the design effect; an implementer following
    it literally would have divided by 2.6 where the truth was 7, over-stating effective n ~2.7x."""
    assert width_inflation(2.6457513110645907, 1.0) == pytest.approx(math.sqrt(7))
    assert design_effect(2.6457513110645907, 1.0) == pytest.approx(7.0)


def test_the_rho_equals_one_identity() -> None:
    """`-ml` §3.4 Rule 5 / §9.4 — 'when rho = 1, effective n must equal the cluster count'.

    §4.4's real case: 280 turns in 40 conversations, within-conversation correlation ~1, m = 7
    turns each. DEFF = 1 + (m-1)*rho = 7, width ratio sqrt(7) = 2.646 (v1.1's '~2.6'), and
    n_eff = 280/7 = 40 — exactly the conversation count. This is the one assertion that catches a
    squaring error in either direction.
    """
    m, rho, clusters = 7, 1.0, 40
    deff = 1 + (m - 1) * rho
    assert deff == 7.0
    assert effective_n(clusters * m, deff) == float(clusters)
    assert design_effect(math.sqrt(deff), 1.0) == pytest.approx(deff)


def test_a_width_ratio_used_as_a_design_effect_fails_the_identity() -> None:
    """The mutation Rule 5 exists to catch: dividing by 2.6 instead of 7."""
    assert effective_n(280, math.sqrt(7.0)) != 40.0


# --- Rule 6: cluster_bootstrap is one level -------------------------------------------------------


def test_cluster_bootstrap_resamples_units_not_observations() -> None:
    """`-ml` §3.4 Rule 6 / §4.4 — identical observations inside a cluster carry no extra info,
    so a clustered resample must be far wider than a naive Wilson interval over the raw count."""
    units = [[True] * 7 for _ in range(20)] + [[False] * 7 for _ in range(20)]
    result = cluster_bootstrap(units, B=2000, seed=20260902)
    assert isinstance(result, BootstrapResult)
    naive_lo, naive_hi = wilson_interval(140, 280)
    assert (result.hi - result.lo) > (naive_hi - naive_lo)
    assert result.point == pytest.approx(0.5)


def test_cluster_bootstrap_is_seeded_and_reproducible() -> None:
    units = [[True, False] for _ in range(12)]
    first = cluster_bootstrap(units, B=500, seed=7)
    assert cluster_bootstrap(units, B=500, seed=7) == first
    assert cluster_bootstrap(units, B=500, seed=8) != first


def test_cluster_bootstrap_seed_is_keyword_only_with_no_default() -> None:
    params = inspect.signature(cluster_bootstrap).parameters
    assert params["seed"].kind is inspect.Parameter.KEYWORD_ONLY
    assert params["seed"].default is inspect.Parameter.empty


def test_paired_bootstrap_is_seeded_and_reproducible() -> None:
    diffs = [1.0, 0.0, -1.0, 1.0, 1.0, 0.0, 1.0, -1.0, 0.0, 1.0]
    levels = (LEVEL_CI95_LO, LEVEL_CI95_HI)
    first = paired_bootstrap(diffs, B=500, seed=3, levels=levels)
    assert paired_bootstrap(diffs, B=500, seed=3, levels=levels) == first


# --- Q1: `mean_bootstrap_interval` — a one-sample mean CI, never `paired_bootstrap` on raw values -


def test_mean_bootstrap_interval_shares_the_resample_engine_with_paired_bootstrap(
    monkeypatch,
) -> None:
    """`-ml` review §3 — the resample engine (draw n with replacement, mean, repeat B times, sort)
    is factored out into `stats._bootstrap_means` and shared, never a second implementation with
    its own RNG draw order.

    A bit-identical-output comparison against `paired_bootstrap` is not enough to prove this: two
    genuinely different resample loops can still land on the same percentile bound by coincidence
    (measured: `rng.choices(data, k=n)` and `n` calls to `rng.choice` disagree on the *full*
    resample distribution but happened to agree on this fixture's 2.5th/97.5th percentiles).
    Instrumenting the shared helper itself is the test that cannot pass on a second, parallel
    implementation: it asserts `mean_bootstrap_interval` actually calls `_bootstrap_means`, with
    the caller's own data/B/seed, rather than merely producing a number that could have come from
    anywhere.
    """
    calls: list[tuple[tuple[float, ...], int, int]] = []
    real = stats_module._bootstrap_means

    def spy(data, *, B, seed):
        calls.append((tuple(data), B, seed))
        return real(data, B=B, seed=seed)

    monkeypatch.setattr(stats_module, "_bootstrap_means", spy)
    values = (0.2, 0.4, 0.6, 0.8, 1.0)
    levels = (LEVEL_CI95_LO, LEVEL_CI95_HI)
    mean_bootstrap_interval(values, B=200, seed=9, levels=levels, support=None)
    assert calls == [(values, 200, 9)]


def test_mean_bootstrap_interval_clamps_directly_never_via_a_difference_support() -> None:
    """`-ml` review §3 — `support` clamps the printed RESULT directly (the metric's own bounds),
    never `_support_clamp`'s `(lo - hi, hi - lo)` conversion, which is the wrong clamp for a
    one-sample mean. A support of `(0.45, 0.55)` narrower than the raw resample range proves the
    direction: the unclamped interval reaches below 0.45, the clamped one is pinned to exactly
    `(0.45, 0.55)` — a difference-support conversion would instead have clamped to `(-0.1, 0.1)`,
    a visibly different (and wrong) pair of bounds."""
    values = [0.1, 0.3, 0.5, 0.5, 0.7, 0.5, 0.3, 0.5, 0.7, 0.3]
    levels = (LEVEL_CI95_LO, LEVEL_CI95_HI)
    lo_unclamped, hi_unclamped = mean_bootstrap_interval(
        values, B=5000, seed=11, levels=levels, support=None
    )
    lo_clamped, hi_clamped = mean_bootstrap_interval(
        values, B=5000, seed=11, levels=levels, support=(0.45, 0.55)
    )
    assert lo_unclamped < 0.45
    assert hi_unclamped > 0.55
    assert (lo_clamped, hi_clamped) == (0.45, 0.55)


def test_mean_bootstrap_interval_leaves_the_interval_unclamped_when_support_is_none() -> None:
    values = [0.1, 0.3, 0.5, 0.5, 0.7, 0.5, 0.3, 0.5, 0.7, 0.3]
    lo, hi = mean_bootstrap_interval(
        values, B=5000, seed=11, levels=(LEVEL_CI95_LO, LEVEL_CI95_HI), support=None
    )
    assert lo < 0.45
    assert hi > 0.55


def test_mean_bootstrap_interval_refuses_fewer_than_two_values() -> None:
    """Mirrors `continuous_verdict`'s own refusal (Rule 8): a one-value interval is a point, and
    the string would report a CI of zero width as though it were a measurement."""
    with pytest.raises(ValueError):
        mean_bootstrap_interval(
            [0.5], B=100, seed=1, levels=(LEVEL_CI95_LO, LEVEL_CI95_HI), support=None
        )


def test_mean_bootstrap_interval_refuses_a_non_finite_value() -> None:
    """Mirrors `paired_bootstrap`'s own refusal: one NaN makes every resample mean NaN, and
    `sorted()` does not order a NaN."""
    with pytest.raises(ValueError):
        mean_bootstrap_interval(
            [0.5, float("nan")], B=100, seed=1, levels=(LEVEL_CI95_LO, LEVEL_CI95_HI), support=None
        )


def test_mean_bootstrap_interval_is_seeded_and_reproducible() -> None:
    values = [0.2, 0.4, 0.6, 0.8, 1.0]
    levels = (LEVEL_CI95_LO, LEVEL_CI95_HI)
    support = (0.0, 1.0)
    first = mean_bootstrap_interval(values, B=500, seed=5, levels=levels, support=support)
    again = mean_bootstrap_interval(values, B=500, seed=5, levels=levels, support=support)
    assert again == first


# --- Rule 7: no verdict path returns `distinguishable` below the observable floor -----------------


@pytest.mark.parametrize("deff", [2.0, 4.0, 7.0])
def test_no_clustered_verdict_is_distinguishable_below_the_observable_floor(deff: float) -> None:
    """`-ml` §3.4 Rule 7, on the exact table review B-ML-1 measured.

    The delivered build declared this 15.0 pp difference *distinguishable* at every one of these
    design effects while its own mandatory resolving-power line said nothing below 30.0 / 60.0 /
    105.0 pp could reach significance. A measuring instrument must not emit two statements that
    contradict each other, and here the wrong one was the verdict.
    """
    rp = _rp(40, deff=deff, basis="measured")
    v = verdict(
        _outcomes(34, 6, 0, 0), resolving=rp, metric_name="m", family=["m"],
    )
    assert abs(v.diff) < rp.observable_floor
    assert v.distinguishable is False


def test_rule_7_is_what_catches_the_case_the_widened_interval_still_misses() -> None:
    """The demotion is a real path, not a formality: at DEFF = 2 the interval alone is not enough.

    `sqrt(2) = 1.41` widening leaves the CI excluding zero, so the *interval* still says
    "distinguishable" while the report's own honesty line says nothing below 30.0 pp can reach
    significance at n_eff = 20. Rule 7 is the only thing standing between those two sentences, and
    the rendered text has to say which one won. At DEFF 4 and 7 the widened interval already covers
    zero and the demotion is not needed — which is why the invariant, not the demotion, is the
    property asserted above.

    **The table moved from `(34, 6, 0, 0)` to `(32, 8, 0, 0)` at note v1.8** (review M-ML-8): the
    printed interval is now the conservative **envelope** of the resample and MOVER-D, and on the
    old table the widened MOVER-D arm covers zero at DEFF 2, so nothing was left for Rule 7 to
    catch. That is the envelope *removing* a rejection, which is exactly what Rule 4 says it may
    do — and the demotion path it guards is still live one net win over, at the same floor.
    """
    rp = _rp(40, deff=2.0, basis="measured")
    v = verdict(
        _outcomes(32, 8, 0, 0), resolving=rp, metric_name="m", family=["m"],
    )
    assert v.ci[0] > 0  # the interval on its own excludes zero
    assert v.floor_demoted is True
    assert v.distinguishable is False
    assert "below this pack's observable floor" in v.text
    assert "differences below 30.0 pp cannot reach significance" in v.text
    assert "Rule 7" in v.text


def test_rule_7_compares_against_the_exact_floor_not_the_printed_one() -> None:
    """Rule 7's first detail — otherwise the invariant inherits the presentation layer's rounding.

    At n_eff = 38 the exact floor is `6/38 = 15.789` pp and the printed one is `15.7`. A difference
    of 15.75 pp sits between them: it is above what the report prints and below what can actually
    reach significance, so an invariant built on the printed value would let it through.
    """
    rp = _rp(38, deff=1.0, basis="by-construction")
    assert float(format_floor_pp(rp.observable_floor)) < 15.75 < rp.observable_floor * 100
    assert rp.observable_floor == 6 / 38

    # ...and the distinction has to change a *verdict*, not merely two numbers. At DEFF = 1.335 the
    # exact floor is 20.025 pp and the printed one is 20.0 pp, so an observed 20.0 pp sits in the
    # gap: below what can actually reach significance, not below what the report prints. Only the
    # exact comparison demotes it. Asserting the two floats alone left the mutation
    # `below_floor = abs(diff) < float(format_floor_pp(...)) / 100` alive.
    clustered = _rp(40, deff=1.335, basis="measured")
    assert clustered.observable_floor * 100 == pytest.approx(20.025, abs=1e-3)
    assert format_floor_pp(clustered.observable_floor) == "20.0"
    v = verdict(
        _outcomes(32, 8, 0, 0), resolving=clustered, metric_name="m", family=["m"],
    )
    assert v.diff * 100 == pytest.approx(20.0)
    assert v.ci[0] > 0  # the interval alone would rank it
    assert v.floor_demoted is True
    assert v.distinguishable is False


def test_the_mcnemar_path_satisfies_rule_7_by_construction() -> None:
    """The asymmetry that makes Rule 7 a real detector rather than a formality (`-ml` §3.4 Rule 7).

    Exhaustively over the note's sample sizes and every discordant split, McNemar significance
    already implies `|b - c| / n >= b_min(alpha) / n`. So the invariant never fires on the valid
    branch, and every time it *does* fire it is reporting a defect in the substitute instrument.
    """
    smallest = b_min(0.05)
    assert smallest == 6
    for m in range(401):
        for alpha in (0.05, 0.025):
            # `mcnemar_exact(b, c)` depends on `m = b + c` and `k = min(b, c)` only, and is
            # increasing in `k` while `|b - c| = m - 2k` decreases: so the largest rejecting `k`
            # is the only case that can violate the bound. Binary search it rather than sweeping
            # 80k tables, which is what makes `b + c <= 400` affordable here.
            lo, hi = -1, m // 2 + 1
            while hi - lo > 1:
                mid = (lo + hi) // 2
                if mcnemar_exact(m - mid, mid) <= alpha:
                    lo = mid
                else:
                    hi = mid
            if lo >= 0:
                assert (m - 2 * lo) >= smallest


def test_rule_7_raises_on_the_mcnemar_path_where_it_is_a_theorem() -> None:
    """m-ML-6 — the response splits by path, because the invariant has two different statuses.

    On `mcnemar-exact` it is a **theorem**: with the floor at the unadjusted α, `p <= alpha_step <=
    alpha_family` implies `|b−c| >= b_min(0.05) = 6`, hence `|diff| >= 6/n`, at every Holm step —
    verified exhaustively over every `(b, c)` with `b + c <= 400` by the test above. So a fire
    there cannot come from the data; it can only come from a defect in one of the two independent
    routes that produce the two numbers, and **silently demoting it discards exactly the detector
    property Rule 7 exists for** ("a substituted instrument surfaces as a contradiction rather than
    as a plausible number"). The only way to reach the branch is to build the corrupted state, so
    that is what this does: a `ResolvingPower` whose floor did not come from `b_min/n_effective`.
    """
    honest = _rp(40)
    corrupted = dataclasses.replace(honest, observable_floor=0.30)
    with pytest.raises(Rule7Violation) as excinfo:
        verdict(_outcomes(34, 6, 0, 0), resolving=corrupted, metric_name="m", family=["m"])
    assert "mcnemar-exact" in str(excinfo.value)

    # ...and the same corruption on the substitute path demotes and names, rather than raising:
    # there the invariant is a guard, and raising would abort on ordinary clustered data.
    substitute = dataclasses.replace(corrupted, design_effect=1.0, basis="assumed")
    v = verdict(
        _outcomes(34, 6, 0, 0), resolving=substitute, metric_name="m", family=["m"],
    )
    assert v.decided_by == "conservative-envelope"
    assert v.floor_demoted is True
    assert v.distinguishable is False


def test_the_rule_7_raise_is_not_suppressed_by_a_metric_past_the_holm_stop() -> None:
    """n-ML-8 — the theorem says nothing about Holm, so the raise must not be gated on it.

    `fired = raw_significant and holm_tested and below_floor` put `holm_tested` in front of the
    **raise** as well as the demotion. The theorem is `p <= alpha_step <= alpha_family` implies
    `|b-c| >= b_min`; whether Holm tested this member is not one of its premises, so a genuine
    module bug — the two independently computed numbers contradicting each other — went undetected
    for every member past the stop. The two conditions are split: the raise takes
    `raw_significant and below_floor`, the demotion keeps `holm_tested`, where it belongs.

    Nothing visible changes for a well-formed input: the `not holm_tested` text branch already
    precedes the `floor_demoted` one.
    """
    corrupted = dataclasses.replace(_rp(40), observable_floor=0.30)
    for tested in (True, False):
        with pytest.raises(Rule7Violation):
            verdict(
                _outcomes(34, 6, 0, 0), resolving=corrupted, metric_name="m", family=["m"],
                holm_tested=tested,
            )


def test_a_metric_past_the_holm_stop_is_not_relabelled_as_below_the_floor() -> None:
    """P4-12 — `holm_tested`'s effect on `floor_demoted` was untested.

    Dropping it from the demotion condition is unreachable on `mcnemar-exact` (Rule 7 is a theorem
    there and now raises regardless), but on the cluster path it relabels a Holm-untested member's
    decision cell as *"below the observable floor"* — a reason that is not why it was not ranked.
    Holm not having tested it is the reason, and the report has its own wording for that.
    """
    substitute = dataclasses.replace(
        _rp(40), observable_floor=0.30, design_effect=1.0, basis="assumed"
    )
    v = verdict(
        _outcomes(34, 6, 0, 0), resolving=substitute, metric_name="m", family=["m"],
        holm_tested=False,
    )
    assert v.floor_demoted is False
    assert v.distinguishable is False
    assert "Not tested: Holm–Bonferroni stops" in v.text
    assert "observable floor" not in v.text


def test_verdict_refuses_a_holm_step_outside_the_two_alphas() -> None:
    """The theorem's premise, made checkable rather than assumed (`-ml` v1.6 §3.4 Rule 7).

    Holm's own steps are `α/(k−i)`, which lie in `[alpha_mdd, alpha_family]` by construction. A
    step outside that range is a caller defect, and left unchecked it would surface as the
    `Rule7Violation` above — a "module bug" raised at the wrong module.
    """
    rp = _rp(40, alpha_mdd=0.025)
    for bad in (0.0125, 0.10):
        with pytest.raises(ValueError):
            verdict(
                _outcomes(34, 6, 0, 0), resolving=rp, metric_name="m",
                family=["m", "other"], alpha_step=bad,
            )
    for good in (0.025, 0.05):
        verdict(
            _outcomes(34, 6, 0, 0), resolving=rp, metric_name="m",
            family=["m", "other"], alpha_step=good,
        )


def test_the_converse_of_rule_7_is_not_an_invariant() -> None:
    """Rule 7's second detail — `|diff| >= floor` does **not** imply distinguishable.

    `-ml` §3.2c row 4 is the counterexample already in this suite: n=40, `|diff| = 15.0` pp exactly
    at the α=0.05 floor, `p = 7/64 = 0.109375`, not distinguishable. Significance depends on the
    discordance *split*, not on `b - c`, and asserting the converse would fail on this fixture.
    """
    rp = _rp(40)
    v = verdict(_outcomes(20, 8, 2, 10), resolving=rp, metric_name="m", family=["m"])
    assert abs(v.diff) == pytest.approx(rp.observable_floor)
    assert v.distinguishable is False
    assert v.floor_demoted is False


# --- B-ML-1: the clustered interval must respond to the declared design effect --------------------


def test_the_clustered_interval_widens_with_the_declared_design_effect() -> None:
    """B-ML-1 — the delivered interval was identical to four decimals across DEFF 2, 4 and 7.

    An i.i.d. resample of the rows of the paired table cannot see the clustering those rows are
    declared to carry, so `design_effect` never entered the interval at all: the branch changed the
    instrument's *name* and not its interval.
    """
    widths = []
    for deff in (1.0, 2.0, 4.0, 7.0):
        v = verdict(
            _outcomes(34, 6, 0, 0), resolving=_rp(40, deff=deff, basis="assumed"),
            metric_name="m", family=["m"],
        )
        widths.append(v.ci[1] - v.ci[0])
    assert widths == sorted(widths)
    assert len(set(round(w, 6) for w in widths)) == 4


# --- B-ML-2: the substitute may never declare what the exact test refuses ------------------------


@pytest.mark.parametrize("b,c", [(7, 1), (9, 2), (11, 3)])
def test_the_substitute_path_never_declares_what_the_exact_test_refuses(b: int, c: int) -> None:
    """B-ML-2 — the untested corner is the **default** one, and it was anti-conservative.

    At `design_effect == 1.0` with `basis == "assumed"` — the fail-safe every comparison carries
    until S2 lands the determinism probe — the decision moves off McNemar and `sqrt(1.0)` widens
    nothing, so a bare percentile interval decided. These three tables were measured firing at
    p = 0.057–0.070, where the exact test refuses. Rule 7 does not catch them: 15.0, 17.5 and
    20.0 pp are all **at or above** the 15.0 pp floor.

    The fix is Rule 4's permitted form: on any non-`by-construction` path the decision is a
    **conjunction** — the widened CI excludes zero **and** `mcnemar_exact <= alpha_step`. The
    objection to McNemar under clustering is that it *rejects* too readily, so a necessary
    condition only ever removes rejections and the result is uniformly at least as conservative as
    either instrument alone.
    """
    rp = _rp(40, deff=1.0, basis="assumed")
    v = verdict(
        _outcomes(40 - b - c, b, c, 0), resolving=rp, metric_name="m", family=["m"],
    )
    assert 0.05 < mcnemar_exact(b, c) < 0.08  # the exact test refuses, and not by a wide margin
    assert v.ci[0] > 0  # the interval on its own would have ranked it
    assert abs(v.diff) >= rp.observable_floor  # so Rule 7 is not what saves it
    assert v.floor_demoted is False
    assert v.distinguishable is False
    assert "The conservative envelope interval" in v.text
    assert "the exact paired test does not reach alpha=0.05" in v.text
    assert "on this path the exact test is a necessary condition, and it is not met" in v.text


@pytest.mark.parametrize("deff,basis", [(1.0, "assumed"), (1.0, "measured"), (2.0, "measured")])
def test_the_conjunction_still_ranks_a_table_both_instruments_accept(deff, basis) -> None:
    """The veto only *removes* rejections — it must not remove the ones both instruments allow.

    `(34, 6, 0, 0)` is p=0.031 and a widened interval that excludes zero at DEFF 1 and 2, and its
    15.0 pp is not below the 15.0 pp floor at DEFF 1. A conjunction that never ranks anything would
    pass B-ML-2's test and be useless.
    """
    rp = _rp(40, deff=deff, basis=basis)
    v = verdict(
        _outcomes(34, 6, 0, 0), resolving=rp, metric_name="m", family=["m"],
    )
    assert v.decided_by == "conservative-envelope"
    assert v.distinguishable is (deff == 1.0)  # at DEFF 2 the floor has moved to 30.0 pp
    if deff == 1.0:
        assert "is better than" in v.text


def test_the_veto_is_tested_at_the_holm_step_and_not_at_the_family_alpha() -> None:
    """m-ML-12 — the veto's alpha was untested on the path every comparison currently takes.

    Testing the conjunction's second conjunct at `resolving.alpha_family` instead of the Holm step
    `alpha` survived all 353 tests, and it is not an equivalent mutation: at n=40, k=2, DEFF=1.0,
    `basis="assumed"`, `(b=6, c=0)` McNemar's exact p is 1/32 = 0.031, which the alpha/2 = 0.025
    step refuses and the unadjusted 0.05 accepts. So the multiplicity correction could be removed
    from the substitute path without a test noticing, and the verdict flips when it is.

    Both directions are asserted: a veto that never lets anything through would pass the first
    assertion and be useless.
    """
    rp = _rp(40, deff=1.0, basis="assumed", alpha_mdd=0.025)
    assert mcnemar_exact(6, 0) == pytest.approx(1 / 32)
    common = dict(resolving=rp, metric_name="m", family=["m", "other"])
    at_step = verdict(_outcomes(34, 6, 0, 0), alpha_step=0.025, **common)
    at_family = verdict(_outcomes(34, 6, 0, 0), alpha_step=0.05, **common)
    assert at_step.decided_by == "conservative-envelope"
    assert at_step.alpha_used == 0.025
    assert at_step.distinguishable is False
    assert at_family.distinguishable is True


def test_at_deff_one_the_printed_interval_is_never_narrower_than_the_mover_d_it_replaces() -> None:
    """M-ML-8 — this test **inverted** at note v1.8, and its rationale survives the inversion.

    It used to assert the opposite: that at `sqrt(1.0) = 1.0` the "widened" interval was the bare
    percentile one and was **narrower** than the MOVER-D that McNemar's own path would have
    quantified with. That was true of the delivered build, and it is exactly what M-ML-8 found
    wrong — measured exactly, MOVER-D covers 0.976 at n=40 against the bootstrap's 0.939 while the
    bootstrap prints narrower bounds on **100%** of the probability mass. A fail-safe that fires
    because *less* is known must not tighten the interval.

    Note v1.8 §3.4 Rule 4 replaces the resample-alone with the **conservative envelope**: the
    wider of the sqrt(DEFF)-widened percentile bootstrap and the sqrt(DEFF)-widened MOVER-D. At
    DEFF 1.00 that is MOVER-D, restoring §3.2c's effect-size instrument on the path where nothing
    about clustering was ever declared.

    **The rationale the old test carried is unchanged and still load-bearing:** the interval is not
    what makes this path conservative — the conjunction is (B-ML-2). The envelope only stops the
    interval from being *anti*-conservative while the veto does the deciding.
    """
    lo, hi = mover_d_interval(34, 6, 0, 0)
    v = verdict(
        _outcomes(34, 6, 0, 0), resolving=_rp(40, deff=1.0, basis="assumed"),
        metric_name="m", family=["m"],
    )
    assert v.ci[0] <= lo and v.ci[1] >= hi          # it contains MOVER-D, bound by bound
    assert (v.ci[1] - v.ci[0]) >= (hi - lo)
    assert v.ci == (pytest.approx(lo), pytest.approx(hi))   # at DEFF 1.00 it *is* MOVER-D here


def test_the_envelope_covers_zero_where_the_counts_are_too_thin_to_exclude_it() -> None:
    """M-ML-8(2) — the bare percentile interval **degenerates** at sparse discordant counts.

    At n=30 with `b=4, c=0` the resample has four non-zero rows, so
    `P(no +1 drawn) = (26/30)**30 = 1.4% < 2.5%` and the 2.5th percentile *cannot* be zero: the
    delivered build printed `[3.3, 26.7] pp`, **excluding zero**, against McNemar's exact
    p = 0.125 and MOVER-D's `[-0.6, 29.7]`. Under strict dominance at n=30 that fires on 20.3% of
    the probability mass, each time rendering §3.2e verdict 3's *"the interval excludes zero but
    the exact paired test does not"* on the strength of a degenerate interval rather than a real
    disagreement. The veto kept every one of those verdicts right; the printed quantification was
    not. MOVER-D covers zero exactly when the counts are too thin to support excluding it, so the
    envelope removes the degeneracy.
    """
    v = verdict(
        _outcomes(26, 4, 0, 0), resolving=_rp(30, deff=1.0, basis="assumed"),
        metric_name="m", family=["m"],
    )
    assert mcnemar_exact(4, 0) == pytest.approx(0.125)
    assert mover_d_interval(26, 4, 0, 0)[0] < 0 < mover_d_interval(26, 4, 0, 0)[1]
    assert v.ci[0] < 0 < v.ci[1]            # the printed interval no longer excludes zero
    assert v.distinguishable is False
    # ...so verdict 3's disagreement string is not printed on the strength of a degenerate interval
    assert "excludes zero but the exact paired test does not" not in v.text
    assert "covers zero" in v.text


def test_the_envelope_takes_each_bound_from_whichever_arm_is_more_conservative() -> None:
    """M-ML-8 / note v1.8 §3.4 Rule 4 — *"uniformly at least as conservative as either alone"*.

    That property is what fixes the reading of *"the wider of"*: it holds bound by bound, not by
    picking whichever of the two intervals has the larger total width. The tool-caller pack's own
    shape is the case that separates them — at `(a=4, b=5, c=3, d=0)`, n=12, the bootstrap is the
    wider interval overall while MOVER-D's **lower** bound is the more conservative one, so
    choosing one interval whole would print a lower bound *tighter* than an instrument it is
    supposed to dominate.
    """
    mover, boot = envelope_arms((4, 5, 3, 0), design_effect=1.0)
    env = conservative_envelope((4, 5, 3, 0), design_effect=1.0)

    assert mover[0] < boot[0] and boot[1] > mover[1]     # neither arm contains the other
    assert (boot[1] - boot[0]) > (mover[1] - mover[0])   # the bootstrap is the wider interval...
    assert env == (mover[0], boot[1])                    # ...and the envelope still takes both
    assert env[0] <= min(boot[0], mover[0]) and env[1] >= max(boot[1], mover[1])
    # `-ml` v1.11 Rule 4's second published anchor, re-derived under the closed form rather than
    # adjusted: `(4, 5, 3, 0)` at DEFF 1.00 renders [-27.1, 58.3] pp, and it is the anchor that
    # pins the bound-by-bound reading because the two arms disagree about which is conservative.
    assert (round(env[0] * 100, 1), round(env[1] * 100, 1)) == (-27.1, 58.3)


def test_the_closed_form_agrees_with_the_resample_wherever_the_resample_is_stable() -> None:
    """`-ml` v1.11 §3.4 Rule 4 acceptance 2 — the substitution check: same definition, better
    arithmetic.

    "Where the resample is stable" is decided **operationally**, by running the resample at
    several seeds and keeping only the tables where it does not move: that needs no second copy of
    the exact CDF in the test, so the two routes stay genuinely independent. Where the resample
    *does* move with the seed it is estimating an atomic quantile within Monte-Carlo error of an
    atom boundary, and there is no single number for the closed form to agree with — which is the
    defect, not a disagreement.
    """
    levels = (LEVEL_CI95_LO, LEVEL_CI95_HI)
    compared = 0
    for b in range(0, 11, 2):
        for c in range(0, min(b, 12 - b) + 1, 2):
            table = (12 - b - c, b, c, 0)
            diffs = [1.0] * b + [-1.0] * c + [0.0] * (12 - b - c)
            drawn = [paired_bootstrap(diffs, B=10_000, seed=s, levels=levels) for s in range(3)]
            if len(set(drawn)) != 1:
                continue                      # the resample is unstable here; nothing to compare
            compared += 1
            assert exact_paired_quantiles(table, levels=levels) == pytest.approx(
                drawn[0], abs=0.001
            ), table
    assert compared >= 10, f"only {compared} tables had a stable resample to compare against"


@pytest.mark.parametrize(
    "lo_level, hi_level, expected",
    [
        (Fraction(1, 4), Fraction(3, 4), (-1.0, 0.0)),   # both levels ON an atom boundary
        (Fraction(1, 5), Fraction(4, 5), (-1.0, 1.0)),   # both just BELOW one
        (Fraction(3, 10), Fraction(1), (0.0, 1.0)),      # just ABOVE one, and the top of (0, 1]
    ],
)
def test_the_exact_quantile_takes_the_atom_the_level_lands_on(
    lo_level, hi_level, expected
) -> None:
    """Review P8-4 — the estimator is `inf{ s/n : F(s) >= p }`, and `>=` is where that is written.

    `(0, 1, 1, 0)` is the fixture that separates it: `n = 2`, three atoms at `s/n ∈ {-1, 0, 1}`
    with CDF exactly `1/4, 3/4, 1`, so a level can be placed **on** an atom boundary rather than
    between two. That is the only place `inf{ v : F(v) >= p }` and `inf{ v : F(v) > p }` differ,
    and it is the property the docstring's *"the two agree by construction"* claim — that this is
    `percentile`'s estimator over a known distribution rather than a second one — rests on.

    Nothing reached it before. Mutating the selector's `>=` to `>` left the whole suite green, and
    an exhaustive sweep of every `(b, c)` at n ∈ {10, 20, 30, 40} confirms why: at
    `LEVEL_CI95_LO`/`LEVEL_CI95_HI` there is **no** tie, so the caller this module actually has
    cannot exercise the operator. It is not an equivalent mutant, though — it is one the shipped
    call sites happen not to reach, and `levels` is advertised as the caller's. The three rows
    cover the operator's whole neighbourhood: on the boundary (where the two definitions split),
    below it, above it, and `Fraction(1)`, which under `>` falls off the end of the atom loop and
    raises `IndexError` instead of returning the largest atom.
    """
    assert exact_paired_quantiles((0, 1, 1, 0), levels=(lo_level, hi_level)) == expected


def test_the_first_published_envelope_anchor_is_unmoved_by_the_closed_form() -> None:
    """`-ml` v1.11 §3.4 Rule 4 acceptance 3, first anchor, and §3.2e verdict 1's own string.

    `(0, 6, 0, 34)` at DEFF 1.00 renders `[3.2, 29.1] pp` — MOVER-D's own interval. The note
    checks it because it is the one string a reader would notice moving, and the closed form does
    not move it: here the exact arm is `[5.0, 27.5]` and MOVER-D binds both bounds.
    """
    mover, exact = envelope_arms((0, 6, 0, 34), design_effect=1.0)
    env = conservative_envelope((0, 6, 0, 34), design_effect=1.0)
    assert (round(exact[0] * 100, 1), round(exact[1] * 100, 1)) == (5.0, 27.5)
    assert env == mover
    assert (round(env[0] * 100, 1), round(env[1] * 100, 1)) == (3.2, 29.1)


@pytest.mark.parametrize("deff", [1.0, 1.2, 2.0])
def test_neither_printed_bound_is_ever_tighter_than_either_arm(deff) -> None:
    """`-ml` v1.11 §3.4 Rule 4 acceptance 4 — the conservatism property **asserted**, not
    asserted about.

    It is the property whose whole-interval reading is false, so this is what stops a future
    implementer taking *"the wider of"* to mean "whichever interval is wider". Exhaustive over
    every table at n=12 — 455 of them, the tool-caller pack's own n — and over a stride through
    n=40, where the exhaustive sweep would cost 12 341 enumerations per design effect.

    **The comparison moves to the *clamped* arms** (`-ml` §3.4 Rule 4a, §4 S1e Table H).
    `envelope_arms` now returns its arms **unclamped**, so an arm that itself escapes the support
    (`-1.0 <= -1.5` is False) would fail this test against the raw arm even though the printed
    interval is still never tighter than the support-clamped one — which is Rule 4's own
    conservatism property, restated rather than weakened: the envelope is never tighter than the
    *clamped* MOVER-D or exact-bootstrap arm.
    """
    tables = [(a, b, c, 12 - a - b - c)
              for a in range(13) for b in range(13 - a) for c in range(13 - a - b)]
    tables += [(a, b, c, 40 - a - b - c)
               for a in range(0, 41, 7) for b in range(0, 41 - a, 7)
               for c in range(0, 41 - a - b, 7)]
    for table in tables:
        mover, exact = envelope_arms(table, design_effect=deff)
        lo, hi = conservative_envelope(table, design_effect=deff)
        assert lo <= max(SUPPORT_DIFF_PROPORTIONS[0], mover[0]), table
        assert hi >= min(SUPPORT_DIFF_PROPORTIONS[1], mover[1]), table
        assert lo <= max(SUPPORT_DIFF_PROPORTIONS[0], exact[0]), table
        assert hi >= min(SUPPORT_DIFF_PROPORTIONS[1], exact[1]), table


# --- `-ml` §3.4 Rule 4a: the support clamp moves off the arms and onto the printed interval -------
# The ten assertions below are the note's own (§4 S1e Table H); values, tolerances and witnesses
# are not re-derived here. The two witness tables are `(5, 0, 7, 0)` (`P8-1`'s own) and
# `(0, 0, 38, 2)` (the separating case).


def test_the_envelope_arms_are_not_clamped_to_the_support() -> None:
    """`-ml` §3.4 Rule 4a assertion 1 — kills a reinstated `clamp=(-1.0, 1.0)` inside
    `envelope_arms`, the mutation this whole ruling is about.
    """
    mover, exact = envelope_arms((5, 0, 7, 0), design_effect=4.0)
    assert mover[0] < -1.0
    assert exact[0] < -1.0


def test_the_printed_interval_is_unchanged_by_where_the_clamp_lives() -> None:
    """`-ml` §3.4 Rule 4a assertion 2 — kills dropping the clamp from the composer (the note's
    rejected alternative 3), and is the assertion that makes "the number is unchanged" evidence
    rather than a claim.
    """
    assert conservative_envelope((5, 0, 7, 0), design_effect=4.0) == (
        -1.0, 0.13334065646719284,
    )
    assert conservative_envelope((0, 0, 38, 2), design_effect=1.5) == (
        -1.0, -0.7728921326614777,
    )


@pytest.mark.parametrize(
    "deff, expected",
    [(4.0, ("support bound", "MOVER-D")), (1.0, ("exact paired bootstrap", "MOVER-D"))],
    ids=["clamp-binds", "clamp-does-not-bind"],
)
def test_bound_by_is_about_the_clamp_not_the_table(deff, expected) -> None:
    """`-ml` §3.4 Rule 4a assertions 3 and 7, deliberately adjacent — the *same* table,
    `(5, 0, 7, 0)`, one design effect apart.

    At DEFF 4.0 (assertion 3) `P8-1` asks only that `bound_by[0]` stop being `"MOVER-D"`; it
    must **not** become `"exact paired bootstrap"` either, because the composed unclamped lower
    bound is itself outside the support — neither arm produced the printed bound. At DEFF 1.0
    (assertion 7), the same table with no clamp binding, the token reverts to naming the arm
    that actually produced the bound: the token is about the clamp, not about the table.
    """
    v = verdict(_outcomes(5, 0, 7, 0), resolving=_rp(12, deff=deff, basis="measured"),
                metric_name="m", family=["m"])
    assert v.bound_by == expected


def test_the_cell_p8_1s_suggested_fix_gets_wrong() -> None:
    """`-ml` §3.4 Rule 4a assertion 4 — the separating case, where the false sentence sits
    beside a *positive* verdict rather than a withheld one.

    `(0, 0, 38, 2)` at n=40, DEFF 1.5: unclamped MOVER-D is inside the support and the
    unclamped exact paired bootstrap is outside it, so `P8-1`'s suggested fix — attribute from
    the unclamped arms — would print `"exact paired bootstrap"`, which is still false: the exact
    arm produced `-1.0112`, not the printed `-1.0`. Only the third token removes the error.
    """
    v = verdict(_outcomes(0, 0, 38, 2), resolving=_rp(40, deff=1.5, basis="measured"),
                metric_name="m", family=["m"])
    assert v.bound_by[0] == "support bound"
    assert v.distinguishable is True
    assert v.ci[0] == -1.0


def test_the_support_comparison_is_strict() -> None:
    """`-ml` §3.4 Rule 4a assertion 5 — kills `<=` substituted for `<` in the support test.

    `(0, 0, 12, 0)` at DEFF 1.0: both arms return exactly `-1.0` with no widening applied at
    all, so the bound sits *at* the support without the clamp having moved anything — an arm's
    bound, not the support's.
    """
    v = verdict(_outcomes(0, 0, 12, 0), resolving=_rp(12, deff=1.0, basis="measured"),
                metric_name="m", family=["m"])
    assert v.ci[0] == -1.0
    assert v.bound_by == ("MOVER-D", "MOVER-D")


def test_the_tie_break_stays_pinned_at_a_genuine_unclamped_tie() -> None:
    """`-ml` §3.4 Rule 4a assertion 6 — kills Pass 8's surviving mutation 6 (`<=,>=` -> `<,>`).

    `(0, 12, 0, 0)` at DEFF 1.0: the upper bound is a genuine unclamped tie, both arms
    returning exactly `1.0`, so naming either is a true sentence and no fourth token is owed.
    """
    v = verdict(_outcomes(0, 12, 0, 0), resolving=_rp(12, deff=1.0, basis="measured"),
                metric_name="m", family=["m"])
    assert v.bound_by == ("MOVER-D", "MOVER-D")


@pytest.mark.parametrize("deff", [1.0, 1.5, 4.0])
def test_composing_then_clamping_matches_clamping_then_composing(deff) -> None:
    """`-ml` §3.4 Rule 4a assertion 8 — the commutation property, asserted rather than
    asserted-about; the shape of Rule 4's acceptance item 4. Exhaustive over every table at
    n=12 — 455 of them — and what stops a future reader "restoring" the arm clamp in the belief
    that it changes the printed number.
    """
    lo_support, hi_support = SUPPORT_DIFF_PROPORTIONS
    for a in range(13):
        for b in range(13 - a):
            for c in range(13 - a - b):
                d = 12 - a - b - c
                mover, exact = envelope_arms((a, b, c, d), design_effect=deff)
                composed_then_clamped = (
                    max(lo_support, min(mover[0], exact[0])),
                    min(hi_support, max(mover[1], exact[1])),
                )
                clamped_then_composed = (
                    min(max(lo_support, mover[0]), max(lo_support, exact[0])),
                    max(min(hi_support, mover[1]), min(hi_support, exact[1])),
                )
                assert composed_then_clamped == clamped_then_composed, (a, b, c, d)


@pytest.mark.parametrize("deff", [1.5, 4.0])
def test_the_clamp_never_changes_a_verdict(deff) -> None:
    """`-ml` §3.4 Rule 4a assertion 9 — the assertion that catches a support that is **not**
    the parameter space: a clamp inside the data's own range would change verdicts, and nothing
    else in the suite would notice. Exhaustive over every table at n=12.
    """
    for a in range(13):
        for b in range(13 - a):
            for c in range(13 - a - b):
                d = 12 - a - b - c
                v = verdict(_outcomes(a, b, c, d), resolving=_rp(12, deff=deff, basis="measured"),
                            metric_name="m", family=["m"])
                mover, exact = envelope_arms((a, b, c, d), design_effect=deff)
                u_lo, u_hi = min(mover[0], exact[0]), max(mover[1], exact[1])
                unclamped_excludes_zero = u_lo > 0 or u_hi < 0
                clamped_excludes_zero = v.ci[0] > 0 or v.ci[1] < 0
                assert unclamped_excludes_zero == clamped_excludes_zero, (a, b, c, d)


def test_the_verdict_records_which_arm_bound_each_printed_bound() -> None:
    """`-ml` v1.11 §3.4 Rule 4 — the audit that replaces the retired seed parenthetical.

    `(4, 5, 3, 0)` is the separating table: MOVER-D binds the lower bound and the exact paired
    bootstrap the upper, so a `bound_by` hard-coded to either name is wrong here. On the
    `mcnemar-exact` path one instrument produced the whole interval and there is nothing to
    attribute, so the field is `None` rather than a pair naming MOVER-D twice.

    **The `None` is an iff, and this pins it** (review §2.1, folded into P8-2). `bound_by` is a
    discriminated union over `decided_by`, not "a field that is `None` until it is not" — the
    shape `-ml` §3.4's note refuses. Nothing held the two fields together, and `_decided_by_line`
    transcribes the discriminator a second time by branching on `bound_by` where the field that
    names the branch is `decided_by`: the two can only disagree silently, and the renderer would
    follow the wrong one. Asserted on both constructed verdicts, so it is the invariant that is
    pinned rather than one side of it.
    """
    v = verdict(_outcomes(4, 5, 3, 0), resolving=_rp(12, deff=1.0, basis="assumed"),
                metric_name="m", family=["m"])
    assert v.decided_by == "conservative-envelope"
    assert v.bound_by == ("MOVER-D", "exact paired bootstrap")

    exact_path = verdict(_outcomes(34, 6, 0, 0), resolving=_rp(40), metric_name="m", family=["m"])
    assert exact_path.decided_by == "mcnemar-exact"
    assert exact_path.bound_by is None

    for outcome in (v, exact_path):
        assert (outcome.bound_by is None) == (outcome.decided_by == "mcnemar-exact")


def test_the_envelope_still_responds_to_a_declared_design_effect() -> None:
    """Rule 4's third property — the envelope must not flatten the widening B-ML-1 installed.

    Both arms are scaled about the same point estimate by the same `sqrt(DEFF)`, so the envelope
    of the two is scaled with them.
    """
    at_one = conservative_envelope((34, 6, 0, 0), design_effect=1.0)
    at_four = conservative_envelope((34, 6, 0, 0), design_effect=4.0)
    point = 6 / 40
    assert at_four[0] < at_one[0] and at_four[1] > at_one[1]
    assert at_four[0] == pytest.approx(point - (point - at_one[0]) * 2.0)
    assert at_four[1] == pytest.approx(point + (at_one[1] - point) * 2.0)


@pytest.mark.parametrize("table", [(34, 6, 0, 0), (4, 5, 3, 0), (1, 25, 12, 2)])
def test_both_arms_are_widened_about_the_same_point_by_the_same_factor(table) -> None:
    """`-ml` §3.4 Rule 4 — *"half-widths scaled about the same point estimate the same way"*.

    The envelope-level widening test cannot see this: it is written on `(34, 6, 0, 0)`, where
    MOVER-D binds **both** bounds, so an exact arm that is never widened at all is invisible
    there — measured, that mutation passes the whole suite. `(4, 5, 3, 0)` is the table where the
    exact arm binds the upper bound, so the two arms are asserted separately here and each one's
    `sqrt(DEFF)` is checked against its own unwidened self.
    """
    a, b, c, d = table
    point = (b - c) / (a + b + c + d)
    at_one = envelope_arms(table, design_effect=1.0)
    at_four = envelope_arms(table, design_effect=4.0)
    for base, widened in zip(at_one, at_four, strict=True):
        assert widened[0] == pytest.approx(max(-1.0, point - (point - base[0]) * 2.0))
        assert widened[1] == pytest.approx(min(1.0, point + (base[1] - point) * 2.0))


#: Rule 4's precondition-4 **rejection domain**, partitioned by predicate-failure mode rather than
#: listed: two ordinary sub-1 values, one boundary-adjacent (`0.999999`, which a `<`/`<=` slip
#: admits), zero (the division hazard), negative (the `sqrt` domain hazard) and `nan` (the
#: predicate hazard — `< 1.0` is `False` for it). `-inf` is deliberately absent: `not -inf >= 1.0`
#: is `True`, so it is behaviourally the `-1.0` row.
#:
#: **One home, because three copies is one copy and two silent gaps** (review N5, plan §3.9). Every
#: surface carrying precondition 4 sweeps this same list, so adding a seventh failure class reaches
#: all of them at once; with the literal written out three times, missing one left that surface
#: quietly unswept while its sweep still passed. The accepting side of the predicate is not here —
#: it is `test_no_design_effect_ever_yields_a_bound_that_is_not_a_number`, which is where N4 was.
_SUB_ONE_DESIGN_EFFECTS = [0.5, 0.25, 0.999999, 0.0, -1.0, float("nan")]


@pytest.mark.parametrize("fn", [conservative_envelope, envelope_arms])
@pytest.mark.parametrize("deff", _SUB_ONE_DESIGN_EFFECTS)
def test_the_envelope_refuses_a_design_effect_below_one(fn, deff) -> None:
    """Review P8-3 — Rule 4's **precondition 4** on the public envelope surface.

    The refusal shipped at `c19f875` and retired by accident: it lived inside
    `paired_cluster_bootstrap`, the call v1.11's closed form removed, while Table D retires only
    the `n != len(diffs)` guard. Nothing that runs today is wrong — `verdict()` still guards its
    own entry — but both of these are public, `envelope_arms` is new, and what gets through is not
    an exception but a **narrower** interval: at `(34, 6, 0, 0)`, DEFF 0.5 returned
    `[6.6, 25.0] pp` against `[3.2, 29.1]` at 1.00, anti-conservative in the direction that prints.

    Parametrized over the domain rather than over one example, because a guard is only as good as
    its predicate: `nan` is here because `< 1.0` is False for it, so the natural spelling admits a
    NaN design effect, and `math.sqrt(nan)` then clamps **both** arms to the full `(-1, 1)`
    support — a maximally wide interval conjured out of a missing number. `0.999999` is here
    because a `<=`/`<` slip would let it through.
    """
    with pytest.raises(ValueError, match="precondition 4"):
        fn((34, 6, 0, 0), design_effect=deff)


@pytest.mark.parametrize("deff", _SUB_ONE_DESIGN_EFFECTS)
def test_the_two_envelope_refusals_name_which_layer_raised(deff) -> None:
    """Reviews P8-3 and N1 — the ordering half of `test_verdict_refuses_a_design_effect_below_one`.

    Restoring `envelope_arms`' refusal restores a **second** raise on the same precondition, which
    is what that test's retired half existed to order against: `verdict()` must refuse before an
    instrument is selected, not get one layer down and raise the same sentence from there
    (review P3-11). The retired device was an omitted seed and there is no seed any more — but the
    two messages were already distinguishable, so the ordering re-pins directly on them.

    **Parametrized over the domain, because a default argument is not a fixture** (review N1). It
    shipped as `deff: float = 0.5` — a single un-parametrized value, twelve lines below a sibling
    already swept over the same six for exactly this reason — and the ordering property was
    **false at `nan`**: `verdict()`'s own guard spelled `< 1.0`, which is `False` for a NaN, so the
    value fell through and `envelope_arms` raised its message from one layer down. Caught, but by
    the wrong layer, which is the precise defect P3-11 installed this check to prevent. The
    `nan` row fails on the shipped predicate; the other five pass, which is why it needed the sweep
    rather than a second example.
    """
    below = dataclasses.replace(_rp(40), design_effect=deff, n_effective=80.0)
    with pytest.raises(ValueError) as from_verdict:
        verdict(_outcomes(34, 6, 0, 0), resolving=below, metric_name="m", family=["m"])
    with pytest.raises(ValueError) as from_arms:
        envelope_arms((34, 6, 0, 0), design_effect=deff)
    assert str(from_verdict.value).startswith("verdict() precondition 4:")
    assert not str(from_arms.value).startswith("verdict()")
    assert "precondition 4" in str(from_arms.value)


@pytest.mark.parametrize("deff", [1.0, 1.2, 2.0, 4.0])
def test_the_two_routes_to_the_envelope_compose_the_arms_identically(deff) -> None:
    """Review P8-5 — one composition, asserted from both of its callers.

    `conservative_envelope` and `verdict()` both need the composed pair and each spelled the
    `min`/`max` out for itself. Both spellings were independently pinned, so this was never a live
    bug — what was wrong is that two copies of a formula is one copy and one bug (plan §3.9), the
    same rule that retired the two private percentiles, and that `envelope_arms`' docstring
    asserted *"neither recomputes the other's arithmetic"* while `verdict()` did exactly that.
    `_compose` is now the one home; this is the assertion that catches a second one growing back,
    because a divergent copy shows up here as two different intervals over the same table.

    Swept over the tables where the arms disagree about which is conservative, not only
    `(34, 6, 0, 0)` where MOVER-D binds both bounds and a broken composition is invisible.
    """
    tables = [(34, 6, 0, 0), (4, 5, 3, 0), (1, 25, 12, 2), (2, 19, 7, 12), (0, 6, 0, 34)]
    for table in tables:
        a, b, c, d = table
        n = a + b + c + d
        v = verdict(_outcomes(a, b, c, d), resolving=_rp(n, deff=deff, basis="assumed"),
                    metric_name="m", family=["m"])
        assert v.decided_by == "conservative-envelope", table
        assert v.ci == conservative_envelope(table, design_effect=deff), table


@pytest.mark.parametrize(
    "call",
    [
        lambda: envelope_arms((0, 0, 0, 0), design_effect=1.0),
        lambda: conservative_envelope((0, 0, 0, 0), design_effect=1.0),
        lambda: exact_paired_quantiles((0, 0, 0, 0), levels=(LEVEL_CI95_LO, LEVEL_CI95_HI)),
    ],
    ids=["envelope_arms", "conservative_envelope", "exact_paired_quantiles"],
)
def test_an_empty_paired_table_is_refused_by_every_function_that_takes_one(call) -> None:
    """Pass 8's unnumbered nit — the `n <= 0` refusal is written in two places and no test reached
    either, so `grep -rn 'describes no rows' tests/` returned nothing.

    It is the surviving half of the intent behind the retired
    `…refuses_a_table_that_does_not_describe_its_rows`, whose *own* guard (`n != len(diffs)`) was
    correctly retired as unrepresentable once `diffs` went away. This one is still representable:
    the table is the caller's, and a zero table divides by `n` two lines later.
    """
    with pytest.raises(ValueError, match="describes no rows"):
        call()


#: `-ml` §3.2d's continuous entry point, reduced to the two arguments N4 is about. `B` is small
#: because none of these calls is meant to reach the resample.
def _pcb(diffs, deff, *, clamp=(-1.0, 1.0)):
    return paired_cluster_bootstrap(
        diffs, design_effect=deff, B=20, seed=1, clamp=clamp,
        levels=(LEVEL_CI95_LO, LEVEL_CI95_HI),
    )


def _verdict_at(deff):
    below = dataclasses.replace(_rp(40), design_effect=deff, n_effective=1.0)
    return verdict(_outcomes(34, 6, 0, 0), resolving=below, metric_name="m", family=["m"])


#: Every public surface that widens. `_widen` is where all three converge, so one guard there
#: closes the lot — these are the routes a caller actually has to it (review N4).
_WIDENING_SURFACES = {
    "envelope_arms": lambda deff: envelope_arms((4, 5, 3, 0), design_effect=deff),
    "conservative_envelope": lambda deff: conservative_envelope((4, 5, 3, 0), design_effect=deff),
    "paired_cluster_bootstrap": lambda deff: _pcb([1.0, 0.0, -1.0, 1.0], deff),
    "verdict": _verdict_at,
}


@pytest.mark.parametrize("call", _WIDENING_SURFACES.values(), ids=list(_WIDENING_SURFACES))
def test_a_non_finite_design_effect_is_refused_by_every_widening_surface(call) -> None:
    """Review N4 — the **accepting** side of `>= 1.0`, which no refusal sweep could ever reach.

    `not inf >= 1.0` is `False`, so `+inf` passes all four of Rule 4's precondition-4 guards. Then
    `sqrt(inf)` is `inf`, `_widen` returns `(-inf, +inf)`, and the clamp's `max(-1.0, -inf)` /
    `min(1.0, inf)` return the support bounds — so an unbounded design effect printed as
    `[-100.0, 100.0] pp` and `verdict()` attributed it to a named instrument, returning
    `bound_by = ('MOVER-D', 'MOVER-D')` on a full-support interval. Measured on all four surfaces
    before the guard existed.

    The four precondition-4 guards cannot close this and should not try: `>= 1.0` is the rule the
    note states, and `inf` satisfies it. What is violated is not Rule 4's bound but the premise
    every printed interval rests on — that its bounds are numbers.
    """
    with pytest.raises(ValueError, match="non-finite"):
        call(float("inf"))


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), float("-inf")])
@pytest.mark.parametrize("clamp", [(-1.0, 1.0), None], ids=["clamped", "unclamped"])
def test_a_non_finite_difference_is_refused_rather_than_clamped_into_the_support(
    bad, clamp
) -> None:
    """Review N4 — the same defect entering through the **data**, which has no guard at all.

    `paired_cluster_bootstrap` reads `diffs` from real model output at S2/S3 and checked nothing
    about it. One `nan` among them made every resample mean `nan`, and the clamp returned
    `(-1.0, 1.0)`. **Both clamp settings are swept deliberately**: unclamped it returned
    `(nan, nan)`, which is visibly wrong, and clamped it returned the widest honest-looking
    interval in the package. That contrast is what identifies the clamp as the launderer, and it
    is why the guard sits before the clamp rather than after it — an unclamped `nan` is still not
    an interval, it is just an obvious one.
    """
    with pytest.raises(ValueError, match="non-finite"):
        _pcb([bad, 1.0, 0.0, -1.0], 1.0, clamp=clamp)


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), float("-inf")])
def test_the_bare_paired_bootstrap_refuses_a_non_finite_difference(bad) -> None:
    """Review N4, the path `_widen`'s guard cannot see — and it was the worst-looking of them.

    `paired_bootstrap` is public, is `-ml` §3.2d's own quantile surface, and does **not** go
    through `_widen`, so the result guard below does not protect it. It returned `(-0.6, nan)` on
    a NaN-bearing input: not a pair of `nan`s but a **plausible lower bound beside a `nan` upper**,
    which is the shape most likely to be read as a real interval with a rendering glitch. The data
    precondition belongs on the function that reads the data, where it can also name itself.
    """
    with pytest.raises(ValueError, match="non-finite"):
        paired_bootstrap([bad, 1.0, 0.0, -1.0], B=20, seed=1,
                         levels=(LEVEL_CI95_LO, LEVEL_CI95_HI))


@pytest.mark.parametrize("call", _WIDENING_SURFACES.values(), ids=list(_WIDENING_SURFACES))
def test_no_design_effect_ever_yields_a_bound_that_is_not_a_number(call) -> None:
    """Review N4 / Pass 10 §3 — the invariant, closed under the predicate rather than enumerated.

    Both design-effect sweeps in this file look only at the **rejection** side, and N4 was hiding
    on the accepting side, where no list of refused values could reach it. This asserts the
    property that actually matters and spans both sides: for *any* design effect, a surface either
    refuses it or returns bounds that are numbers. Nothing in between — and "in between" is
    exactly where a laundered `(-1.0, 1.0)` sat, accepted and not a number.

    The domain deliberately mixes the accepted, the refused and the specials, so a future guard
    that changes which side a value falls on cannot silently move it into the gap.
    """
    domain = [1.0, 1.0000001, 1.2, 2.0, 4.0, 7.0, 1e6, 1e300,
              0.5, 0.0, -1.0, 0.999999,
              float("inf"), float("-inf"), float("nan")]
    for deff in domain:
        try:
            result = call(deff)
        except ValueError:
            continue                      # refused is always an acceptable answer
        bounds = result.ci if hasattr(result, "ci") else result
        flat = [b for pair in bounds for b in pair] if isinstance(bounds[0], tuple) else bounds
        assert all(math.isfinite(b) for b in flat), (deff, result)


def test_the_envelope_takes_no_diffs_no_b_and_no_seed() -> None:
    """§4 S1e Table D — the `n != len(diffs)` guard retires by being made unrepresentable.

    The exact bootstrap arm is a function of `(b, c, n)` and MOVER-D of `(a, b, c, d)`, so there
    is no second argument left to disagree with the first. Asserting the *absence* of the three
    parameters is the check: a guard that has been deleted while its argument stayed would look
    identical from the outside until the day two inconsistent inputs arrive.
    """
    params = inspect.signature(conservative_envelope).parameters
    assert set(params) == {"table", "design_effect"}
    assert params["design_effect"].kind is inspect.Parameter.KEYWORD_ONLY


def test_the_envelope_is_deterministic_under_row_permutation() -> None:
    """`-ml` v1.11 Rule 4 acceptance 1 — the property is structural, and asserted anyway.

    It is the test that would have **failed before** this change rather than one that describes
    the fix: the shipped resample drew an *index*, so a permutation of the same multiset re-mapped
    a fixed seed's index sequence onto different values, and at `(1, 25, 12, 2)` DEFF 1.2 the
    verdict itself moved on 85/65 of 150 permutations at one fixed seed. Row order is result-file
    iteration order, not a pack author's choice, so `sampling.seed` never made it reproducible.
    """
    import random as _random

    for table, deff in (((1, 25, 12, 2), 1.2), ((2, 19, 7, 12), 1.5)):
        first = conservative_envelope(table, design_effect=deff)
        rng = _random.Random(11)
        for _ in range(20):
            rows = [1] * table[1] + [-1] * table[2] + [0] * (table[0] + table[3])
            rng.shuffle(rows)
            assert conservative_envelope(table, design_effect=deff) == first


def test_the_clustered_interval_is_not_narrower_than_the_mover_d_it_replaces() -> None:
    """B-ML-1's second consequence: 22.50 pp wide against MOVER-D's 25.90 pp, as delivered.

    The branch exists *because* McNemar is anti-conservative under clustering, so substituting
    something less conservative than McNemar's own effect-size interval inverts its purpose.
    """
    lo, hi = mover_d_interval(34, 6, 0, 0)
    mover_width = hi - lo
    for deff in (2.0, 4.0, 7.0):
        v = verdict(
            _outcomes(34, 6, 0, 0), resolving=_rp(40, deff=deff, basis="measured"),
            metric_name="m", family=["m"],
        )
        assert (v.ci[1] - v.ci[0]) > mover_width


def test_paired_cluster_bootstrap_scales_the_half_widths_by_sqrt_deff() -> None:
    """`-ml` §3.4 Rule 5: the Kish design effect is the variance ratio, so `sqrt(DEFF)` is exactly
    the quantity that converts it to a half-width."""
    diffs = [1.0] * 6 + [0.0] * 34
    # The unwidened baseline must be taken at the SAME levels as the widened interval below, or
    # the comparison is between two different quantiles rather than between two widths.
    base_lo, base_hi = paired_bootstrap(
        diffs, B=2000, seed=7, levels=(LEVEL_CI95_LO, LEVEL_CI95_HI)
    )
    point = sum(diffs) / len(diffs)
    lo, hi = paired_cluster_bootstrap(
        diffs, design_effect=4.0, B=2000, seed=7,
        clamp=(-1.0, 1.0), levels=(LEVEL_CI95_LO, LEVEL_CI95_HI),
    )
    assert lo == pytest.approx(point - (point - base_lo) * 2.0)
    assert hi == pytest.approx(point + (base_hi - point) * 2.0)


def test_the_clustered_interval_leaves_an_unbounded_metrics_upper_bound_unclamped() -> None:
    """§4 S1e Table E / `-ml` §3.4 Rule 4's condition — `[-1, 1]` is false for `sep_z`.

    `_widen` clamped both bounds to `[-1.0, 1.0]`: correct for the difference of proportions the
    envelope was written for, and wrong for a difference of **z-scores**, which is not bounded by
    1 (`-ml` §5.2). This is written at `paired_cluster_bootstrap` and not at `_widen` because
    `_widen` is private and the defect is one a *caller* reaches: §3.8.1 wires the exploratory
    `sep_z` comparison through exactly this entry point, with `clamp=None`.

    It reproduces the **defect** rather than the fix. The clamped call below is the shipped
    behaviour on these same inputs, and it prints an upper bound of 1.0 beside a point estimate of
    1.48 — the point estimate outside its own interval, which is this project's signature defect
    shape: a true decision (the lower bound still excludes zero) beside a false number.
    """
    diffs = [1.9, 0.4, 2.6, 1.1, -0.3, 2.2, 0.8, 3.1, 1.4, 0.2,
             2.9, 1.6, -0.7, 2.4, 0.9, 1.8, 3.4, 0.5, 2.1, 1.3]
    point = sum(diffs) / len(diffs)
    assert point > 1.0
    kw = dict(design_effect=2.0, B=10_000, seed=20260907,
              levels=(LEVEL_CI95_LO, LEVEL_CI95_HI))

    lo, hi = paired_cluster_bootstrap(diffs, clamp=None, **kw)
    assert hi > 1.0
    assert lo < point < hi

    clamped_lo, clamped_hi = paired_cluster_bootstrap(diffs, clamp=(-1.0, 1.0), **kw)
    assert clamped_hi == 1.0
    assert clamped_hi < point                      # the point estimate outside its own interval
    assert clamped_lo == lo                        # and the verdict-bearing bound is untouched

    # **Both components of `clamp` are used, and neither is a literal.** This is what stands in
    # place of §4 S1e Table E's two residuals for a half-application written in *this* spelling
    # (§7 rule 5(b)'s last option): those residuals match the shipped text `max(-1.0, point …)` /
    # `min(1.0, point …)`, so they go to zero on any faithful edit and cannot then distinguish a
    # `clamp[1]` left as `1.0`. A clamp whose bounds are neither -1 nor 1 can: with the arbitrary
    # `(0.9, 1.5)` both bounds bind, and either literal surviving prints a different number here.
    assert paired_cluster_bootstrap(diffs, clamp=(0.9, 1.5), **kw) == (0.9, 1.5)


def test_the_clustered_intervals_clamp_is_keyword_only_with_no_default() -> None:
    """§4 S1e Table E — required with no default on both the entry point and `_widen`.

    A default of `(-1.0, 1.0)` is right for proportions and wrong for z-scores, and it fails
    **silently, in the direction that prints**. Requiring it makes wiring `sep_z` a decision the
    call site states rather than one it inherits.
    """
    for fn in (paired_cluster_bootstrap, _widen):
        params = inspect.signature(fn).parameters
        assert params["clamp"].kind is inspect.Parameter.KEYWORD_ONLY
        assert params["clamp"].default is inspect.Parameter.empty


def test_the_bootstrap_levels_carry_the_familys_correction_and_move_both_bounds_outward() -> None:
    """§4 S1e Table G / `-ml` §3.3 — an all-continuous `k > 1` family takes its Bonferroni
    correction **in the interval**, because it has nowhere else to put it.

    The levels are computed from the note's rule here and never transcribed: `alpha/(2k)` and its
    complement, with the conversion `Fraction(str(alpha_family))` that `-ml` §11.2.2 fixes — a
    bare `Fraction(alpha_family)` is the double's exact value and fails this equality at the level
    rather than three functions later at a bound nobody can hand-check (§11.10(2b)).

    **Two assertions and never one about the width** (`-ml` §11.9 item 6(c), plan-gate P7-2). A
    width assertion passes on the half-applied edit that wires `levels[0]` into the lower quantile
    and leaves the upper one on the fixed `LEVEL_CI95_HI`: that interval is genuinely wider, while
    its upper bound takes no family correction at all — and the upper bound is the printing
    direction. Both strict inequalities were checked against this fixed `diffs`, `B` and seed
    before the test was written, so they hold by construction rather than in hope.
    """
    k = 2
    alpha = Fraction(str(ALPHA_FAMILY))
    levels = (alpha / (2 * k), 1 - alpha / (2 * k))
    assert levels == (Fraction(1, 80), Fraction(79, 80))

    diffs = [0.31, -0.12, 0.44, 0.07, -0.28, 0.19, 0.53, -0.05, 0.22, 0.38,
             -0.41, 0.16, 0.09, 0.27, -0.33, 0.48, 0.02, 0.35, -0.17, 0.11]
    at_k1 = paired_bootstrap(diffs, B=10_000, seed=20260907,
                             levels=(LEVEL_CI95_LO, LEVEL_CI95_HI))
    at_k2 = paired_bootstrap(diffs, B=10_000, seed=20260907, levels=levels)
    assert at_k2[0] < at_k1[0]
    assert at_k2[1] > at_k1[1]


#: Every estimator in the package that takes a **pair** of levels, reduced to a callable with
#: only that pair left to vary (review P8-6). `paired_bootstrap`'s transposed-pair guard was
#: tested and `exact_paired_quantiles`' identical twin was not — deleting the latter's six lines
#: outright left the whole suite green — so the test parametrizes over the rule's callables
#: instead of naming one of them, and a third estimator has to opt out rather than be forgotten.
_LEVEL_PAIR_CALLERS = {
    "paired_bootstrap": lambda levels: paired_bootstrap(
        [1.0, 0.0, -1.0], B=100, seed=1, levels=levels
    ),
    "exact_paired_quantiles": lambda levels: exact_paired_quantiles(
        (0, 1, 1, 0), levels=levels
    ),
    "mean_bootstrap_interval": lambda levels: mean_bootstrap_interval(
        [1.0, 0.0, -1.0], B=100, seed=1, levels=levels, support=None
    ),
}

#: The same, for `-ml` §11.2.2's two refusals on a **single** level. `exact_paired_quantiles`
#: carried neither: a `float` reached `.numerator` and died with `AttributeError`, and a level
#: above 1 fell off the end of the atom loop and died with `IndexError` on `bounds[1]` — two
#: accidents where the note publishes two named errors (review P8-6).
_LEVEL_CALLERS = {
    "percentile": lambda level: percentile(range(20), level=level),
    "exact_paired_quantiles": lambda level: exact_paired_quantiles(
        (0, 1, 1, 0), levels=(level, Fraction(1))
    ),
}


@pytest.mark.parametrize("call", _LEVEL_PAIR_CALLERS.values(), ids=list(_LEVEL_PAIR_CALLERS))
def test_every_level_pair_estimator_refuses_a_transposed_pair(call) -> None:
    """`-ml` §11.2.2 / §11.10(10) — the one error that otherwise returns a plausible **inverted**
    interval that no other check sees. Both orderings of the failure: strictly transposed, and
    equal, which returns a degenerate point interval that reads as a real one."""
    with pytest.raises(ValueError, match="ordered lower then upper"):
        call((LEVEL_CI95_HI, LEVEL_CI95_LO))
    with pytest.raises(ValueError, match="ordered lower then upper"):
        call((LEVEL_CI95_LO, LEVEL_CI95_LO))


@pytest.mark.parametrize(
    "fn", [paired_bootstrap, paired_cluster_bootstrap, mean_bootstrap_interval]
)
def test_the_bootstrap_levels_are_keyword_only_with_no_default(fn) -> None:
    """§4 S1e Table G — required with no default, for the reason `designEffect`,
    `BinaryMetric.unit` and `sampling.seed` are: a default that is right at `k = 1` and silently
    wrong above it is the conventional value, and it prints a plausible interval beside a family
    that was never corrected."""
    params = inspect.signature(fn).parameters
    assert params["levels"].kind is inspect.Parameter.KEYWORD_ONLY
    assert params["levels"].default is inspect.Parameter.empty


@pytest.mark.parametrize("deff", _SUB_ONE_DESIGN_EFFECTS)
def test_paired_cluster_bootstrap_refuses_a_design_effect_below_one(deff) -> None:
    """Rule 4's precondition 4 on `-ml` §3.2d's **continuous** entry point (review N2).

    Parametrized over the same domain its envelope sibling carries, and `nan` is the row that was
    failing: `< 1.0` is `False` for a NaN, so a missing design effect reached `_widen`, `sqrt(nan)`
    widened both bounds to `nan`, and the clamp's `max(-1.0, nan)`/`min(1.0, nan)` returned
    **`(-1.0, 1.0)`** — the full support conjured out of a number nobody supplied, printed as a
    real interval. Measured on this exact call before the respelling.

    This surface needs no `dataclasses.replace` bypass to reach: `design_effect` is a bare float
    parameter with no `resolving_power` in the path, and Rule 8's `continuous_verdict()` is
    specified to call it with a value that arrives from a pack manifest.
    """
    with pytest.raises(ValueError, match="precondition 4"):
        paired_cluster_bootstrap(
            [1.0, 0.0], design_effect=deff, B=10, seed=1,
            clamp=(-1.0, 1.0), levels=(LEVEL_CI95_LO, LEVEL_CI95_HI),
        )


def test_the_floor_sentence_names_its_denominator_where_it_differs_from_the_p_beside_it() -> None:
    """m-ML-11 — above DEFF 1 the floor and the McNemar p live on **different denominators**.

    `floor_clause` renders `b_min/n_eff` while the p three lines away is computed over the
    `n_units` raw rows, so the line reads as a flat self-contradiction of the number beside it.
    Measured: at `n_units = 12, DEFF = 2` the floor prints 100.0 pp while `b=11, c=0` is a 91.7 pp
    difference at p = 0.00098; at `n_units = 40, DEFF = 2` it prints 30.0 pp beside `b=6, c=0` at
    p = 0.031. Both are *decided* correctly — Rule 7 demotes them — and both print a p below alpha
    underneath a sentence saying no observed outcome can reach significance.

    Note v1.8 §7.1 publishes the qualifier, conditional on `design_effect > 1.0`. At DEFF 1.00 the
    two denominators coincide, the qualifier is noise, and the template stands unchanged — which
    is why §7.2's rendered line does not move.
    """
    clustered = _rp(40, deff=2.0, basis="measured")
    assert floor_clause(clustered) == (
        "differences below 30.0 pp cannot reach significance at any observed outcome over the 20 "
        "effective items this design supports, at any Holm step (alpha <= 0.05) — the McNemar p "
        "printed beside it is computed over the 40 raw rows, where clustering makes it "
        "anti-conservative, so it can fall below that alpha without lifting the difference above "
        "this floor"
    )
    # ...and at DEFF 1.00 the template is untouched, because the denominators coincide there
    assert floor_clause(_rp(40, deff=1.0, basis="by-construction")) == (
        "differences below 15.0 pp cannot reach significance at any observed outcome, at any Holm "
        "step (alpha <= 0.05)"
    )


def test_the_qualifier_appears_beside_the_p_it_reconciles() -> None:
    """The finding is about two sentences a reader sees together, so the rendered verdict is what
    has to carry it: 30.0 pp of floor, and `p=0.031` three lines away, are only reconcilable if the
    line says which denominator each is on."""
    v = verdict(
        _outcomes(32, 8, 0, 0), resolving=_rp(40, deff=2.0, basis="measured"),
        metric_name="m", family=["m"],
    )
    assert v.floor_demoted is True
    assert (
        "differences below 30.0 pp cannot reach significance at any observed outcome over the 20 "
        "effective items this design supports, at any Holm step (alpha <= 0.05) — the McNemar p "
        "printed beside it is computed over the 40 raw rows, where clustering makes it "
        "anti-conservative, so it can fall below that alpha without lifting the difference above "
        "this floor"
    ) in v.text
    # the p the qualifier reconciles is in the same rendered string, three clauses away
    assert "McNemar's exact test (p=0.008)" in v.text


# --- M-ML-1: no MDD exists when the rejection region is empty -------------------------------------


def test_mdd_refuses_to_invent_a_figure_when_no_effect_size_attains_the_power() -> None:
    """`-ml` §7.1 already has the vocabulary — **unattainable** — it was just not in the code.

    Below `b_min(alpha)` units the McNemar rejection region is empty, power is identically zero at
    every δ, and the bisection converges on its upper bracket. The delivered build returned `1.0`
    and the report rendered *"resolves differences of >=100.0 pp with 80% power"* for a
    configuration whose power is exactly zero. Reachable today: n_units=40, DEFF=7 -> n_eff=5.71.
    """
    from modelbench.stats import _mcnemar_power

    assert _mcnemar_power(5, 1.0, alpha=0.05) == 0.0
    with pytest.raises(UnattainablePower):
        min_detectable_difference(5.71, alpha=0.05)
    with pytest.raises(UnattainablePower):
        min_detectable_difference_exact(5.71, alpha=0.05)
    # and it is genuinely a boundary, not a blanket refusal
    assert min_detectable_difference(6.0, alpha=0.05) > 0


def test_resolving_power_reports_an_absent_mdd_rather_than_a_false_one() -> None:
    rp = resolving_power(
        40, unit_kind="item", design_effect=7.0, basis="measured",
        alpha_family=0.05, alpha_mdd=0.05,
    )
    assert rp.n_effective == pytest.approx(40 / 7)
    assert rp.mdd80 is None
    assert rp.observable_floor > 1.0


# --- B-1 / M-ML-2: Holm-Bonferroni is applied, not merely printed ---------------------------------


def test_holm_steps_are_the_notes_thresholds_by_value() -> None:
    """§3.3 — 'test the smallest at α/k, the next at α/(k−1), …', printed beside each p-value."""
    steps = holm_steps([0.008, 0.031], alpha=0.05)
    assert [s.threshold for s in steps] == [0.025, 0.05]
    assert [s.rank for s in steps] == [0, 1]
    assert [s.rejected for s in steps] == [True, True]
    assert all(s.tested for s in steps)


def test_holm_stops_at_the_first_non_rejection() -> None:
    """M-ML-2's second defect: without the step-down stop the larger threshold is unusable.

    `holm_thresholds([0.30, 0.04])` returned `[0.05, 0.025]`, and a reader applying the printed
    0.05 to p = 0.30 concludes it was rejected. Holm rejects it only if every smaller p already
    cleared its own step, and here p = 0.04 fails at α/2 = 0.025, so nothing is rejected.
    """
    steps = holm_steps([0.30, 0.04], alpha=0.05)
    assert [s.threshold for s in steps] == [0.05, 0.025]
    assert [s.rejected for s in steps] == [False, False]
    assert [s.tested for s in steps] == [False, True]

    # the case the stop actually changes: 0.04 <= its own 0.05 step, but 0.03 failed at 0.025 first
    steps = holm_steps([0.03, 0.04], alpha=0.05)
    assert [s.rejected for s in steps] == [False, False]
    assert [s.tested for s in steps] == [True, False]


def test_holm_steps_returns_one_step_per_family_member_in_the_callers_order() -> None:
    """P2-3 — the ladder is consumed positionally, so its length is part of its contract.

    `holm_steps` ended `return [s for s in steps if s is not None]`, a type narrowing over a
    placeholder list: every index is assigned today, but the filter means a ladder that ever
    returned short would do so **silently**, and `report.py` zipped it un-`strict` against the
    metric tables — dropping a pre-registered verdict metric from the report with no error. The
    list is now built without a filter, so it cannot shorten, and the consumer zips strictly.
    """
    for p_values in ([0.5], [0.008, 0.031], [0.9, 0.01, 0.5, 0.02], [0.04] * 7):
        steps = holm_steps(p_values, alpha=0.05)
        assert len(steps) == len(p_values)
        assert [s.p for s in steps] == list(p_values)  # caller's order, not sorted order
        assert sorted(s.rank for s in steps) == list(range(len(p_values)))


def test_verdict_decides_at_the_holm_step_it_is_given() -> None:
    """B-1 — `alpha_step` was built for exactly this and was passed by nothing.

    b=8, c=1 gives p = 0.0390625: not distinguishable at the plain Bonferroni α/k = 0.025 that
    every metric was decided at, distinguishable at its own Holm step of 0.05. Its 17.5 pp
    difference is above the 15.0 pp floor, so Rule 7 does not demote it — see
    `test_the_unadjusted_floor_does_not_take_back_a_holm_step_down_gain` for the case where the
    two came into conflict, and for which of them v1.6 moved.
    """
    outcomes, rp = _outcomes(31, 8, 1, 0), _rp(40, alpha_mdd=0.025)
    bonferroni = verdict(outcomes, resolving=rp, metric_name="m", family=["m", "other"])
    holm = verdict(
        outcomes, resolving=rp, metric_name="m", family=["m", "other"], alpha_step=0.05
    )
    assert bonferroni.distinguishable is False
    assert holm.distinguishable is True
    assert holm.alpha_used == 0.05


def test_the_unadjusted_floor_does_not_take_back_a_holm_step_down_gain() -> None:
    """M-ML-6's counterfactual, as a verdict rather than as two numbers.

    The delivered build printed the floor at α/k, so a rank-2 member with b=6, c=0 at n=40 cleared
    its 0.05 Holm step (p=0.031) and was then demoted by a 17.5 pp floor — reducing Holm to
    Bonferroni for every difference in `[6/n, 7/n)`, which is *precisely* the band §7.3 already
    prices as the cost of a second verdict metric. The build charged that price twice.

    With the floor at the unadjusted α it is 15.0 pp, the 15.0 pp difference is not below it, and
    the Holm gain survives. The α/k floor is not merely expensive, it is **false**: it says this
    outcome cannot reach significance, and this outcome did.
    """
    rp = _rp(40, alpha_mdd=0.025)
    v = verdict(
        _outcomes(34, 6, 0, 0), resolving=rp, metric_name="m", family=["m", "other"],
        alpha_step=0.05,
    )
    assert mcnemar_exact(6, 0) <= 0.05  # it clears its own Holm step
    assert rp.observable_floor == 6 / 40  # and the floor no longer forbids what just happened
    assert abs(v.diff) == pytest.approx(rp.observable_floor)
    assert v.floor_demoted is False
    assert v.distinguishable is True


def test_a_metric_past_the_holm_stop_is_not_tested_and_says_so() -> None:
    """§3.3 — 'stop at the first non-rejection and mark the remainder not tested'."""
    # b=8, c=1 is p = 0.039 and 17.5 pp, which clears both its Holm step of 0.05 and the 15.0 pp
    # floor — so it *would* be distinguishable, and the stop is the only thing preventing it.
    # Asserting the passthrough `v.holm_tested` on a case that was non-significant anyway left the
    # mutation `significant = raw_significant and not holm_tested` alive.
    outcomes, rp = _outcomes(31, 8, 1, 0), _rp(40, alpha_mdd=0.025)
    tested = verdict(
        outcomes, resolving=rp, metric_name="m", family=["m", "other"], alpha_step=0.05
    )
    assert tested.distinguishable is True

    v = verdict(
        outcomes, resolving=rp, metric_name="m", family=["m", "other"], alpha_step=0.05,
        holm_tested=False,
    )
    assert v.distinguishable is False
    assert v.floor_demoted is False
    assert v.holm_tested is False
    assert "Not tested: Holm–Bonferroni stops at the first non-rejection" in v.text


def test_the_unattainable_clause_quotes_the_mdds_alpha_not_the_floors() -> None:
    """Review P3-6 — `unattainable_clause` quoting `b_min(alpha_family)` instead of
    `b_min(alpha_mdd)` survived all 314 tests: the two differ only at k>1 and nothing asserted the
    figure at k=2.

    This is the note's own §7.1 corner (statistics review Pass 3, Part 1 item 3): at k=2,
    `n_units=13`, `DEFF=2` the rejection region is empty at `alpha_mdd = 0.025`, whose `b_min` is
    **7**, above the 6 floored effective units — while `b_min(alpha_family) = 6` *is* attainable,
    which is precisely why the floor sentence is printed separately and survives. A clause quoting
    6 here contradicts its own "no effect size attains 80% power" in the same sentence.
    """
    rp = resolving_power(
        13, unit_kind="item", design_effect=2.0, basis="measured",
        alpha_family=0.05, alpha_mdd=0.025,
    )
    assert rp.mdd80 is None
    assert b_min(0.05) == 6 and b_min(0.025) == 7  # the divergence the mutant hid
    clause = unattainable_clause(rp, "items")
    assert "b_min=7 net wins any outcome must reach at that alpha" in clause
    assert "alpha=0.025" in clause
    assert "b_min=6" not in clause


# --- P3-11 / n-ML-5: the design-effect guards ---------------------------------------------------


@pytest.mark.parametrize("deff", [0.0, 0.5, 0.999])
def test_resolving_power_refuses_a_design_effect_below_one(deff: float) -> None:
    """Review P3-11 and n-ML-5. Two findings, one guard.

    P3-11: removing `resolving_power`'s check survived the suite, and with it gone a
    `design_effect` of 0 raised a bare `ZeroDivisionError` from `n_units / design_effect` — at the
    one seam S2's runner supplies — instead of the named error.

    n-ML-5: the check was `<= 0`, so `DEFF = 0.5` was accepted although `-ml` §3.4 Rule 2's sketch
    says `>= 1.0` and both `verdict()` and `paired_cluster_bootstrap` enforce it. A design effect
    below 1 *doubles* `n_effective` and shrinks **both** printed bounds — anti-conservative in the
    module whose stated shape is *"the anti-conservative version does not typecheck"* — and the
    refusal arrived a layer later, after the figure had already been computed and could be printed.
    Rule 2's bound belongs at construction.
    """
    with pytest.raises(ValueError, match="design_effect"):
        resolving_power(
            40, unit_kind="item", design_effect=deff, basis="assumed",
            alpha_family=0.05, alpha_mdd=0.05,
        )


def test_resolving_power_accepts_a_design_effect_of_exactly_one() -> None:
    """The boundary from the other side: 1.0 is the no-clustering case and must not be refused."""
    rp = resolving_power(
        40, unit_kind="item", design_effect=1.0, basis="by-construction",
        alpha_family=0.05, alpha_mdd=0.05,
    )
    assert rp.n_effective == 40.0


def test_verdict_refuses_a_design_effect_below_one() -> None:
    """Review P3-11 — Rule 4's **precondition 4**. `-ml` §9 check 2(c) names the other three, all
    of which are tested; removing this one survived the suite.

    **The *ordering* half came back with P8-3, on a new device.** It asserted that every
    precondition is checked *before* an instrument is selected, and its original device was the
    omitted seed: with the check present the design effect was refused, without it the run got as
    far as choosing the bootstrap and complained about the missing seed instead, having already
    accepted an anti-conservative design effect. There is no seed to omit any more — but
    `envelope_arms` now carries the same precondition (review P8-3), so a second raise exists to
    order against again and the trap is reachable once more. The device is the message: this
    `match` is anchored on `verdict()`'s own prefix, not on the bare `precondition 4` that both
    layers share, so a `verdict()` missing this check falls through to `envelope_arms` and **fails
    here** rather than passing on the other layer's sentence. `test_the_two_envelope_refusals_name
    _which_layer_raised` asserts the two are distinguishable in the first place.
    """
    below = dataclasses.replace(_rp(40), design_effect=0.5, n_effective=80.0)
    with pytest.raises(ValueError, match=r"verdict\(\) precondition 4"):
        verdict(_outcomes(34, 6, 0, 0), resolving=below, metric_name="m", family=["m"])


def test_holm_steps_has_no_alpha_default_to_drift_from_alpha_family() -> None:
    """Reviews P3-13 and n-ML-4 — `holm_steps(p_values, *, alpha: float = 0.05)` restated the
    literal that `ALPHA_FAMILY` exists to be the single home of, 830 lines below that constant's
    own docstring: *"One home, because … a second literal `0.05` is how they drift apart"*.

    `report.py` always passes `pack.metrics.alpha_family`, so the default was **unreachable** —
    which is precisely why it would rot unnoticed. Plan §4 S1's surface sketch is at v1.7 the
    no-default form, and this pins the code to it: the parameter is keyword-only and required, so
    the family α has one home and no caller can inherit a stale one by omission.
    """
    params = inspect.signature(holm_steps).parameters
    assert params["alpha"].kind is inspect.Parameter.KEYWORD_ONLY
    assert params["alpha"].default is inspect.Parameter.empty
    with pytest.raises(TypeError):
        holm_steps([0.01, 0.2])  # type: ignore[call-arg]


def test_the_wilson_bounds_are_clamped_to_a_probability() -> None:
    """Review P3-15 — removing `wilson_interval`'s `max(0.0, …)` / `min(1.0, …)` survived the
    suite. The effect is tiny but it is a *rate*: the unclamped bounds leave `[0, 1]` by one or two
    ulps, and a printed `-0.000` or a `1.000` that is not 1 is an instrument reporting an
    impossible probability.

    Both cells were re-derived here rather than quoted: sweeping every `n <= 400`, the unclamped
    upper bound at `s = n` exceeds 1.0 for **73** values of *n*, worst at `n = 16`
    (`1.0000000000000002`), and the unclamped lower bound at `s = 0` goes below 0.0 for **60**,
    worst at `n = 27` (`-6.94e-18`). So neither case is a one-off.
    """
    assert wilson_interval(16, 16)[1] == 1.0
    assert wilson_interval(0, 27)[0] == 0.0
    # ...and the clamp is not flattening an ordinary interval on the way past.
    lo, hi = wilson_interval(34, 40)
    assert 0.0 < lo < hi < 1.0


def test_an_observed_difference_exactly_at_the_mdd_takes_the_above_that_branch() -> None:
    """M-ML-7's comparison is strict (`<`), and the boundary is **reachable** rather than
    theoretical: mutating it to `<=` survived the round's first mutation pass.

    Swept for the equality `|diff| == mdd80` over every `6 <= n <= 120` at k = 1 and k = 2 — the
    MDD is ceilinged to a multiple of 0.001 and `|diff|` is `(b-c)/n`, so most `n` cannot produce
    it. Three cases can, all at k = 2: `n = 90` (mdd 10.0 pp, `|b-c| = 9`), `n = 100` (9.0 pp, 9)
    and `n = 120` (7.5 pp, 9). At exactly the MDD the pack **does** resolve the difference — the
    sentence beside it says *"resolves differences of >= 10.0 pp"* — so *"the observed 10.0 pp is
    below that"* is false, and it is false for the second time in the same sentence.
    """
    rp = _rp(90, alpha_mdd=0.025)
    assert rp.mdd80 == 0.1
    v = verdict(
        _outcomes(28, 21, 12, 29),
        resolving=rp,
        metric_name="m",
        family=["m", "other"],
        alpha_step=0.05,
    )
    assert v.distinguishable is False
    assert abs(v.diff) == rp.mdd80  # the equality the sweep found
    assert "the observed 10.0 pp is at or above that" in v.text
    assert "is below that" not in v.text


def test_the_equality_wording_is_true_at_this_components_own_sample_size() -> None:
    """m-ML-9 — *"is above that"* is false at exact equality, one branch over from M-ML-7.

    The branch is `|diff| < mdd80`, so equality takes the **alternate** wording — the right branch,
    since `mdd_clause` claims the pack resolves differences of **>=** `mdd80` and at equality the
    difference is resolvable. But `mdd80` is ceilinged onto a 0.1 pp grid while an observed
    difference is `(b-c)/n`, so the two coincide whenever the grid and the lattice meet, and note
    v1.8 §3.2e records that as reachable **at this component's own sample sizes** rather than only
    at the n=90/100/120 the earlier sweep found: `n_units = 85`, `k = 2`, `DEFF = 1.9` gives
    `mdd80 = 20.0 pp`, and `|b-c| = 17` over 85 rows is exactly 20.0 pp. That is the guard-judge
    pack's own n. At n=90 the equality is 2.4% of every table that reaches the clause.

    v1.8's fix is **one comparative true across the whole branch**, not a third string to keep in
    step with the other two.
    """
    rp = _rp(85, deff=1.9, basis="measured", alpha_mdd=0.025)
    assert rp.mdd80 == 0.2
    v = verdict(
        _outcomes(44, 29, 12, 0), resolving=rp, metric_name="m", family=["m", "other"],
        alpha_step=0.025,
    )
    assert abs(v.diff) == pytest.approx(0.2) and abs(v.diff) == rp.mdd80
    assert v.distinguishable is False
    assert "the observed 20.0 pp is at or above that" in v.text
    assert "is above that" not in v.text.replace("is at or above that", "")


# --- Rule 8: `continuous_verdict()`, the continuous producer ------------------------------------


def test_continuous_verdict_signature_is_keyword_only_after_diffs() -> None:
    """`-ml` §3.4 Rule 8's signature, verbatim: `diffs` is the only positional-capable parameter,
    every other name is keyword-only."""
    params = inspect.signature(continuous_verdict).parameters
    names = list(params)
    assert names[0] == "diffs"
    assert params["diffs"].kind is inspect.Parameter.POSITIONAL_OR_KEYWORD
    for name in names[1:]:
        assert params[name].kind is inspect.Parameter.KEYWORD_ONLY, name


def test_continuous_verdict_exposes_no_percentile_or_clamp_parameter() -> None:
    """Rule 8's negative parameters: no `resolving`, no `alpha_step`, no percentile levels and no
    `clamp` — both are derived inside from `alpha_family`/`family` and `support`. Adding either
    back as a convenience defeats the rule (`-ml` §3.4 Rule 8, "the four parameters it deliberately
    does not take")."""
    params = inspect.signature(continuous_verdict).parameters
    for forbidden in ("resolving", "alpha_step", "levels", "clamp", "percentile"):
        assert forbidden not in params


def test_continuous_verdict_support_is_required_with_no_default() -> None:
    """`support` is keyword-only and required — its `None` is a stated value, never an absent one
    (`-ml` §3.4 Rule 8, v1.17)."""
    params = inspect.signature(continuous_verdict).parameters
    assert params["support"].kind is inspect.Parameter.KEYWORD_ONLY
    assert params["support"].default is inspect.Parameter.empty


def test_continuous_verdict_refuses_a_metric_not_in_its_family() -> None:
    """`-ml` §3.4 Rule 8 — raises for the same reason `verdict()` does."""
    with pytest.raises(ValueError, match="not in the pre-registered family"):
        continuous_verdict(
            [0.1, -0.2, 0.3],
            metric_name="mrr",
            family=["sep_z"],
            alpha_family=0.05,
            unit_kind="query",
            design_effect=1.0,
            basis="by-construction",
            B=100,
            seed=1,
            support=(0.0, 1.0),
        )


@pytest.mark.parametrize("support", [(1.0, 1.0), (1.0, 0.0), (0.5, -0.5)])
def test_continuous_verdict_refuses_a_degenerate_support(support) -> None:
    """The fifth refusal: `support` with `lo >= hi` raises — a degenerate support derives a clamp
    of `(0, 0)` and would pin every bound to zero silently (`-ml` §3.4 Rule 8)."""
    with pytest.raises(ValueError, match="ordered lower then upper"):
        continuous_verdict(
            [0.1, -0.2, 0.3],
            metric_name="mrr",
            family=["mrr"],
            alpha_family=0.05,
            unit_kind="query",
            design_effect=1.0,
            basis="by-construction",
            B=100,
            seed=1,
            support=support,
        )


def test_continuous_verdict_refuses_a_single_analysis_unit() -> None:
    """Refusal 4 — a one-unit interval is a point, and the string would report a CI of zero width
    as though it were a measurement (`-ml` §3.4 Rule 8)."""
    with pytest.raises(ValueError, match="at least two analysis units"):
        continuous_verdict(
            [0.1],
            metric_name="mrr",
            family=["mrr"],
            alpha_family=0.05,
            unit_kind="query",
            design_effect=1.0,
            basis="by-construction",
            B=100,
            seed=1,
            support=(0.0, 1.0),
        )


def test_continuous_verdict_inherits_the_empty_diffs_refusal() -> None:
    """Refusal 1 — already `paired_bootstrap`'s behaviour and inherited here, not re-implemented
    (`-ml` §3.4 Rule 8)."""
    with pytest.raises(ValueError, match="at least one difference"):
        continuous_verdict(
            [],
            metric_name="mrr",
            family=["mrr"],
            alpha_family=0.05,
            unit_kind="query",
            design_effect=1.0,
            basis="by-construction",
            B=100,
            seed=1,
            support=(0.0, 1.0),
        )


def test_continuous_verdict_inherits_the_non_finite_refusal() -> None:
    """Refusal 2 — a single NaN propagates through the mean and both quantiles and arrives as a
    rendered interval rather than an error; `paired_bootstrap` already refuses it and this path
    reaches the same check (`-ml` §3.4 Rule 8, §3.2d)."""
    with pytest.raises(ValueError, match="finite differences"):
        continuous_verdict(
            [0.1, float("nan"), 0.3],
            metric_name="mrr",
            family=["mrr"],
            alpha_family=0.05,
            unit_kind="query",
            design_effect=1.0,
            basis="measured",
            B=100,
            seed=1,
            support=(0.0, 1.0),
        )


def test_continuous_verdict_inherits_the_design_effect_refusal() -> None:
    """Refusal 3 — `design_effect < 1.0` is `paired_cluster_bootstrap`'s own precondition 4, and
    this entry point inherits it rather than duplicating the check (`-ml` §3.4 Rule 8)."""
    with pytest.raises(ValueError, match="precondition 4"):
        continuous_verdict(
            [0.1, -0.2, 0.3],
            metric_name="mrr",
            family=["mrr"],
            alpha_family=0.05,
            unit_kind="query",
            design_effect=0.5,
            basis="measured",
            B=100,
            seed=1,
            support=(0.0, 1.0),
        )


# --- Rule 8's derived quantile levels: `_family_ci_levels` --------------------------------------


@pytest.mark.parametrize(
    ("k", "lo", "hi"),
    [
        (1, Fraction(1, 40), Fraction(39, 40)),
        (2, Fraction(1, 80), Fraction(79, 80)),
        (3, Fraction(1, 120), Fraction(119, 120)),
    ],
)
def test_family_ci_levels_are_the_notes_exact_fractions(k, lo, hi) -> None:
    """`-ml` §3.3 / §11.2.2 — `alpha/(2k)` and `1 - alpha/(2k)` at `alpha_family = 0.05`, exact
    rationals: `1/40, 39/40` at `k=1`, `1/80, 79/80` at `k=2`, `1/120, 119/120` at `k=3` — the last
    of which is expressible in no decimal unit at all."""
    assert _family_ci_levels(0.05, k) == (lo, hi)


def test_family_ci_levels_recovers_the_declared_decimal_not_the_doubles_value() -> None:
    """The trap Rule 8 states explicitly: alpha is recovered as `Fraction(str(alpha_family))`,
    never `Fraction(alpha_family)` — the second is the double's own binary value.
    `Fraction(0.05) != Fraction(1, 20)`, so a `Fraction(alpha_family)` implementation would fail
    this exact-equality assertion (`-ml` §11.2.2)."""
    assert Fraction(0.05) != Fraction(1, 20)
    assert _family_ci_levels(0.05, 1) == (Fraction(1, 40), Fraction(39, 40))
    assert _family_ci_levels(0.05, 2) == (Fraction(1, 80), Fraction(79, 80))


# --- Rule 8's derived clamp: `_support_clamp` ----------------------------------------------------


def test_support_clamp_is_none_for_an_unbounded_metric() -> None:
    """`sep_z` passes `support=None` and is never clamped (`-ml` §3.4 Rule 8)."""
    assert _support_clamp(None) is None


def test_support_clamp_is_the_supports_difference_not_the_metrics_own_support() -> None:
    """`mrr` passes `(0.0, 1.0)` and is clamped to `(-1.0, 1.0)` — the support of the
    **difference**, not of the metric (`-ml` §3.4 Rule 8)."""
    assert _support_clamp((0.0, 1.0)) == (-1.0, 1.0)


def test_support_clamp_refuses_a_degenerate_support() -> None:
    with pytest.raises(ValueError, match="ordered lower then upper"):
        _support_clamp((1.0, 1.0))


# --- Rule 8's return shape and rendering ---------------------------------------------------------


def test_continuous_verdict_returns_the_notes_thirteen_fields() -> None:
    """`-ml` §3.4 Rule 8 — `ContinuousVerdict` is a sibling type, not a `Verdict` with six fields
    left `None`; it carries exactly these thirteen names."""
    names = {f.name for f in dataclasses.fields(ContinuousVerdict)}
    assert names == {
        "metric_name", "distinguishable", "text", "diff", "ci", "n_units", "unit_kind",
        "design_effect", "basis", "B", "seed", "alpha_used", "decided_by",
    }


def test_continuous_verdict_decided_by_is_always_paired_bootstrap() -> None:
    v = continuous_verdict(
        [0.1, -0.2, 0.3, 0.15],
        metric_name="mrr",
        family=["mrr"],
        alpha_family=0.05,
        unit_kind="query",
        design_effect=1.0,
        basis="by-construction",
        B=1000,
        seed=1,
        support=(0.0, 1.0),
    )
    assert v.decided_by == "paired-bootstrap"
    assert v.B == 1000 and v.seed == 1
    assert v.n_units == 4
    assert v.unit_kind == "query"
    assert v.design_effect == 1.0
    assert v.basis == "by-construction"
    assert v.metric_name == "mrr"


def test_continuous_verdict_distinguishable_when_the_interval_excludes_zero() -> None:
    """A strongly-separated sample, `sep_z`-shaped (unbounded support)."""
    diffs = [1.2, 1.5, 0.9, 1.1, 1.4, 1.3, 1.0, 1.6]
    v = continuous_verdict(
        diffs,
        metric_name="sep_z",
        family=["sep_z"],
        alpha_family=0.05,
        unit_kind="query",
        design_effect=1.0,
        basis="by-construction",
        B=2000,
        seed=7,
        support=None,
    )
    assert v.distinguishable is True
    assert v.ci[0] > 0
    assert "is better than" in v.text
    assert "pp" not in v.text
    assert "McNemar" not in v.text


def test_continuous_verdict_not_distinguishable_when_the_interval_covers_zero() -> None:
    diffs = [0.01, -0.02, 0.015, -0.01, 0.005, -0.005]
    v = continuous_verdict(
        diffs,
        metric_name="mrr",
        family=["mrr"],
        alpha_family=0.05,
        unit_kind="query",
        design_effect=1.0,
        basis="by-construction",
        B=2000,
        seed=3,
        support=(0.0, 1.0),
    )
    assert v.distinguishable is False
    assert v.ci[0] <= 0 <= v.ci[1]
    assert "Not distinguishable" in v.text
    assert "Neither model is ranked above the other" in v.text
    assert "pp" not in v.text
    assert "McNemar" not in v.text


def test_continuous_verdict_is_not_distinguishable_at_an_exact_zero_boundary() -> None:
    """`distinguishable = ci[0] > 0 or ci[1] < 0` is a **strict** comparison, and a bound sitting
    exactly at zero must not count as excluding it (`-ml` §3.4 Rule 8, mirroring `verdict()`'s
    identical `ci_excludes_zero = ci[0] > 0 or ci[1] < 0`).

    All-zero `diffs` makes every bootstrap percentile exactly `0.0` with no Monte-Carlo luck
    involved — the resample distribution is a single atom at zero, so `ci == (0.0, 0.0)`
    deterministically for any `B`/`seed`. Kills `ci[0] > 0 or ci[1] < 0` mutated to
    `ci[0] >= 0 or ci[1] <= 0`, which flips this case from not-distinguishable to
    distinguishable while the rest of the suite is silent."""
    v = continuous_verdict(
        [0.0] * 8,
        metric_name="mrr",
        family=["mrr"],
        alpha_family=0.05,
        unit_kind="query",
        design_effect=1.0,
        basis="measured",
        B=200,
        seed=1,
        support=(0.0, 1.0),
    )
    assert v.ci == (0.0, 0.0)
    assert v.distinguishable is False


def test_continuous_verdict_prints_three_decimal_places() -> None:
    """`-ml` §3.4 Rule 8 — `diff` and both bounds print at three decimal places, rounded to
    nearest."""
    diffs = [1.2, 1.5, 0.9, 1.1, 1.4, 1.3, 1.0, 1.6]
    v = continuous_verdict(
        diffs,
        metric_name="sep_z",
        family=["sep_z"],
        alpha_family=0.05,
        unit_kind="query",
        design_effect=1.0,
        basis="by-construction",
        B=2000,
        seed=7,
        support=None,
    )
    assert re.search(r"[+-]\d+\.\d{3}\b", v.text)
    assert re.search(r"\[[+-]?\d+\.\d{3}, [+-]?\d+\.\d{3}\]", v.text)


@pytest.mark.parametrize(
    ("sign", "winner", "loser"), [(1, "first", "second"), (-1, "second", "first")]
)
def test_continuous_verdict_prints_the_winners_margin_as_positive_whichever_arm_wins(
    sign, winner, loser
) -> None:
    """`diffs` is first-minus-second, the sentence is winner-minus-loser: when the second arm wins
    the margin and both bounds change orientation together (GAL-I01-D0012)."""
    diffs = [sign * d for d in (1.2, 1.5, 0.9, 1.1, 1.4, 1.3, 1.0, 1.6)]
    v = continuous_verdict(
        diffs, metric_name="mrr", family=["mrr"], alpha_family=0.05, unit_kind="query",
        design_effect=1.0, basis="by-construction", B=2000, seed=7, support=None,
        a_label="first", b_label="second",
    )
    lo, hi = sorted((sign * v.ci[0], sign * v.ci[1]))
    assert 0 < lo < hi
    assert v.text.startswith(
        f"{winner} is better than {loser} on mrr: +1.250 (95% CI [{lo:+.3f}, {hi:+.3f}]), "
    )
    # The result's own fields stay first-minus-second; only the sentence is re-oriented.
    assert v.diff == pytest.approx(sign * 1.25)


def test_continuous_verdict_alpha_used_is_alpha_family_over_k() -> None:
    """`alpha_used` is the two-sided alpha the printed interval was actually taken at —
    `alpha_family / k`, derived from the same exact rational as the levels (`-ml` §3.3, §3.4
    Rule 8)."""
    diffs = [0.1, -0.2, 0.3, 0.15, -0.1]
    v1 = continuous_verdict(
        diffs, metric_name="mrr", family=["mrr"], alpha_family=0.05, unit_kind="query",
        design_effect=1.0, basis="by-construction", B=100, seed=1, support=(0.0, 1.0),
    )
    assert v1.alpha_used == pytest.approx(0.05)
    v2 = continuous_verdict(
        diffs, metric_name="mrr", family=["mrr", "sep_z"], alpha_family=0.05, unit_kind="query",
        design_effect=1.0, basis="by-construction", B=100, seed=1, support=(0.0, 1.0),
    )
    assert v2.alpha_used == pytest.approx(0.025)


def test_alpha_used_is_alpha_family_over_k() -> None:
    """M1 (`docs/reviews/rank-continuous-reference.md`) — the one home for `alpha_family / k`,
    shared by `continuous_verdict` and `report._render_reference_family_continuous`'s caption
    rather than each computing it independently."""
    assert alpha_used(0.05, 1) == pytest.approx(0.05)
    assert alpha_used(0.05, 4) == pytest.approx(0.0125)


def test_continuous_verdict_correction_k_defaults_to_len_family_and_matches_the_omitted_path() -> (
    None
):
    """Plan §3.1/`-ml` §3.1 test 1 — `correction_k=None` (the default) and the omitted keyword
    produce identical `ContinuousVerdict` objects on a `len(family) == 1` fixture, mirroring
    `test_verdict_correction_k_defaults_to_len_family_and_matches_the_omitted_path`
    (`tests/test_stats.py:567-584`)."""
    diffs = [0.1, -0.2, 0.3, 0.15, -0.1, 0.2]
    v_omitted = continuous_verdict(
        diffs, metric_name="mrr", family=["mrr"], alpha_family=0.05, unit_kind="query",
        design_effect=1.0, basis="by-construction", B=500, seed=1, support=(0.0, 1.0),
    )
    v_none = continuous_verdict(
        diffs, metric_name="mrr", family=["mrr"], alpha_family=0.05, unit_kind="query",
        design_effect=1.0, basis="by-construction", B=500, seed=1, support=(0.0, 1.0),
        correction_k=None,
    )
    v_explicit = continuous_verdict(
        diffs, metric_name="mrr", family=["mrr"], alpha_family=0.05, unit_kind="query",
        design_effect=1.0, basis="by-construction", B=500, seed=1, support=(0.0, 1.0),
        correction_k=1,
    )
    assert v_omitted.text == v_none.text == v_explicit.text
    assert v_omitted.ci == v_none.ci == v_explicit.ci
    assert v_omitted.alpha_used == v_none.alpha_used == v_explicit.alpha_used == pytest.approx(0.05)


def test_continuous_verdict_correction_k_decouples_the_divisor_from_the_familys_own_length() -> (
    None
):
    """Plan §3.1/`-ml` §3.1 test 2 — `correction_k=16` on a `len(family) == 1` fixture produces
    `alpha_used = alpha_family / 16`, a materially wider interval than `correction_k=None` on
    identical `diffs`, and flips `distinguishable` from `True` to `False` on a fixture engineered
    to be significant only at the uncorrected level."""
    diffs = [0.18, 1.01, 0.95, -0.39, 1.40, -0.05]
    v_uncorrected = continuous_verdict(
        diffs, metric_name="sep_z", family=["sep_z"], alpha_family=0.05, unit_kind="query",
        design_effect=1.0, basis="by-construction", B=3000, seed=11, support=None,
    )
    v_corrected = continuous_verdict(
        diffs, metric_name="sep_z", family=["sep_z"], alpha_family=0.05, unit_kind="query",
        design_effect=1.0, basis="by-construction", B=3000, seed=11, support=None,
        correction_k=16,
    )
    assert v_uncorrected.alpha_used == pytest.approx(0.05)
    assert v_corrected.alpha_used == pytest.approx(0.05 / 16)
    width_uncorrected = v_uncorrected.ci[1] - v_uncorrected.ci[0]
    width_corrected = v_corrected.ci[1] - v_corrected.ci[0]
    assert width_corrected > width_uncorrected
    assert v_uncorrected.distinguishable is True
    assert v_corrected.distinguishable is False


def test_continuous_verdict_text_reports_the_correct_coverage_at_k_greater_than_1() -> None:
    """Plan §3.2/§3.6, test 3 — `family=["mrr", "sep_z"]` (`k=2`, `alpha_used=0.025`) must print
    `"97.5% CI"`, never the hardcoded `"95% CI"`."""
    diffs = [0.1, -0.2, 0.3, 0.15, -0.1, 0.2]
    v = continuous_verdict(
        diffs, metric_name="mrr", family=["mrr", "sep_z"], alpha_family=0.05, unit_kind="query",
        design_effect=1.0, basis="by-construction", B=500, seed=1, support=(0.0, 1.0),
    )
    assert v.alpha_used == pytest.approx(0.025)
    assert "97.5% CI" in v.text
    assert "95% CI" not in v.text


def test_continuous_verdict_correction_k_boundary_value_does_not_silently_round() -> None:
    """Plan §3.1, test 4 — `k=100` is large enough that `alpha_family/(2k)` is a small but exact
    `Fraction`; `.alpha_used` and the printed coverage must be numerically exact against the
    closed-form expression, not merely close (this codebase's real scale tops out at `k=36`, so
    this is a boundary check, not a realistic-scale one)."""
    diffs = [0.1, -0.2, 0.3, 0.15, -0.1, 0.2]
    v = continuous_verdict(
        diffs, metric_name="mrr", family=["mrr"], alpha_family=0.05, unit_kind="query",
        design_effect=1.0, basis="by-construction", B=500, seed=1, support=(0.0, 1.0),
        correction_k=100,
    )
    assert v.alpha_used == 0.05 / 100
    coverage = 100 * (1 - v.alpha_used)
    assert f"{coverage:g}% CI" in v.text


def test_continuous_verdict_mrr_worked_case_from_the_note() -> None:
    """`-ml` §3.4 Rule 8's own worked pair: `mrr` passes `(0.0, 1.0)` and, at this construction,
    prints `(1.0, 1.0)` — the note's own published number.

    **This does not exercise the clamp**, and is not evidence it ran: `diffs = [1.0] * 10` has
    zero resample variance, so every bootstrap percentile is exactly `1.0`, the pre-widening
    half-width is zero, and `_widen` returns the unchanged point interval whatever `clamp` is —
    confirmed by mutation testing, where deleting the clamp entirely (`clamp=None`
    unconditionally) leaves this test green.
    `test_continuous_verdict_clamp_actually_binds_when_diffs_have_variance`, below, is the test
    that actually pins the clamp against diffs with real spread."""
    diffs = [1.0] * 10
    v = continuous_verdict(
        diffs,
        metric_name="mrr",
        family=["mrr"],
        alpha_family=0.05,
        unit_kind="query",
        design_effect=4.0,
        basis="measured",
        B=500,
        seed=2,
        support=(0.0, 1.0),
    )
    assert v.ci == (1.0, 1.0)


def test_continuous_verdict_sep_z_worked_case_is_never_clamped() -> None:
    """`sep_z` passes `support=None` and is never clamped (`-ml` §3.4 Rule 8) — a per-unit
    difference sample entirely above 1.0 stays there under widening, where an `mrr`-shaped clamp
    would have pinned it to 1.0."""
    diffs = [1.5] * 10
    v = continuous_verdict(
        diffs,
        metric_name="sep_z",
        family=["sep_z"],
        alpha_family=0.05,
        unit_kind="query",
        design_effect=4.0,
        basis="measured",
        B=500,
        seed=2,
        support=None,
    )
    assert v.ci[1] > 1.0


def test_continuous_verdict_clamp_actually_binds_when_diffs_have_variance() -> None:
    """The note's own `mrr` worked case (`test_continuous_verdict_mrr_worked_case_from_the_note`)
    uses `diffs = [1.0] * 10`, whose bootstrap interval is a **degenerate point** — every resample
    mean is exactly 1.0, so widening scales a zero half-width to a zero half-width and the printed
    `(1.0, 1.0)` would be identical with or without the derived clamp. That test does not exercise
    the clamp at all; it is a coincidence of a zero-variance construction, not evidence the clamp
    ran. This test uses diffs with real spread, so the unclamped `sqrt(DEFF)`-widened upper bound
    genuinely runs past `1.0` (confirmed at `design_effect=1.0/2.0/4.0` the unclamped and clamped
    bounds agree, and only at `9.0` do they diverge — `1.08` unclamped against `1.0` clamped) —
    which is what a dropped clamp actually changes (`-ml` §3.4 Rule 8)."""
    diffs = [0.6, 0.9, 0.75, 0.95, 0.65, 0.99, 0.7, 0.98, 0.55, 0.97]
    v = continuous_verdict(
        diffs,
        metric_name="mrr",
        family=["mrr"],
        alpha_family=0.05,
        unit_kind="query",
        design_effect=9.0,
        basis="measured",
        B=2000,
        seed=2,
        support=(0.0, 1.0),
    )
    assert v.ci[1] == 1.0


# --- `-ml` §11.2 / §11.10 — the one percentile in the package (§4 S1e Table C) ------------------


@pytest.mark.parametrize(
    ("x", "p95_rank", "p50_rank"),
    [(1, 1, 1), (12, 12, 6), (19, 19, 10), (20, 19, 10),
     (38, 37, 19), (40, 38, 20), (85, 81, 43), (100, 95, 50)],
)
def test_the_percentile_rank_fixtures(x, p95_rank, p50_rank) -> None:
    """`-ml` §11.10(1) — §11.3's table, and the one test that pins the estimator itself.

    Integer equality, no tolerance: the sample is `0..X-1`, so the value at rank `r` is `r - 1` and
    asserting the value asserts the rank. Both rows were re-measured at the rational level form in
    note v1.18 and neither moved.
    """
    sample = list(range(x))
    assert percentile(sample, level=LEVEL_P95) == p95_rank - 1
    assert percentile(sample, level=LEVEL_P50) == p50_rank - 1


def test_the_percentile_is_the_inverse_empirical_cdf_over_its_whole_domain() -> None:
    """The estimator is `inf{ v : F(v) >= level }` (`-ml` §11.2), asserted as that.

    The fixture table above pins eight `(level, X)` points; this pins the **rule** over the domain
    the tool actually reaches — the four literal levels plus the family lattice `alpha/(2k)` and
    its complement, which is the only level space §11.2.2 leaves open — at every `X` from 1 to 60.
    The expectation is written as the *definition* and never as the rank expression, so a rank off
    by one, a `round` in place of a `ceil`, a float spelling of the rank, or a clamp at the wrong
    end is a disagreement here rather than a mistake the test shares with the code.

    The sample is shuffled and its values are not their own indices, so an implementation that
    trusts its caller to sort — the precondition one of the two retired copies carried — fails
    here rather than at whichever call site first hands it raw input.
    """
    levels = (
        [LEVEL_P50, LEVEL_P95, LEVEL_CI95_LO, LEVEL_CI95_HI, Fraction(1), Fraction(1, 1000)]
        + [Fraction(1, 40 * k) for k in range(1, 8)]
        + [1 - Fraction(1, 40 * k) for k in range(1, 8)]
    )
    disagreements = []
    for x in range(1, 61):
        values = [(i * 37) % 101 + 0.5 for i in range(x)]
        ordered = sorted(values)
        for level in levels:
            expected = next(v for i, v in enumerate(ordered) if Fraction(i + 1, x) >= level)
            got = percentile(list(reversed(values)), level=level)
            if got != expected:
                disagreements.append((x, level, got, expected))
    assert not disagreements, f"{len(disagreements)} of {60 * len(levels)}: {disagreements[:5]}"


def test_the_percentile_rank_is_taken_in_integers_and_not_over_the_levels_float() -> None:
    """`-ml` §11.10(2a) — the bin-edge guard, with its scope stated.

    `float(Fraction(7, 25)) * 25 == 7.000000000000001`, so `math.ceil(float(level) * X)` returns
    the 8th value where the integer rank returns the 7th. **This fixture guards against a
    level-first simplification and against nothing else**: the numerator-first spelling returns 7
    here too and diverges nowhere over any level this tool reaches (§11.2.1), and saying so is the
    difference between a guard and a guard believed to be wider than it is.
    """
    assert float(Fraction(7, 25)) * 25 != 7.0
    assert percentile(range(25), level=Fraction(7, 25)) == 6
    assert math.ceil(float(Fraction(7, 25)) * 25) == 8


def test_the_level_is_the_exact_rational_and_not_the_doubles_own_value() -> None:
    """`-ml` §11.10(2b) — `Fraction(0.05)` is legal, is **not** `1/20`, and selects another rank.

    It is the double's exact value, `3602879701896397/72057594037927936`, and the note measures the
    two levels disagreeing on 1000 of `X <= 20 000`, first at `X = 20`. Both are `Fraction`s, so
    `percentile`'s own `TypeError` cannot catch this one: the refusal that does is the equality on
    the constructed level, which is why `-ml` §11.2.2 fixes the conversion as
    `Fraction(str(alpha_family))` and not `Fraction(alpha_family)`.
    """
    assert Fraction(0.05) != Fraction(1, 20)
    assert Fraction(str(0.05)) == Fraction(1, 20)
    assert percentile(range(20), level=Fraction(1, 20)) == 0
    assert percentile(range(20), level=Fraction(0.05)) == 1


def test_percentile_refuses_an_empty_sample() -> None:
    """`-ml` §11.10(10) — whether a figure exists at all is `latency_summary`'s decision (§11.6).

    Returning `None` from here is what the retired `results.py` copy did, and it put the
    absent-or-present decision in two places.
    """
    with pytest.raises(ValueError):
        percentile([], level=LEVEL_P95)


@pytest.mark.parametrize("call", _LEVEL_CALLERS.values(), ids=list(_LEVEL_CALLERS))
def test_every_level_estimator_rejects_a_float_level(call) -> None:
    """`-ml` §11.10(10) — a `float` level reopens the bin-edge hazard the integer rank closes.

    Parametrized over both estimators because they are the same estimator (`-ml` §11.2 reason 2)
    over a sample and over a known distribution, so they owe a caller the same refusal;
    `exact_paired_quantiles` was giving an `AttributeError` from `.numerator` instead (P8-6).
    """
    with pytest.raises(TypeError, match="exact rational level"):
        call(0.05)


@pytest.mark.parametrize("call", _LEVEL_CALLERS.values(), ids=list(_LEVEL_CALLERS))
@pytest.mark.parametrize("level", [Fraction(0), Fraction(-1, 20), Fraction(21, 20), Fraction(2)])
def test_every_level_estimator_rejects_a_level_outside_the_unit_interval(level, call) -> None:
    """`-ml` §11.10(10) — the level lies in `(0, 1]`; zero is excluded and 1 is not.

    `exact_paired_quantiles` raised `IndexError` on the high side and nothing at all on the low
    one, where the note publishes a `ValueError` (P8-6). That 1 **is** admitted is asserted
    separately below, on both, because it is what makes the atom loop total: at `level <= 1` the
    final cumulative always satisfies the selector, so `bounds[1]` always exists.
    """
    with pytest.raises(ValueError, match=r"level must lie in \(0, 1\]"):
        call(level)


def test_a_level_of_exactly_one_is_admitted_and_returns_the_largest_value() -> None:
    """The open/closed halves of `(0, 1]`, on both estimators. `Fraction(1)` is the level the
    range refusal must *not* catch, and on `exact_paired_quantiles` it is also the level whose
    atom only exists if the selector is `>=` rather than `>` (review P8-4)."""
    assert percentile(range(20), level=Fraction(1)) == 19
    assert exact_paired_quantiles((0, 1, 1, 0), levels=(Fraction(1, 2), Fraction(1)))[1] == 1.0
