"""§5 test 1 — `fingerprint.validate()`.

Every assertion here traces to `docs/plans/small-model-benchmarking.md` §3.4.1 (the two
discriminators and the derived `armProfile`), §3.4.2 (the two required-field tiers and the
absent/empty/null distinction), §3.4.3 (`benchSchemaVersion`) and §3.4.4a (the residency element
shape). This is the S1 done-condition 1 and 6 surface.
"""

from __future__ import annotations

import pytest
from conftest import DECISIONS_EXTRA_FIELDS as DECISIONS_SAMPLE
from conftest import HANDOFF_EXTRA_FIELDS as HANDOFF_SAMPLE
from conftest import (
    decisions_fields,
    deterministic_fields,
    embeddings_fields,
    handoff_fields,
    hosted_fields,
    model_fields,
)

from modelbench.fingerprint import (
    ARM_KINDS,
    CALL_SURFACES,
    FORBIDDEN_BY_ARM_PROFILE,
    REQUIRED_BY_SCHEMA,
    FieldProblem,
    Fingerprint,
)

#: The six schema-1 profiles, paired with the fixture that builds a *valid* record for each.
#: Written here rather than derived from `REQUIRED_BY_SCHEMA` so that a profile appearing or
#: disappearing fails a test rather than silently changing how many run (review M-4).
PROFILE_FIXTURES = {
    "model:chat": model_fields,
    "model:embeddings": embeddings_fields,
    "model:decisions": decisions_fields,
    "model:handoff": handoff_fields,
    "model:hosted-chat": hosted_fields,
    "deterministic": deterministic_fields,
}

MODEL_PROFILES = (
    "model:chat",
    "model:embeddings",
    "model:decisions",
    "model:handoff",
    "model:hosted-chat",
)

#: `(profile, field)` for every required field of the five model profiles — 30 + 26 + 36 + 48 + 25.
MODEL_PROFILE_FIELDS = [
    (profile, field)
    for profile in MODEL_PROFILES
    for field in sorted(REQUIRED_BY_SCHEMA[1][profile])
]


def _problems(arm_kind: str, fields: dict, call_surface: str | None = "chat") -> list[FieldProblem]:
    """Validate one record. `arm_kind` stays two-valued (§3.4.1); the surface picks the profile."""
    if arm_kind == "deterministic":
        call_surface = None
    return Fingerprint(armKind=arm_kind, callSurface=call_surface, fields=fields).validate()


def _profile_problems(profile: str, **overrides) -> list[FieldProblem]:
    """Validate the valid record for `profile`, with `overrides` applied to its fields."""
    arm_kind, _, call_surface = profile.partition(":")
    return _problems(
        arm_kind, PROFILE_FIXTURES[profile](**overrides), call_surface=call_surface or None
    )


def test_a_complete_model_fingerprint_is_valid() -> None:
    assert _problems("model", model_fields()) == []


def test_a_complete_deterministic_fingerprint_is_valid() -> None:
    """Plan §3.4.1 — a BM25 arm has no model, quantization or runtime, and still validates."""
    assert _problems("deterministic", deterministic_fields()) == []


@pytest.mark.parametrize("profile,field", MODEL_PROFILE_FIELDS)
def test_every_required_model_field_is_named_when_absent(profile: str, field: str) -> None:
    """§5 test 1 — 'one test per required field: blank it, assert it is named'.

    Both model profiles get the same treatment (§4 S1e Table B): `model:embeddings` has its own
    26-field contract, and a profile whose required set is never exercised field-by-field is a
    contract nothing checks.
    """
    problems = _profile_problems(profile, **{field: ...})
    assert FieldProblem(field=field, reason="absent") in problems


@pytest.mark.parametrize("profile,field", MODEL_PROFILE_FIELDS)
def test_null_is_invalid_in_either_tier(profile: str, field: str) -> None:
    """Plan §3.4.2 — `null` is the shape of 'we did not capture this', which FR-7 refuses."""
    problems = _profile_problems(profile, **{field: None})
    assert FieldProblem(field=field, reason="null") in problems


def test_empty_list_is_valid_for_a_required_present_field() -> None:
    """The residency probe returns [] on a clean box — the correct, informative value (§3.4.2)."""
    assert _problems("model", model_fields(residentModelsAtStart=[])) == []


def test_temperature_zero_is_valid_for_a_required_present_field() -> None:
    """0.0 is the pinned value for four of the five packs; falsy is not missing."""
    assert _problems("model", model_fields(temperature=0.0)) == []


def test_false_is_valid_for_a_required_present_field() -> None:
    assert _problems("model", model_fields(modelCapabilitiesPresent=False)) == []


def test_empty_string_is_invalid_for_a_required_nonempty_field() -> None:
    problems = _problems("model", model_fields(modelKey=""))
    assert FieldProblem(field="modelKey", reason="empty") in problems


def test_a_blanked_attested_field_is_named() -> None:
    """AC-2's field: `kvCacheSetting` has no programmatic source, so it is the weakest link."""
    problems = _problems("model", model_fields(kvCacheSetting=""))
    assert FieldProblem(field="kvCacheSetting", reason="empty") in problems


def test_deterministic_arm_forbids_every_model_field() -> None:
    """Plan §3.4.1 — `{"modelKey": "bm25"}` is the shortcut this design exists to refuse."""
    problems = _problems("deterministic", deterministic_fields(modelKey="bm25", quantization="n/a"))
    assert FieldProblem(field="modelKey", reason="forbidden") in problems
    assert FieldProblem(field="quantization", reason="forbidden") in problems


@pytest.mark.parametrize("field", sorted(FORBIDDEN_BY_ARM_PROFILE["deterministic"]))
def test_each_forbidden_field_is_named_individually(field: str) -> None:
    problems = _problems("deterministic", deterministic_fields(**{field: "anything"}))
    assert FieldProblem(field=field, reason="forbidden") in problems


def test_model_arm_forbids_the_deterministic_arm_parameters() -> None:
    problems = _problems("model", model_fields(armParametersHash="b" * 64))
    assert FieldProblem(field="armParametersHash", reason="forbidden") in problems


def test_a_complete_embeddings_fingerprint_is_valid() -> None:
    """S1 done-condition 6 — `model:embeddings` has its own 26-field contract (§3.4.2)."""
    assert _profile_problems("model:embeddings") == []


def test_a_model_embeddings_record_without_runtime_name_validates() -> None:
    """S1 done-condition 6 — that field is not in this profile's required set, so it is not
    absent; the pre-v1.9 sentence "a `model` record missing `runtimeName` fails" was false here."""
    assert _profile_problems("model:embeddings") == []
    assert "runtimeName" not in REQUIRED_BY_SCHEMA[1]["model:embeddings"]


@pytest.mark.parametrize(
    "field,value",
    [
        ("runtimeName", "llama.cpp"),
        ("runtimeVersion", "1.52.0"),
        ("temperature", 0.0),
        ("maxTokens", 1024),
    ],
)
def test_a_model_embeddings_record_carrying_a_chat_only_field_is_forbidden(field, value) -> None:
    """§3.4.1's derivation earning its keep: an embeddings call has no `runtime` object to observe
    and no sampling parameters to obey, so a record carrying either is claiming something it
    cannot have measured. Nobody wrote these four names down — the set operation did."""
    problems = _profile_problems("model:embeddings", **{field: value})
    assert FieldProblem(field=field, reason="forbidden") in problems


# --- typed-decision-models U1b: the `model:decisions` and `model:handoff` profiles (plan §3.3) ---


@pytest.mark.parametrize("profile", ["model:decisions", "model:handoff"])
def test_a_complete_decision_profile_record_is_valid(profile: str) -> None:
    """Plan §5 U1b — a `model:decisions` record validates, and so does its hand-off composite."""
    assert _profile_problems(profile) == []


@pytest.mark.parametrize("profile", ["model:decisions", "model:handoff"])
@pytest.mark.parametrize(
    "field,value",
    [
        ("runtimeName", "llama.cpp"),
        ("runtimeVersion", "1.52.0"),
        ("temperature", 0.0),
        ("maxTokens", 1024),
    ],
)
def test_a_decision_profile_record_carrying_a_chat_sampling_field_is_forbidden(
    profile: str, field: str, value
) -> None:
    """Plan §5 U1b — carrying `temperature` is `forbidden`. The decisions response has no `runtime`
    object and the call takes no sampling parameters (§2.3); a hand-off record names its chat
    model's settings under `handoff*`, never under the bare chat names, so a bare one on either
    profile claims a measurement nobody made."""
    problems = _profile_problems(profile, **{field: value})
    assert FieldProblem(field=field, reason="forbidden") in problems


@pytest.mark.parametrize("field", ["handoffModelKey", "handoffTemperature"])
def test_a_plain_decisions_record_carrying_a_handoff_field_is_forbidden(field: str) -> None:
    """A decision-model-only arm has no hand-off model, so naming one is refused (§3.3)."""
    problems = _profile_problems("model:decisions", **{field: HANDOFF_SAMPLE[field]})
    assert FieldProblem(field=field, reason="forbidden") in problems


@pytest.mark.parametrize("profile", ["model:decisions", "model:handoff"])
@pytest.mark.parametrize("field", ["fitOutcome", "fitQualityTarget"])
def test_an_empty_fit_field_is_named_empty(profile: str, field: str) -> None:
    """Plan2 §3.2: both fit fields are `nonempty` — an empty string is no fit outcome."""
    problems = _profile_problems(profile, **{field: ""})
    assert FieldProblem(field=field, reason="empty") in problems


@pytest.mark.parametrize("profile", ["model:chat", "model:embeddings", "deterministic"])
@pytest.mark.parametrize("field", ["fitOutcome", "fitQualityTarget"])
def test_an_older_profile_record_carrying_a_fit_field_is_forbidden(profile, field) -> None:
    problems = _profile_problems(profile, **{field: DECISIONS_SAMPLE[field]})
    assert FieldProblem(field=field, reason="forbidden") in problems


@pytest.mark.parametrize("profile", ["model:decisions", "model:handoff"])
def test_a_decision_instance_config_is_present_tier_never_null(profile) -> None:
    """Plan3 §3.7's `decisionInstanceConfig` is `present` (impl review Pass 8, P8-M1): any
    verbatim config, an empty one included, is valid; `null` is `reason="null"` like every other
    field, since the runner refuses a run that cannot read one; a record that never wrote it is
    named `absent`."""
    assert _profile_problems(profile, decisionInstanceConfig={}) == []
    assert _profile_problems(profile, decisionInstanceConfig=None) == [
        FieldProblem(field="decisionInstanceConfig", reason="null")
    ]
    assert _profile_problems(profile, decisionInstanceConfig=...) == [
        FieldProblem(field="decisionInstanceConfig", reason="absent")
    ]


@pytest.mark.parametrize("profile", ["model:chat", "model:embeddings", "deterministic"])
def test_an_older_profile_record_carrying_a_decision_instance_config_is_forbidden(profile) -> None:
    config = DECISIONS_SAMPLE["decisionInstanceConfig"]
    problems = _profile_problems(profile, decisionInstanceConfig=config)
    assert FieldProblem(field="decisionInstanceConfig", reason="forbidden") in problems


def test_a_fit_manifest_of_zero_inputs_is_a_valid_size() -> None:
    """`fitManifestSize` is a count, so 0 is an answer, not an absence (`present` tier)."""
    assert _profile_problems("model:decisions", fitManifestSize=0) == []


@pytest.mark.parametrize(
    "profile,field",
    [
        ("model:chat", "candidateId"),
        ("model:embeddings", "evalSetHash"),
        ("model:chat", "handoffModelKey"),
        ("deterministic", "decisionPolicy"),
    ],
)
def test_an_older_profile_record_carrying_a_decision_field_is_forbidden(profile, field) -> None:
    """The additions reach the old profiles' forbidden sets by the set difference alone (§3.3,
    "the derived forbidden sets of the old profiles grow only by names that no stored record
    carries")."""
    sample = {**DECISIONS_SAMPLE, **HANDOFF_SAMPLE}
    problems = _profile_problems(profile, **{field: sample[field]})
    assert FieldProblem(field=field, reason="forbidden") in problems


def test_a_model_record_without_a_call_surface_fails_before_any_mapping_is_consulted() -> None:
    """S1 done-condition 6's discriminator case (plan-gate P4-2's mechanical failure).

    The record below is missing every one of the thirty required fields as well, so if the
    required-set mapping had been consulted the answer would be thirty `absent` problems with the
    true one buried among them. Without a `callSurface` there is no profile, so there is no
    contract to report the fields against at all.
    """
    fp = Fingerprint.from_dict({"armKind": "model", "benchSchemaVersion": 1})
    assert fp.validate() == [FieldProblem(field="callSurface", reason="absent")]

    # ...and *absent* is not *null* (review P5-1): a stored `"callSurface": null` was written by
    # something that had the value and lost it, where a missing key was never written at all, and
    # AC-2's quarantine line prints the reason it is given. This is the distinction review P3-10
    # made load-bearing for `armKind`, on the discriminator added after it.
    nulled = Fingerprint.from_dict(
        {"armKind": "model", "callSurface": None, "benchSchemaVersion": 1}
    )
    assert nulled.validate() == [FieldProblem(field="callSurface", reason="null")]

    # *Empty* does collapse into *absent*, deliberately and only here: `""` is the missing-key
    # sentinel `from_dict` uses for this field — as it does for `armKind` — so a blank value and a
    # missing key are indistinguishable by construction, where a `null` is not. Two reasons for
    # three stored shapes, and the suite says which two rather than claiming three.
    blank = Fingerprint(armKind="model", callSurface="", fields=model_fields())
    assert blank.validate() == [FieldProblem(field="callSurface", reason="absent")]
    assert Fingerprint.from_dict(
        {"armKind": "model", "callSurface": "", "benchSchemaVersion": 1}
    ).validate() == [FieldProblem(field="callSurface", reason="absent")]


def test_an_unknown_call_surface_is_reported_rather_than_crashing() -> None:
    """A surface this build has never seen is refused, never guessed at — it would otherwise
    resolve to a profile key no mapping carries and raise out of `validate()`."""
    fp = Fingerprint(armKind="model", callSurface="telepathy", fields=model_fields())
    assert fp.validate() == [FieldProblem(field="callSurface", reason="unknown")]


def test_a_deterministic_record_carrying_a_call_surface_is_refused() -> None:
    """`callSurface` is `None` **iff** `armKind == "deterministic"` (§3.4.1): that arm calls no
    surface, so a value here claims one was called."""
    fp = Fingerprint(armKind="deterministic", callSurface="chat", fields=deterministic_fields())
    assert fp.validate() == [FieldProblem(field="callSurface", reason="forbidden")]


def test_arm_kind_model_is_still_a_valid_membership_answer_after_the_re_key() -> None:
    """§4 S1e Table B — the assertion that catches the mechanical failure: a re-key that leaves
    `ARM_KINDS` derived from the profile mapping refuses *every* model record."""
    assert "model" in ARM_KINDS
    assert _problems("model", model_fields()) == []
    assert _profile_problems("model:embeddings") == []


# --- S1 done-condition 1: the residency **element** shape (§3.4.2, §3.4.4a) ----------------------


@pytest.mark.parametrize("field", ["residentModelsAtStart", "residentModelsAtEnd"])
@pytest.mark.parametrize("extra", ["modelKey", "quantization", "loadedAt"])
def test_a_residency_element_carrying_any_other_key_is_refused(field: str, extra: str) -> None:
    """S1 done-condition 1's element-shape check — the structural fix for the one Table A site
    that fails *silently*.

    §3.4.4a's element is `{id, state}`; the retired `lms ps --json` element, whose only source
    plan v1.8 removed, carried two other keys instead. The field's tier is `present`, which checks
    presence and **never element shape**, so without this check the stale fixture validates, ships
    green and travels into S2, where `residency()` emits `{id, state}` and the two disagree with
    nothing to catch them.

    The check is over the element's **whole key set**, so a key nobody anticipated is refused by
    construction rather than by having been named — which is the property a denylist cannot have.
    The retired element itself is asserted **by value**, both of its keys named, in the test
    below; these three stand-in keys are the generality half of the same rule.
    """
    element = {"id": "qwen/qwen3-4b-2507", "state": "loaded", extra: "whatever"}
    problems = _problems("model", model_fields(**{field: [element]}))
    assert FieldProblem(field=f"{field}[0].{extra}", reason="forbidden") in problems


@pytest.mark.parametrize("field", ["residentModelsAtStart", "residentModelsAtEnd"])
def test_the_retired_residency_element_is_refused_by_value(field: str) -> None:
    """S1 done-condition 1's instance, asserted by value with **both** retired keys named
    (plan v1.16, impl-gate P5-3).

    `{modelKey, sizeBytes}` is the `lms ps --json` element whose only source plan v1.8 removed,
    and the shape the shipped `conftest.py` fixture declared until `8fc2341`. The rule that
    refuses it is key-set-exact, but a rule can be right in the code and held there by nothing:
    an extra-key loop carrying a one-name tolerance for either retired key passed the **entire**
    472-test suite. Naming both keys in the assertion is what closes that, and this file is the
    one place the retired literal may live — §4 S1e Table A's second residual is scoped to
    `modelbench` and `tests/conftest.py` precisely so that this test can exist.

    Both snapshots, because the rule is §3.4.2's and §3.4.4a's over the element shape; Table A's
    row names only the second because that is where the stale *fixture* was.
    """
    element = {"modelKey": "qwen/qwen3-4b-2507", "sizeBytes": 2 << 30}
    problems = _problems("model", model_fields(**{field: [element]}))
    assert FieldProblem(field=f"{field}[0].modelKey", reason="forbidden") in problems
    assert FieldProblem(field=f"{field}[0].sizeBytes", reason="forbidden") in problems
    # ...and the keys it does not carry are named too, so the element is not merely rejected but
    # diagnosed: it is the wrong shape in both directions at once.
    assert FieldProblem(field=f"{field}[0].id", reason="absent") in problems
    assert FieldProblem(field=f"{field}[0].state", reason="absent") in problems


@pytest.mark.parametrize(
    "element,expected",
    [
        (
            {"modelKey": "qwen/qwen3-4b-2507", "state": "loaded"},
            FieldProblem(field="residentModelsAtEnd[0].modelKey", reason="forbidden"),
        ),
        (
            {"id": "qwen/qwen3-4b-2507", "sizeBytes": 2 << 30},
            FieldProblem(field="residentModelsAtEnd[0].sizeBytes", reason="forbidden"),
        ),
    ],
    ids=["retired-identity-key-kept", "retired-size-key-kept"],
)
def test_a_half_swapped_residency_element_is_invalid(element: dict, expected) -> None:
    """Each of these swaps one key of the retired pair and keeps the other — the half-application
    §7 rule 5(b) forbids a table's checks from passing. A fixture edit that stopped halfway fails
    here rather than shipping green.

    **It asserts the surviving retired key's own problem, not merely that some problem exists**
    (review P5-4). Each case is *also* missing one of `{id, state}`, which produces an `absent`
    problem on its own — so `!= []` was satisfied whether or not the extra-key rule existed at
    all, and deleting that rule entirely left both cases of this test green. The test written to
    be the redundancy was the one test in the group that had none.
    """
    problems = _problems("model", model_fields(residentModelsAtEnd=[element]))
    assert expected in problems


def test_the_current_residency_element_shape_is_valid() -> None:
    """`{id, state}` with the **literal state string** kept — not normalised to a boolean, because
    any state other than the one the 2026-09-03 probe observed is a value this plan has not seen."""
    element = {"id": "qwen/qwen3-4b-2507", "state": "loaded"}
    assert _problems("model", model_fields(residentModelsAtEnd=[element])) == []
    assert _problems("model", model_fields(residentModelsAtEnd=[])) == []


@pytest.mark.parametrize(
    "element,expected",
    [
        ({"id": "", "state": "loaded"}, FieldProblem("residentModelsAtEnd[0].id", "empty")),
        ({"id": "m", "state": ""}, FieldProblem("residentModelsAtEnd[0].state", "empty")),
        ({"id": None, "state": "loaded"}, FieldProblem("residentModelsAtEnd[0].id", "null")),
        ({"id": "m", "state": True}, FieldProblem("residentModelsAtEnd[0].state", "unknown")),
    ],
)
def test_a_residency_element_needs_two_non_empty_strings(element, expected) -> None:
    """`[]` is a real answer for the *snapshot*; an *element* saying nothing is not (§3.4.2's
    absent-versus-empty rule, one level down)."""
    problems = _problems("model", model_fields(residentModelsAtEnd=[element]))
    assert expected in problems


def test_a_residency_snapshot_that_is_not_a_list_of_mappings_is_named() -> None:
    assert FieldProblem("residentModelsAtEnd", "unknown") in _problems(
        "model", model_fields(residentModelsAtEnd={"id": "m", "state": "loaded"})
    )
    assert FieldProblem("residentModelsAtEnd[0]", "unknown") in _problems(
        "model", model_fields(residentModelsAtEnd=["qwen/qwen3-4b-2507"])
    )


def test_a_model_chat_record_missing_runtime_name_fails() -> None:
    """S1 done-condition 6 — absent on `model:chat`, where the field is required."""
    problems = _problems("model", model_fields(runtimeName=...))
    assert FieldProblem(field="runtimeName", reason="absent") in problems


def test_an_unknown_arm_kind_is_reported_rather_than_crashing() -> None:
    problems = _problems("bm25ish", model_fields())
    assert FieldProblem(field="armKind", reason="unknown") in problems


def test_a_missing_arm_kind_is_reported() -> None:
    problems = _problems("", model_fields())
    assert FieldProblem(field="armKind", reason="absent") in problems


def test_an_unknown_schema_version_is_reported() -> None:
    """Plan §3.4.3 — a record from the *future* is the genuinely uninterpretable case."""
    problems = _problems("model", model_fields(benchSchemaVersion=99))
    assert FieldProblem(field="benchSchemaVersion", reason="unknown") in problems


def test_an_older_schema_record_validates_against_the_contract_it_was_written_under(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Plan §3.4.3 / §5 test 3 — the FR-3 case v1.1's 'exclude older schemas' would have deleted.

    A hypothetical field is added at schema 2; the schema-1 record, which never carried it, must
    still validate rather than be quarantined out of every comparison.
    """
    from modelbench.fingerprint import FieldSpec

    schema_2 = {
        kind: {**spec, "hypotheticalNewField": FieldSpec(tier="nonempty")}
        for kind, spec in REQUIRED_BY_SCHEMA[1].items()
    }
    monkeypatch.setitem(REQUIRED_BY_SCHEMA, 2, schema_2)

    assert _problems("model", model_fields()) == []
    assert _problems("model", model_fields(benchSchemaVersion=2)) == [
        FieldProblem(field="hypotheticalNewField", reason="absent")
    ]


@pytest.mark.parametrize("profile", sorted(PROFILE_FIXTURES))
def test_round_trips_through_a_dict(profile: str) -> None:
    arm_kind, _, call_surface = profile.partition(":")
    fp = Fingerprint(
        armKind=arm_kind,
        callSurface=call_surface or None,
        fields=PROFILE_FIXTURES[profile](),
    )
    assert Fingerprint.from_dict(fp.to_dict()) == fp
    assert fp.to_dict()["armKind"] == arm_kind
    assert fp.armProfile == profile
    # A discriminator that survived into `fields` would land in every profile's forbidden set,
    # which is the failure `from_dict` strips both names to prevent.
    assert "armKind" not in fp.fields and "callSurface" not in fp.fields
    assert Fingerprint.from_dict(fp.to_dict()).validate() == []


def test_a_deterministic_record_omits_the_call_surface_rather_than_storing_null() -> None:
    """The stored shape of a surfaceless arm, pinned rather than commented (review P5-2).

    A deterministic arm calls no surface, which is a different fact from "we did not capture
    this" — the one thing `null` means in this record (§3.4.2). So `to_dict` **omits** the key
    rather than writing `null`, and the round-trip test cannot see the difference: `from_dict`
    reads a stored `null` back as the same `None` the omission restores. Writing
    `"callSurface": self.callSurface` unconditionally therefore passed the whole suite, and this
    is the assertion that refuses it — on a decision S2's runner and S3's `load_history` both read
    off disk.
    """
    reference_arm = Fingerprint(
        armKind="deterministic", callSurface=None, fields=deterministic_fields()
    )
    assert "callSurface" not in reference_arm.to_dict()

    # ...and the positive twin, so "omit it" cannot be over-applied into "never write it".
    for surface, fixture in (("chat", model_fields), ("embeddings", embeddings_fields)):
        stored = Fingerprint(armKind="model", callSurface=surface, fields=fixture()).to_dict()
        assert stored["callSurface"] == surface


#: Every `(armKind, callSurface)` a stored record can present `from_dict` with, as a **product**
#: rather than a hand-picked few (review P7-1). `armKind` covers both valid kinds, the missing-key
#: sentinel and an unrecognised value — a migration walks all four — and `callSurface` covers a
#: real surface, the blank sentinel and `null`. **12 shapes.**
ROUND_TRIP_SHAPES = [
    (arm_kind, call_surface)
    for arm_kind in ("model", "deterministic", "", "robot")
    for call_surface in ("chat", "", None)
]


@pytest.mark.parametrize("arm_kind,call_surface", ROUND_TRIP_SHAPES)
def test_the_stored_call_surface_shape_is_total_over_every_record(
    arm_kind: str, call_surface: str | None
) -> None:
    """`from_dict(to_dict(x)) == x`, with the same diagnosis on both sides, for **every** shape —
    invalid ones included, which are the ones that matter here (review P6-1, P7-1).

    `store()` validates before serialising, so this package never writes a record it refused;
    `model-bench migrate` (§3.4.3) is the one writer that serialises records `store()` never
    validated, which is what makes an invalid record writable at all on that path.

    The rule is that the key is omitted for **exactly one** record — a deterministic arm carrying
    no surface, the serialisation image of §3.4.1's "`None` **iff** deterministic". Every
    narrowing of it deletes evidence somewhere on the grid, which is why this asserts the rule and
    not a list of refuted candidates: keying the omission on the **value** launders a model
    record's `null` into an `absent`; on the **arm**, a reference arm's `forbidden` surface into a
    clean record; `is None and armKind != "model"` does the first one arm-kind over; and
    `deterministic and not callSurface` does the second for the blank string. Each of those four
    is one cell of this grid, and the earlier version of this test — two cells, chosen as the two
    candidates its author had tried — passed on the other two.
    """
    fields = deterministic_fields() if arm_kind == "deterministic" else model_fields()
    fp = Fingerprint(armKind=arm_kind, callSurface=call_surface, fields=fields)

    stored = fp.to_dict()
    omitted = arm_kind == "deterministic" and call_surface is None
    assert ("callSurface" in stored) is not omitted
    if not omitted:
        assert stored["callSurface"] == call_surface

    restored = Fingerprint.from_dict(stored)
    assert restored == fp
    assert restored.validate() == fp.validate()


# --- M-4: the contracts are pinned against literals, not against themselves ----------------------

#: Plan §3.4.2's schema-1 `model:chat` field set, **transcribed here by hand** rather than derived
#: from the module under test. Review M-4: the suite parametrized over
#: `REQUIRED_BY_SCHEMA[1]["model:chat"]` and `FORBIDDEN_BY_ARM_PROFILE["deterministic"]`, so
#: deleting an entry deleted its *test case* rather
#: than failing one — dropping `loadedContextLength` gave **230 passed**, three cases silently
#: uncollected and zero failures. A test that parametrizes over the thing it is testing is not a
#: test; the per-field loops below stay, but a shrinking set now fails loudly first.
EXPECTED_MODEL_SCHEMA_1 = {
    "modelKey": "nonempty",
    "modelPublisher": "nonempty",
    "arch": "nonempty",
    "quantization": "nonempty",
    "compatibilityType": "nonempty",
    "maxContextLength": "nonempty",
    "loadedContextLength": "nonempty",
    "modelType": "nonempty",
    "modelCapabilities": "present",
    "modelCapabilitiesPresent": "present",
    "runtimeName": "nonempty",
    "runtimeVersion": "nonempty",
    "residencySource": "nonempty",
    "residentModelsAtStart": "present",
    "residentModelsAtEnd": "present",
    "temperature": "present",
    "maxTokens": "nonempty",
    "packId": "nonempty",
    "packVersion": "nonempty",
    "packContentHash": "nonempty",
    "benchVersion": "nonempty",
    "benchSchemaVersion": "nonempty",
    "pythonVersion": "nonempty",
    "hostOs": "nonempty",
    "startedAt": "nonempty",
    "endedAt": "nonempty",
    "lmStudioAppVersion": "nonempty",
    "kvCacheSetting": "nonempty",
    "hostRamGb": "nonempty",
    "otherResidentWorkloads": "present",
}

#: Plan §3.4.2's schema-1 `model:embeddings` field set — `model:chat`'s 30 minus `runtimeName`,
#: `runtimeVersion`, `temperature` and `maxTokens`, 26 in total. **Transcribed by hand, and
#: deliberately not derived from `EXPECTED_MODEL_SCHEMA_1`**: deriving one literal from the other
#: is the M-4 defect these literals exist to prevent — the production set is already a derivation,
#: and a test that repeats it checks nothing.
EXPECTED_EMBEDDINGS_SCHEMA_1 = {
    "modelKey": "nonempty",
    "modelPublisher": "nonempty",
    "arch": "nonempty",
    "quantization": "nonempty",
    "compatibilityType": "nonempty",
    "maxContextLength": "nonempty",
    "loadedContextLength": "nonempty",
    "modelType": "nonempty",
    "modelCapabilities": "present",
    "modelCapabilitiesPresent": "present",
    "residencySource": "nonempty",
    "residentModelsAtStart": "present",
    "residentModelsAtEnd": "present",
    "packId": "nonempty",
    "packVersion": "nonempty",
    "packContentHash": "nonempty",
    "benchVersion": "nonempty",
    "benchSchemaVersion": "nonempty",
    "pythonVersion": "nonempty",
    "hostOs": "nonempty",
    "startedAt": "nonempty",
    "endedAt": "nonempty",
    "lmStudioAppVersion": "nonempty",
    "kvCacheSetting": "nonempty",
    "hostRamGb": "nonempty",
    "otherResidentWorkloads": "present",
}

#: Plan §3.4.1's schema-1 `deterministic` field set — a deterministic arm is reproducible from
#: `(packContentHash, armParametersHash, benchVersion)` alone, so it carries pack, tool and host
#: identity and nothing else.
EXPECTED_DETERMINISTIC_SCHEMA_1 = {
    "armId": "nonempty",
    "armParametersHash": "nonempty",
    "packId": "nonempty",
    "packVersion": "nonempty",
    "packContentHash": "nonempty",
    "benchVersion": "nonempty",
    "benchSchemaVersion": "nonempty",
    "pythonVersion": "nonempty",
    "hostOs": "nonempty",
    "startedAt": "nonempty",
    "endedAt": "nonempty",
}


#: typed-decision-models plan §3.3's `model:decisions` field set — the embeddings 26 plus
#: §3.3/§3.5's seven candidate fields, plan2 §3.2's two fit fields and plan3 §3.7's
#: `decisionInstanceConfig` (`present`: verbatim, never `None`), 36 in total.
#: **Transcribed by hand**, for the M-4 reason above; not built from
#: `EXPECTED_EMBEDDINGS_SCHEMA_1`. `fitManifestSize` is `present`: it is a count, and a fit
#: manifest of zero inputs is an answer. `fitOutcome`/`fitQualityTarget` are `nonempty`, so the
#: report reads them from the run record and never from the candidate file (plan2 §3.2).
EXPECTED_DECISIONS_SCHEMA_1 = {
    "modelKey": "nonempty",
    "modelPublisher": "nonempty",
    "arch": "nonempty",
    "quantization": "nonempty",
    "compatibilityType": "nonempty",
    "maxContextLength": "nonempty",
    "loadedContextLength": "nonempty",
    "modelType": "nonempty",
    "modelCapabilities": "present",
    "modelCapabilitiesPresent": "present",
    "residencySource": "nonempty",
    "residentModelsAtStart": "present",
    "residentModelsAtEnd": "present",
    "packId": "nonempty",
    "packVersion": "nonempty",
    "packContentHash": "nonempty",
    "benchVersion": "nonempty",
    "benchSchemaVersion": "nonempty",
    "pythonVersion": "nonempty",
    "hostOs": "nonempty",
    "startedAt": "nonempty",
    "endedAt": "nonempty",
    "lmStudioAppVersion": "nonempty",
    "kvCacheSetting": "nonempty",
    "hostRamGb": "nonempty",
    "otherResidentWorkloads": "present",
    "candidateId": "nonempty",
    "candidateContentHash": "nonempty",
    "questionSpecHash": "nonempty",
    "decisionPolicy": "nonempty",
    "fitManifestHash": "nonempty",
    "fitManifestSize": "present",
    "evalSetHash": "nonempty",
    "fitOutcome": "nonempty",
    "fitQualityTarget": "nonempty",
    "decisionInstanceConfig": "present",
}

#: Plan §3.3's `model:handoff` field set — `model:decisions`' 36 plus the twelve flat `handoff*`
#: fields, 48 in total. `handoffTemperature` is `present` for the reason `temperature` is (0.0 is
#: the pinned value); every other hand-off field is `nonempty`, as its chat counterpart is.
EXPECTED_HANDOFF_SCHEMA_1 = {
    "modelKey": "nonempty",
    "modelPublisher": "nonempty",
    "arch": "nonempty",
    "quantization": "nonempty",
    "compatibilityType": "nonempty",
    "maxContextLength": "nonempty",
    "loadedContextLength": "nonempty",
    "modelType": "nonempty",
    "modelCapabilities": "present",
    "modelCapabilitiesPresent": "present",
    "residencySource": "nonempty",
    "residentModelsAtStart": "present",
    "residentModelsAtEnd": "present",
    "packId": "nonempty",
    "packVersion": "nonempty",
    "packContentHash": "nonempty",
    "benchVersion": "nonempty",
    "benchSchemaVersion": "nonempty",
    "pythonVersion": "nonempty",
    "hostOs": "nonempty",
    "startedAt": "nonempty",
    "endedAt": "nonempty",
    "lmStudioAppVersion": "nonempty",
    "kvCacheSetting": "nonempty",
    "hostRamGb": "nonempty",
    "otherResidentWorkloads": "present",
    "candidateId": "nonempty",
    "candidateContentHash": "nonempty",
    "questionSpecHash": "nonempty",
    "decisionPolicy": "nonempty",
    "fitManifestHash": "nonempty",
    "fitManifestSize": "present",
    "evalSetHash": "nonempty",
    "fitOutcome": "nonempty",
    "fitQualityTarget": "nonempty",
    "decisionInstanceConfig": "present",
    "handoffModelKey": "nonempty",
    "handoffModelPublisher": "nonempty",
    "handoffArch": "nonempty",
    "handoffQuantization": "nonempty",
    "handoffCompatibilityType": "nonempty",
    "handoffMaxContextLength": "nonempty",
    "handoffLoadedContextLength": "nonempty",
    "handoffModelType": "nonempty",
    "handoffRuntimeName": "nonempty",
    "handoffRuntimeVersion": "nonempty",
    "handoffTemperature": "present",
    "handoffMaxTokens": "nonempty",
}

#: docs/plans/simple-hosted-key.md §3.4, and two additions to its list: `hostedReplyCount` and
#: `hostedJoinedMessagesCount`.
EXPECTED_HOSTED_SCHEMA_1 = {
    "modelKey": "nonempty",
    "maxTokens": "nonempty",
    "packId": "nonempty",
    "packVersion": "nonempty",
    "packContentHash": "nonempty",
    "benchVersion": "nonempty",
    "benchSchemaVersion": "nonempty",
    "pythonVersion": "nonempty",
    "hostOs": "nonempty",
    "startedAt": "nonempty",
    "endedAt": "nonempty",
    "hostedProvider": "nonempty",
    "hostedModelReported": "nonempty",
    "hostedSettingsSent": "nonempty",
    "hostedSettingsDiffering": "present",
    "hostedInputTokens": "present",
    "hostedOutputTokens": "present",
    "hostedCostNanoUsd": "present",
    "hostedUnknownUsageCalls": "present",
    "hostedPriceVersion": "nonempty",
    "hostedReplyCount": "nonempty",
    "hostedCutOffCount": "present",
    "hostedRefusalCount": "present",
    "hostedJoinedMessagesCount": "present",
    "hostedReproducible": "present",
}


#: The names only the two decision profiles carry, transcribed from plan §3.3 and plan2 §3.2 for
#: the forbidden pins.
DECISION_ONLY = frozenset(
    {
        "candidateId",
        "candidateContentHash",
        "questionSpecHash",
        "decisionPolicy",
        "fitManifestHash",
        "fitManifestSize",
        "evalSetHash",
        "fitOutcome",
        "fitQualityTarget",
        "decisionInstanceConfig",
    }
)
HANDOFF_ONLY = frozenset(
    {
        "handoffModelKey",
        "handoffModelPublisher",
        "handoffArch",
        "handoffQuantization",
        "handoffCompatibilityType",
        "handoffMaxContextLength",
        "handoffLoadedContextLength",
        "handoffModelType",
        "handoffRuntimeName",
        "handoffRuntimeVersion",
        "handoffTemperature",
        "handoffMaxTokens",
    }
)
HOSTED_ONLY = frozenset(name for name in EXPECTED_HOSTED_SCHEMA_1 if name.startswith("hosted"))


@pytest.mark.parametrize(
    "profile,expected",
    [
        ("model:chat", EXPECTED_MODEL_SCHEMA_1),
        ("model:embeddings", EXPECTED_EMBEDDINGS_SCHEMA_1),
        ("model:decisions", EXPECTED_DECISIONS_SCHEMA_1),
        ("model:handoff", EXPECTED_HANDOFF_SCHEMA_1),
        ("model:hosted-chat", EXPECTED_HOSTED_SCHEMA_1),
        ("deterministic", EXPECTED_DETERMINISTIC_SCHEMA_1),
    ],
)
def test_the_required_field_contract_is_pinned_by_name_and_by_tier(profile, expected) -> None:
    """Both halves matter: a field that vanishes and a field whose tier is silently relaxed from
    `nonempty` to `present` are the same defect from a reader's point of view (plan §3.4.2)."""
    actual = {name: spec.tier for name, spec in REQUIRED_BY_SCHEMA[1][profile].items()}
    assert actual == expected


def test_the_schema_map_declares_exactly_the_six_arm_profiles() -> None:
    """typed-decision-models §3.3 adds two profiles, and simple-hosted-key §3.4 one, **to
    schema 1** (purely additive), not a
    schema 2: a bump would make the forbidden mapping, `ARM_KINDS` and `CALL_SURFACES` per-schema.
    """
    assert set(REQUIRED_BY_SCHEMA) == {1}
    assert set(REQUIRED_BY_SCHEMA[1]) == {
        "model:chat",
        "model:embeddings",
        "model:decisions",
        "model:handoff",
        "model:hosted-chat",
        "deterministic",
    }


def test_the_arm_kinds_are_decoupled_from_the_profile_mapping() -> None:
    """§4 S1e Table B's `fingerprint.py:137` row, asserted by value.

    `ARM_KINDS` used to be derived from the forbidden mapping. Re-keying that mapping to profiles
    and leaving the derivation makes the members `{model:chat, model:embeddings, deterministic}`,
    so `armKind == "model"` fails the membership test in `validate()` and **every model record
    returns `FieldProblem("armKind", "unknown")` and refuses on write** — green mapping, dead
    harness. `armKind` keeps its two values; only the mapping key became a profile.
    """
    assert ARM_KINDS == frozenset({"model", "deterministic"})
    assert _problems("model", model_fields()) == []


def test_arm_kind_stays_two_valued_after_the_decision_profiles() -> None:
    """typed-decision-models §3.3 — both new profiles are `armKind == "model"`, so `ARM_KINDS` is
    unchanged. Pinned by value **and** by consequence: a widened set (a `candidate` or `handoff`
    arm kind, the shape a hand-added exception takes) would accept a record no profile can read,
    and that record must still come back `unknown`, never pass the membership check and raise out
    of the profile lookup."""
    assert ARM_KINDS == frozenset({"model", "deterministic"})
    for bogus in ("candidate", "handoff", "decisions"):
        fp = Fingerprint(armKind=bogus, callSurface="decisions", fields=decisions_fields())
        assert fp.validate() == [FieldProblem(field="armKind", reason="unknown")]


def test_the_call_surfaces_are_exactly_the_five_profile_suffixes() -> None:
    """typed-decision-models §3.3 — `decisions` and `handoff` join `chat` and `embeddings`; and
    simple-hosted-key §3.4 — `hosted-chat`. Pinned
    by value and per member by consequence: each surface's own valid record validates, so a
    surface dropped from the set refuses its whole profile as `unknown`."""
    assert CALL_SURFACES == frozenset(
        {"chat", "embeddings", "decisions", "handoff", "hosted-chat"}
    )
    for profile in MODEL_PROFILES:
        assert _profile_problems(profile) == [], profile


def test_the_forbidden_sets_are_pinned_against_literals() -> None:
    """The `deterministic` set is the author's **decision 3**, upheld by the gate: §3.4.1's prose
    ("forbids every model field") and its rationale both cover `modelType`,
    `modelCapabilities` and `modelCapabilitiesPresent`, which its enumeration omitted.

    Deriving the set as `frozenset(_MODEL_SCHEMA_1) - frozenset(_DETERMINISTIC_SCHEMA_1)` is the
    better shape — it cannot go stale when a model field is added at schema 2 — but subtracting the
    three catalog fields from it was **green** (230 passed, three cases uncollected). The decision
    was held in place by nothing but the set-difference expression itself, so a future edit
    following the plan's literal enumeration would have reverted it silently.
    """
    assert FORBIDDEN_BY_ARM_PROFILE["deterministic"] == frozenset(
        set(EXPECTED_HANDOFF_SCHEMA_1) | set(EXPECTED_MODEL_SCHEMA_1) | HOSTED_ONLY
    ) - set(EXPECTED_DETERMINISTIC_SCHEMA_1)
    assert {"modelType", "modelCapabilities", "modelCapabilitiesPresent"} <= (
        FORBIDDEN_BY_ARM_PROFILE["deterministic"]
    )
    assert FORBIDDEN_BY_ARM_PROFILE["model:chat"] == frozenset(
        {"armId", "armParametersHash"} | DECISION_ONLY | HANDOFF_ONLY | HOSTED_ONLY
    )
    # The row the derivation earns its keep on (§3.4.1): nobody wrote these four names down.
    assert FORBIDDEN_BY_ARM_PROFILE["model:embeddings"] == frozenset(
        {"armId", "armParametersHash", "runtimeName", "runtimeVersion", "temperature", "maxTokens"}
        | DECISION_ONLY
        | HANDOFF_ONLY
        | HOSTED_ONLY
    )
    # typed-decision-models §3.3: neither decision profile may carry the chat runtime/sampling
    # four, and a plain decisions record may not name a hand-off model.
    assert FORBIDDEN_BY_ARM_PROFILE["model:decisions"] == frozenset(
        {"armId", "armParametersHash", "runtimeName", "runtimeVersion", "temperature", "maxTokens"}
        | HANDOFF_ONLY
        | HOSTED_ONLY
    )
    assert FORBIDDEN_BY_ARM_PROFILE["model:handoff"] == frozenset(
        {"armId", "armParametersHash", "runtimeName", "runtimeVersion", "temperature", "maxTokens"}
        | HOSTED_ONLY
    )
    # simple-hosted-key §3.4: nothing local answered, and no temperature was sent.
    assert FORBIDDEN_BY_ARM_PROFILE["model:hosted-chat"] == frozenset(
        {"armId", "armParametersHash"}
        | (set(EXPECTED_HANDOFF_SCHEMA_1) | set(EXPECTED_MODEL_SCHEMA_1))
        - set(EXPECTED_HOSTED_SCHEMA_1)
    )
    assert {"temperature", "residentModelsAtStart", "lmStudioAppVersion"} <= (
        FORBIDDEN_BY_ARM_PROFILE["model:hosted-chat"]
    )
    assert FORBIDDEN_BY_ARM_PROFILE["deterministic"] >= DECISION_ONLY | HANDOFF_ONLY
    assert set(FORBIDDEN_BY_ARM_PROFILE) == {
        "model:chat",
        "model:embeddings",
        "model:decisions",
        "model:handoff",
        "model:hosted-chat",
        "deterministic",
    }


# --- n-2: a frozen record whose hash ignores every value ----------------------------------------


def test_two_fingerprints_differing_in_every_value_do_not_collide() -> None:
    """Review n-2 — `__hash__` hashed only the sorted *field names*, so two fingerprints with the
    same keys and entirely different values shared a hash bucket. Correct (equal objects hash
    equal) but degenerate, in a frozen dataclass whose point is identity."""
    a = Fingerprint(armKind="model", callSurface="chat", fields=model_fields())
    b = Fingerprint(
        armKind="model",
        callSurface="chat",
        fields=model_fields(modelKey="other", quantization="Q8_0", hostRamGb=64),
    )
    assert a != b
    assert hash(a) != hash(b)
    assert len({a, b}) == 2
    assert hash(a) == hash(Fingerprint(armKind="model", callSurface="chat", fields=model_fields()))

    # ...and the second discriminator is part of that identity: two records with identical fields
    # but different call surfaces are read against different contracts (§3.4.1).
    embeddings = Fingerprint(armKind="model", callSurface="embeddings", fields=model_fields())
    assert a != embeddings
    assert hash(a) != hash(embeddings)


def test_a_frozen_fingerprint_does_not_share_its_mapping_with_the_caller() -> None:
    """`frozen=True` on a dataclass holding a live `dict` the caller still references is frozen in
    name only (review n-2)."""
    supplied = model_fields()
    fp = Fingerprint(armKind="model", callSurface="chat", fields=supplied)
    supplied["kvCacheSetting"] = ""
    assert fp.get("kvCacheSetting") == "f16"
    assert fp.validate() == []
    with pytest.raises(TypeError):
        fp.fields["kvCacheSetting"] = ""  # type: ignore[index]


def test_the_arm_kind_discriminator_keeps_absent_distinct_from_null() -> None:
    """Review P3-10 — the module's first principle is *"absent is not empty, and `null` is
    neither"*, and §3.4.2's three states are tested for the **fields** but not for the field that
    decides which contract the fields are read against.

    `from_dict` defaults a missing `armKind` to `""`, reported as `absent`; changing that default
    to `None` — reported as `null` — survived all 314 tests. A record with no `armKind` key and one
    that says `"armKind": null` are two different failures: the first was never written, the second
    was written by something that had the value and lost it.
    """
    absent = Fingerprint.from_dict({"benchSchemaVersion": 1})
    assert absent.validate() == [FieldProblem(field="armKind", reason="absent")]

    nulled = Fingerprint.from_dict({"armKind": None, "benchSchemaVersion": 1})
    assert nulled.validate() == [FieldProblem(field="armKind", reason="null")]

    # ...and a value that is neither is the third reason, so none of the three collapses.
    bogus = Fingerprint.from_dict({"armKind": "robot", "benchSchemaVersion": 1})
    assert bogus.validate() == [FieldProblem(field="armKind", reason="unknown")]

    # The second discriminator reads the same way, and review P5-1 is why it now does. A stored
    # model record with no `callSurface` key is one written before the profile existed; one that
    # says `"callSurface": null` was written by something that had the value and lost it. Those
    # are two failures, not one, so `from_dict` reconstructs the missing key as `""` — the same
    # missing-key sentinel it uses for `armKind` — and never as `None`, which is this field's
    # legitimate *deterministic* value and would collapse the two.
    surfaceless = Fingerprint.from_dict({"armKind": "model", "benchSchemaVersion": 1})
    assert surfaceless.callSurface == ""
    assert surfaceless.validate() == [FieldProblem(field="callSurface", reason="absent")]

    lost = Fingerprint.from_dict({"armKind": "model", "callSurface": None, "benchSchemaVersion": 1})
    assert lost.validate() == [FieldProblem(field="callSurface", reason="null")]

    # ...while on a *deterministic* record the missing key is not an absence at all: `None` is
    # that arm's value (§3.4.1, "`None` iff deterministic"), which is what `to_dict` omits, so the
    # sentinel must not reach it — a deterministic record reconstructed with `""` would report its
    # own correct shape as a forbidden surface.
    reference_arm = Fingerprint.from_dict(
        {"armKind": "deterministic", **deterministic_fields()}
    )
    assert reference_arm.callSurface is None
    assert reference_arm.validate() == []


# --------------------------------------------------------------------------------------------
# The discriminator vocabularies, declared in four places (impl review Pass 16, P16-1)
# --------------------------------------------------------------------------------------------
#
# `ArmKind` and `CallSurface` are `Literal` aliases this module declares and never annotates a
# field with — `Fingerprint.armKind`/`.callSurface` are typed `str` on purpose, because
# `validate()` has to be able to *receive* a value outside the set and report it as `unknown`.
# That makes them pure documentation of a closed set, and `lmstudio.py` declares its own
# `CallSurface` besides. Python enforces none of them at runtime, so a member added to or
# dropped from any one copy was invisible: the same shape as `Basis` (Pass 16 §6 P16-1), one
# vocabulary over from it.
#
# The two frozensets are *derived* from `REQUIRED_BY_SCHEMA`'s profile keys and are already
# pinned above, against the same two transcripts. Every declaration is bound to the transcript
# and none to another declaration: two sets authored in one unit agree by construction
# (`AGENTS.md`, "A guard's reach lives in an asserted constant").

#: Transcribed by hand from `docs/plans/small-model-benchmarking.md` §3.4.1 — the two arm kinds
#: and the two call surfaces whose product (minus the deterministic arm's absent surface) is the
#: three `armProfile` keys of schema 1.
_ARM_KINDS_PER_PLAN = {"model", "deterministic"}
_CALL_SURFACES_PER_PLAN = {"chat", "embeddings", "decisions", "handoff", "hosted-chat"}

#: typed-decision-models §3.3: `handoff` is a composite arm, not an LM Studio route, so the adapter
#: never calls it. The adapter's vocabulary is the record's minus that one, transcribed separately
#: rather than computed, so a drift in either is caught against the plan and not against the other.
_ADAPTER_CALL_SURFACES_PER_PLAN = {"chat", "embeddings", "decisions"}


def test_the_discriminator_literals_are_exactly_the_plans_two_vocabularies() -> None:
    """`fingerprint`'s two documentation-only aliases, against §3.4.1's transcript."""
    from typing import get_args

    from modelbench.fingerprint import ArmKind, CallSurface

    assert set(get_args(ArmKind)) == _ARM_KINDS_PER_PLAN
    assert set(get_args(CallSurface)) == _CALL_SURFACES_PER_PLAN


def test_the_adapters_call_surface_literal_is_the_same_vocabulary_as_the_records() -> None:
    """`lmstudio.CallSurface` — the surface `warm_up` dispatches on — against the same
    transcript as the value the fingerprint records.

    The adapter deliberately imports nothing from `modelbench` (it is the one module that talks
    to the outside world), so the two cannot be collapsed onto one home the way `Basis` was;
    they are bound here instead. They must agree: `callSurface` on the stored record is the
    *name of the surface the adapter called*, and if the two vocabularies drift, a record either
    names a surface no adapter can call or an adapter calls a surface no record can name.
    """
    from typing import get_args

    from modelbench.lmstudio import CallSurface as AdapterCallSurface

    assert set(get_args(AdapterCallSurface)) == _ADAPTER_CALL_SURFACES_PER_PLAN
    # Every adapter surface is a surface a record can name; the converse fails exactly for the
    # composite and for a hosted provider's.
    assert _ADAPTER_CALL_SURFACES_PER_PLAN <= _CALL_SURFACES_PER_PLAN
    assert _CALL_SURFACES_PER_PLAN - _ADAPTER_CALL_SURFACES_PER_PLAN == {
        "handoff",
        "hosted-chat",
    }


# --------------------------------------------------------------------------------------------
# Two private field sets `validate()`/`from_dict` branch on (impl review Pass 16, P16-3)
# --------------------------------------------------------------------------------------------
#
# Both reddened on a shrink at the Pass 14 audit and both went green on a **widen**, which is
# what "cleared" meant there: a fixture happened to use the member that was deleted, and nothing
# refused a spurious one. Each is a second declaration of a set that is declared elsewhere too,
# so each is bound to that other declaration here.


def test_the_discriminators_are_exactly_the_fingerprints_non_field_attributes() -> None:
    """`_DISCRIMINATORS` is what `from_dict` strips out of `fields`, and the reason it strips
    them is structural: a discriminator left in `fields` is a member of no profile's required
    set and therefore lands in **every** profile's forbidden set. So the set is not a choice —
    it is exactly `Fingerprint`'s own attributes other than `fields`, which is the independent
    declaration bound here.

    Both halves of that sentence are asserted, because the second is what makes the first true:
    a name that *is* in some required set does not belong here, and stripping it would delete a
    required field from every record on read.
    """
    import dataclasses

    from modelbench.fingerprint import _DISCRIMINATORS

    attributes = {f.name for f in dataclasses.fields(Fingerprint)} - {"fields"}
    assert set(_DISCRIMINATORS) == attributes
    for name in _DISCRIMINATORS:
        for profile, required in REQUIRED_BY_SCHEMA[1].items():
            assert name not in required, f"{name} is required by {profile}; it is not a stripper"


def test_the_residency_fields_are_exactly_the_schemas_residency_snapshot_fields() -> None:
    """`_RESIDENCY_FIELDS` selects which required fields get `_residency_problems`' element-shape
    check on top of the `present` tier (§3.4.4a), and the schema is the other declaration of
    that set: a residency snapshot is a `residentModelsAt<phase>` field and nothing else is.

    The widen is the direction that was open, and it is not inert. Adding a *real* schema field
    here — `temperature`, say — runs the element-shape check over a float and reports a valid
    record as malformed; adding a name the schema does not carry is dead code that reads as
    coverage. Both redden here now.
    """
    from modelbench.fingerprint import _MODEL_CHAT_SCHEMA_1, _RESIDENCY_FIELDS

    assert _RESIDENCY_FIELDS == frozenset(
        name for name in _MODEL_CHAT_SCHEMA_1 if name.startswith("residentModelsAt")
    )
    # …and the join key is real: every one of them is a `present`-tier field, because `[]` is the
    # correct value on a clean box and `nonempty` would refuse it.
    for name in _RESIDENCY_FIELDS:
        assert _MODEL_CHAT_SCHEMA_1[name].tier == "present"
