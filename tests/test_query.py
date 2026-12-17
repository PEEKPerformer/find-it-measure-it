"""Fast tests for fimi.query (no data access)."""
import json

import pytest

from fimi import query as Q


def test_sponsor_example_parses_exactly():
    spec = Q.parse("Find Cu-rich regions with notable surface relief and recommend where to measure roughness")
    d = spec.to_dict()
    crit = {(c["quantity"], c["relation"], c.get("material"), c.get("value"), c["unit"]) for c in d["criteria"]}
    assert ("material", "is", "cu_rich", None, "none") in crit
    assert ("relief", "gt", None, 0.75, "quantile") in crit
    assert d["goal"]["measurement"] == "roughness"
    assert not d["clarification_needed"]


def test_round_trip_and_schema_valid():
    spec = Q.parse("brass pits deeper than 0.2 um, rank deepest first, 15 minutes, max 3 sites")
    d = spec.to_dict()
    assert Q.QuerySpec.from_dict(json.loads(spec.to_json())).to_dict() == d
    assert Q.schema_errors(d) == []
    assert d["constraints"]["time_budget_min"] == 15
    assert d["constraints"]["max_sites"] == 3
    depth = [c for c in d["criteria"] if c["quantity"] == "depth"][0]
    assert depth["unit"] == "nm" and abs(depth["value"] - 200) < 1e-6


def test_from_dict_is_strict():
    d = Q.parse("rough areas on brass").to_dict()
    d["bogus"] = 1
    with pytest.raises(ValueError):
        Q.QuerySpec.from_dict(d)


@pytest.mark.parametrize("text,reason", [
    ("tell me a joke", "out_of_scope"),
    ("Find Cu-rich regions that are also Zn-rich", "contradictory"),
])
def test_clarification(text, reason):
    spec = Q.parse(text)
    assert spec.clarification_needed and spec.clarification_reason == reason


def test_negation_and_units():
    d = Q.parse("polymer domains that are not soft, taller than 0.05 um").to_dict()
    mats = [c for c in d["criteria"] if c["quantity"] == "material"]
    assert mats and mats[0]["relation"] == "is_not"
    h = [c for c in d["criteria"] if c["quantity"] == "height"][0]
    assert abs(h["value"] - 50) < 1e-6 and h["unit"] == "nm"


def test_typo_tolerance():
    spec = Q.parse("find cu-rich regoins with notable surfce relief, recomend where to measure rougness")
    assert spec.goal.measurement == "roughness"
    assert any(c.quantity == "relief" for c in spec.criteria)


def test_few_shot_examples_parse_exactly():
    for text, gold in Q.FEW_SHOT:
        g = Q.QuerySpec.from_dict({**Q.default_spec_dict(), **gold})
        assert Q.compare_specs(Q.parse(text), g)["exact"], text


def test_llm_prompt_and_validator():
    msgs = Q.render_llm_messages("Find rough beta areas")
    assert msgs[0]["role"] == "system" and "JSON" in msgs[0]["content"]
    good = Q.parse("Find rough beta areas").to_dict()
    raw = "Here you go:\n```json\n" + json.dumps(good) + "\n```"
    spec, repairs, errs = Q.validate_llm_output(raw)
    assert spec is not None and not errs
    # enum synonym + unit repair + unknown key dropped
    bad = json.loads(json.dumps(good))
    bad["criteria"].append({"quantity": "depth", "relation": ">", "value": 0.1, "unit": "um"})
    bad["extra"] = 1
    spec, repairs, errs = Q.validate_llm_output(bad)
    assert spec is not None, errs
    dep = [c for c in spec.criteria if c.quantity == "depth"][0]
    assert dep.relation == "gt" and abs(dep.value - 100) < 1e-6
    assert any("extra" in r for r in repairs)
    spec, _, errs = Q.validate_llm_output("not json at all")
    assert spec is None and errs


def test_llm_backend_requires_callable_and_falls_back():
    with pytest.raises(ValueError):
        Q.parse("rough areas", backend="llm")
    spec = Q.parse("rough areas on brass", backend="llm", llm=lambda msgs: "garbage", fallback="rules")
    assert spec.scope.sample == "brass"


def test_schema_file_matches_code():
    from pathlib import Path
    p = Path(Q.SCHEMA_PATH)
    assert p.exists()
    assert json.loads(p.read_text()) == Q.json_schema()


# ----------------------------------------------------------------------------- defects found by the demo

BROAD_STEP = "Plan AFM line profiles to measure the step height of the raised region in the broad polymer field"


def test_raised_region_is_captured_as_a_kind_criterion():
    """The phrase used to be dropped: criteria [] and a ranking led by the matrix."""
    s, tr = Q.parse_rules(BROAD_STEP, return_trace=True)
    assert not s.clarification_needed
    assert (s.scope.sample, s.scope.field, s.goal.measurement) == ("polymer", "broad", "step_height")
    assert [(c.quantity, c.relation, c.kind) for c in s.criteria] == [("kind", "is", "step")]
    assert any("raised region" in n for n in tr.notes)
    assert Q.validate(s) == []
    for phrase in ("the elevated area", "the raised patch", "raised regions", "the raised film region", "an elevated plateau"):
        s2 = Q.parse_rules(f"Measure the step height of {phrase} on the polymer broad field")
        assert [(c.quantity, c.relation, c.kind) for c in s2.criteria] == [("kind", "is", "step")], phrase
    s3 = Q.parse_rules("Find soft domains on the polymer broad field, excluding the raised region")
    assert ("kind", "is_not", "step") in [(c.quantity, c.relation, c.kind) for c in s3.criteria]
    # "raised" as a description of something else is not a region, and a named step is not counted twice
    s4 = Q.parse_rules("In the wire, are the filaments topographically raised? Plan line profiles across 3 of them.")
    assert [c.kind for c in s4.criteria if c.quantity == "kind"] == ["filament"]
    s5 = Q.parse_rules("Profile the step edge of the raised region in the broad polymer field")
    assert [c.kind for c in s5.criteria if c.quantity == "kind"] == ["step"]


def test_refusal_text_is_vendor_neutral():
    for text in ("Measure the grain orientation of the beta phase with EBSD", "Run XRD on the wire filaments",
                 "What is the Vickers hardness of the alpha phase?"):
        s = Q.parse_rules(text)
        assert s.clarification_needed and s.clarification_reason == "unsupported_measurement", text
        q = s.clarification_question
        assert q.endswith("?") and "cannot measure" in q
        assert "fusionscope" not in q.lower() and "quantum design" not in q.lower()
        assert "This instrument (SEM with BSD, EDS and an in-situ AFM)" in q
    # whatever backend wrote the question (the LLM prompt and its few-shot examples name the product)
    spec = Q.QuerySpec(clarification_needed=True, clarification_reason="unsupported_measurement",
                       clarification_question="The FusionScope cannot do X-ray diffraction. Sorry: the Quantum Design "
                                              "FusionScope has no XRD. Would EDS help?")
    for q in (Q.normalize(spec).clarification_question, spec.to_dict()["clarification_question"],
              Q.QuerySpec.from_dict(spec.to_dict()).clarification_question):
        assert q == "This instrument cannot do X-ray diffraction. Sorry: this instrument has no XRD. Would EDS help?"
    for _, gold in Q.FEW_SHOT:
        q = Q.QuerySpec.from_dict(gold).clarification_question or ""
        assert "fusionscope" not in q.lower()
    assert Q.vendor_neutral(None) is None and Q.vendor_neutral("Which field did you mean?") == "Which field did you mean?"
