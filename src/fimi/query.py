"""Natural-language measurement requests -> a strict, JSON-serializable `QuerySpec`.

Task 3 of problem 1.22: "Find Cu-rich regions with notable surface relief and recommend where to
measure roughness". The request is mapped to a small structured query, not matched as a string;
`fimi.planner` executes the query against the feature table and plans measurements.

    from fimi.query import parse, QuerySpec
    spec = parse("Find Cu-rich regions with notable surface relief and recommend where to measure roughness")
    spec.to_json()            # canonical JSON, validates against schemas/query_spec.schema.json

Three pieces:

* `QuerySpec` (+ `Criterion`, `Scope`, `Goal`, `Constraints`, `Ranking`): the language. Every field is an
  enumeration or a number with a fixed unit, so a language model can be asked to emit exactly this JSON.
  `json_schema()` is the published schema (schemas/query_spec.schema.json). `normalize()` puts a spec into
  canonical form (sorted criteria, defaults filled, a clarification spec reset to defaults) so two specs
  can be compared field by field.
* `parse(text, backend="rules" | "llm")`: the rule/grammar baseline (`parse_rules`) and an LLM backend
  that takes any `complete(messages) -> str` callable. No network call is made by this module.
  `render_llm_messages(text)` renders the system prompt + schema + few-shot examples;
  `validate_llm_output(raw)` repairs or rejects what a model returns.
* Field-level comparison (`compare_specs`) used by scripts/make_query_benchmark.py.

Conventions the parser and the LLM prompt share (also stated in the schema descriptions):

* Units are canonical per quantity: heights, depths, relief and roughness in nm; sizes in um; areas in
  um^2; Zn fraction as a fraction 0-1; stiffness/adhesion as a ratio to the surrounding matrix; slope in
  degrees. "0.2 um deep" becomes depth > 200 nm.
* Vague adjectives become field-relative quantiles (unit "quantile"): notable/high/large/rough/deep/
  tall/significant -> 0.75; very/most/extreme/strongly -> 0.9; low/small/smooth/shallow/flat -> 0.25
  (relation lt); very low/smoothest -> 0.1. Quantiles are taken over the candidate features of the
  field, so they do not depend on an uncalibrated height scale.
* Scope: the sample named, else implied by a sample-specific material or kind (soft/stiff phase ->
  polymer; Zn-rich -> brass; Nb-/Sn-rich, filament -> wire), else "any". Cu-rich exists in brass (alpha
  phase) and in the wire (Cu matrix), so it does not imply a sample. Field is "any" unless named.
* A request that cannot be mapped sets clarification_needed with a reason; every other field is then
  reset to its default.
"""
from __future__ import annotations

import copy
import difflib
import json
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable

SCHEMA_VERSION = "1.0"
ROOT = Path(__file__).resolve().parents[2]
SCHEMA_PATH = ROOT / "schemas" / "query_spec.schema.json"

# ----------------------------------------------------------------------------- enumerations

SAMPLES = ["any", "brass", "polymer", "wire"]
FIELDS = ["any", "main", "fine", "broad", "60um"]
SAMPLE_FIELDS = {"brass": ["main"], "polymer": ["fine", "broad"], "wire": ["60um"]}

QUANTITIES = [
    "material",         # categorical, uses `material`
    "kind",             # categorical, uses `kind`
    "contrast_cause",   # categorical, uses `cause`
    "relief",           # |height| above/below local background, nm
    "height",           # signed height above local background (protrusion positive), nm
    "depth",            # depth below local background (depression positive), nm
    "roughness",        # areal RMS roughness Sq, nm (window = goal.scale_um or the planner default)
    "slope",            # surface slope, degrees
    "size",             # equivalent diameter, um
    "area",             # um^2
    "elongation",       # aspect ratio (major/minor axis), >= 1
    "zn_fraction",      # EDS Zn K / (Cu K + Zn K), 0-1 (brass)
    "stiffness_ratio",  # FIRE stiffness relative to matrix (polymer)
    "adhesion_ratio",   # FIRE adhesion relative to matrix (polymer)
]
CATEGORICAL = {"material": "material", "kind": "kind", "contrast_cause": "cause"}
CANONICAL_UNIT = {
    "relief": "nm", "height": "nm", "depth": "nm", "roughness": "nm", "slope": "deg", "size": "um",
    "area": "um2", "elongation": "ratio", "zn_fraction": "fraction", "stiffness_ratio": "ratio",
    "adhesion_ratio": "ratio", "material": "none", "kind": "none", "contrast_cause": "none",
}
RELATIONS = ["gt", "lt", "between", "is", "is_not"]
UNITS = ["none", "nm", "um", "um2", "deg", "ratio", "fraction", "quantile"]
STRENGTHS = ["required", "preferred"]

MATERIALS = [
    "cu_rich",           # brass alpha phase (lower Zn); wire Cu matrix/stabilizer
    "zn_rich",           # brass beta phase
    "nb_rich",           # wire Nb(-Sn) filaments / barrier
    "sn_rich",           # wire Sn-bearing (reacted) regions
    "soft_phase",        # polymer: low FIRE stiffness domains (which polymer they are is NOT determined)
    "stiff_phase",       # polymer: stiffer matrix (which polymer it is is NOT determined)
    "foreign_particle",  # brass Pb / Mn-P-S / Fe-Mn particles; polymer debris on the film
]
MATERIAL_SAMPLES = {
    "cu_rich": ["brass", "wire"], "zn_rich": ["brass"], "nb_rich": ["wire"], "sn_rich": ["wire"],
    "soft_phase": ["polymer"], "stiff_phase": ["polymer"], "foreign_particle": ["brass", "polymer"],
}
KINDS = ["pit", "inclusion", "particle", "scratch", "domain", "phase_region", "boundary", "protrusion",
         "filament", "plateau", "step"]
KIND_SAMPLES = {"filament": ["wire"], "plateau": ["wire"], "domain": ["polymer"]}
CAUSES = ["topography", "composition", "both", "undetermined"]

MEASUREMENTS = [
    "roughness",         # AFM areal roughness (Sq) at a stated window
    "step_height",       # AFM height/depth of a feature or step (line profiles or a small scan)
    "composition",       # EDS point spectra / small maps to confirm a phase or element
    "stiffness",         # FIRE stiffness/adhesion mapping
    "high_res_imaging",  # higher-magnification SE/BSD frames
    "registration",      # measurements that tighten cross-modal registration (landmarks)
    "locate_only",       # find and rank, no measurement requested
]
INSTRUMENTS = ["afm", "eds", "se", "bsd"]
COVERAGES = ["any", "within_afm", "outside_afm"]
ORDER_BY = ["match_probability", "property_value", "information_per_time", "size"]
CLARIFICATION_REASONS = [
    "out_of_scope",             # not a feature-finding/measurement request for this instrument
    "unknown_sample",           # a sample that is not in the dataset (steel, graphene, ...)
    "unsupported_measurement",  # a measurement the instrument cannot make (XRD, EBSD, hardness, ...)
    "property_not_available",   # a property that does not exist for the named sample
    "contradictory",            # criteria that cannot all hold
    "ambiguous",                # no criterion, kind or goal could be identified
]

QUANTILE_WORDS = {"high": 0.75, "very_high": 0.9, "low": 0.25, "very_low": 0.1, "mid": 0.5}


# ----------------------------------------------------------------------------- dataclasses

@dataclass
class Criterion:
    quantity: str
    relation: str
    value: float | None = None
    value_max: float | None = None
    unit: str = "none"
    material: str | None = None
    kind: str | None = None
    cause: str | None = None
    strength: str = "required"

    def key(self) -> tuple:
        """Order-insensitive identity used for comparison and sorting."""
        r = lambda v: None if v is None else round(float(v), 4)
        return (self.quantity, self.relation, r(self.value), r(self.value_max), self.unit,
                self.material or "", self.kind or "", self.cause or "", self.strength)

    def describe(self) -> str:
        neg = self.relation == "is_not"
        if self.quantity in CATEGORICAL:
            v = getattr(self, CATEGORICAL[self.quantity])
            return f"{self.quantity} {'is not' if neg else 'is'} {v}" + (" (preferred)" if self.strength == "preferred" else "")
        if self.unit == "quantile":
            if self.relation == "between":
                s = f"{self.quantity} between field quantiles {self.value:g}-{self.value_max:g}"
            else:
                s = f"{self.quantity} {'above' if self.relation == 'gt' else 'below'} the field's {100 * self.value:.0f}th percentile"
        elif self.relation == "between":
            s = f"{self.quantity} between {self.value:g} and {self.value_max:g} {self.unit}"
        else:
            s = f"{self.quantity} {'>' if self.relation == 'gt' else '<'} {self.value:g} {self.unit}"
        return s + (" (preferred)" if self.strength == "preferred" else "")


@dataclass
class Scope:
    sample: str = "any"
    field: str = "any"


@dataclass
class Goal:
    measurement: str = "locate_only"
    scale_um: float | None = None


@dataclass
class Constraints:
    time_budget_min: float | None = None
    max_sites: int | None = None
    min_confidence: float | None = None
    coverage: str = "any"
    exclude_instruments: list[str] = field(default_factory=list)
    avoid_remeasure: bool = True


@dataclass
class Ranking:
    order_by: str = "match_probability"
    quantity: str | None = None


@dataclass
class QuerySpec:
    scope: Scope = field(default_factory=Scope)
    criteria: list[Criterion] = field(default_factory=list)
    goal: Goal = field(default_factory=Goal)
    constraints: Constraints = field(default_factory=Constraints)
    ranking: Ranking = field(default_factory=Ranking)
    clarification_needed: bool = False
    clarification_reason: str | None = None
    clarification_question: str | None = None
    schema_version: str = SCHEMA_VERSION

    # -- serialization
    def to_dict(self) -> dict:
        d = asdict(normalize(self))
        order = ["schema_version", "clarification_needed", "clarification_reason", "clarification_question",
                 "scope", "criteria", "goal", "constraints", "ranking"]
        return {k: d[k] for k in order}

    def to_json(self, indent: int | None = None) -> str:
        return json.dumps(self.to_dict(), indent=indent, ensure_ascii=False)

    @classmethod
    def from_dict(cls, d: dict) -> "QuerySpec":
        """Strict constructor: unknown keys raise; missing keys take defaults; then normalize and
        validate. Use `validate_llm_output` for lenient repair of model output."""
        d = dict(d)
        allowed = {"schema_version", "clarification_needed", "clarification_reason", "clarification_question",
                   "scope", "criteria", "goal", "constraints", "ranking"}
        extra = set(d) - allowed
        if extra:
            raise ValueError(f"unknown top-level keys: {sorted(extra)}")
        spec = cls(
            scope=Scope(**_check_keys(d.get("scope") or {}, Scope, "scope")),
            criteria=[Criterion(**_check_keys(c, Criterion, "criterion")) for c in (d.get("criteria") or [])],
            goal=Goal(**_check_keys(d.get("goal") or {}, Goal, "goal")),
            constraints=Constraints(**_check_keys(d.get("constraints") or {}, Constraints, "constraints")),
            ranking=Ranking(**_check_keys(d.get("ranking") or {}, Ranking, "ranking")),
            clarification_needed=bool(d.get("clarification_needed", False)),
            clarification_reason=d.get("clarification_reason"),
            clarification_question=d.get("clarification_question"),
            schema_version=d.get("schema_version", SCHEMA_VERSION),
        )
        spec = normalize(spec)
        errs = validate(spec)
        if errs:
            raise ValueError("invalid QuerySpec: " + "; ".join(errs))
        return spec

    @classmethod
    def from_json(cls, s: str) -> "QuerySpec":
        return cls.from_dict(json.loads(s))

    def summary(self) -> str:
        if self.clarification_needed:
            return f"CLARIFICATION NEEDED ({self.clarification_reason}): {self.clarification_question or ''}"
        parts = [f"scope={self.scope.sample}/{self.scope.field}"]
        parts += [c.describe() for c in self.criteria]
        g = self.goal.measurement + (f" @ {self.goal.scale_um:g} um" if self.goal.scale_um else "")
        parts.append(f"goal={g}")
        c = self.constraints
        if c.time_budget_min is not None:
            parts.append(f"budget={c.time_budget_min:g} min")
        if c.max_sites is not None:
            parts.append(f"max_sites={c.max_sites}")
        if c.min_confidence is not None:
            parts.append(f"min_conf={c.min_confidence:g}")
        if c.coverage != "any":
            parts.append(f"coverage={c.coverage}")
        if c.exclude_instruments:
            parts.append("exclude=" + ",".join(c.exclude_instruments))
        if not c.avoid_remeasure:
            parts.append("remeasure allowed")
        if self.ranking.order_by != "match_probability":
            parts.append(f"rank={self.ranking.order_by}" + (f":{self.ranking.quantity}" if self.ranking.quantity else ""))
        return "; ".join(parts)


def _check_keys(d: dict, cls, what: str) -> dict:
    names = set(cls.__dataclass_fields__)
    extra = set(d) - names
    if extra:
        raise ValueError(f"unknown {what} keys: {sorted(extra)}")
    return d


_PRODUCT = re.compile(r"\b(?:(the|this|a|an)\s+)?(?:Quantum\s+Design(?:'s)?\s+)?Fusion\s?Scope(?:\s+SEM/BSD/EDS/AFM)?", re.I)


def vendor_neutral(text: str | None) -> str | None:
    """Text shown to the user without the instrument's product or maker name: "The FusionScope cannot ..." ->
    "This instrument cannot ...". Applied to every clarification question in `normalize`, so it holds for the
    rule parser and for the LLM backends alike (their prompt and few-shot examples name the product)."""
    if not text:
        return text

    def sub(m):
        start = m.start() == 0 or text[:m.start()].rstrip()[-1:] in ".!?"
        return "This instrument" if start else "this instrument"
    return _PRODUCT.sub(sub, text)


def normalize(spec: QuerySpec) -> QuerySpec:
    """Canonical form: floats rounded, criteria sorted and de-duplicated, sample implied by material or
    kind when unambiguous, lists sorted, and a clarification spec reset to defaults (its question made
    vendor-neutral)."""
    s = copy.deepcopy(spec)
    if s.clarification_needed:
        return QuerySpec(clarification_needed=True, clarification_reason=s.clarification_reason,
                         clarification_question=vendor_neutral(s.clarification_question))
    s.clarification_reason = None
    s.clarification_question = None
    crit = []
    seen = set()
    for c in s.criteria:
        c = copy.deepcopy(c)
        for a in ("value", "value_max"):
            v = getattr(c, a)
            if v is not None:
                setattr(c, a, round(float(v), 4))
        if c.quantity in CATEGORICAL:
            c.unit, c.value, c.value_max = "none", None, None
            for other in set(CATEGORICAL.values()) - {CATEGORICAL[c.quantity]}:
                setattr(c, other, None)
        else:
            c.material = c.kind = c.cause = None
            if c.relation != "between":
                c.value_max = None
            elif c.value is not None and c.value_max is not None and c.value > c.value_max:
                c.value, c.value_max = c.value_max, c.value
        k = c.key()
        if k not in seen:
            seen.add(k)
            crit.append(c)
    s.criteria = sorted(crit, key=lambda c: tuple("" if v is None else str(v) for v in c.key()))
    if s.scope.sample == "any":
        implied = implied_samples(s.criteria)
        if len(implied) == 1:
            s.scope.sample = next(iter(implied))
    if s.goal.scale_um is not None:
        s.goal.scale_um = round(float(s.goal.scale_um), 4)
    c = s.constraints
    if c.time_budget_min is not None:
        c.time_budget_min = round(float(c.time_budget_min), 4)
    if c.max_sites is not None:
        c.max_sites = int(c.max_sites)
    if c.min_confidence is not None:
        c.min_confidence = round(float(c.min_confidence), 4)
    c.exclude_instruments = sorted(set(c.exclude_instruments))
    if s.ranking.order_by != "property_value":
        s.ranking.quantity = None
    return s


def implied_samples(criteria: Iterable[Criterion]) -> set[str]:
    """Samples compatible with every positive material/kind criterion (empty set = no restriction)."""
    allowed: set[str] | None = None
    for c in criteria:
        if c.relation != "is":
            continue
        opts = None
        if c.quantity == "material" and c.material in MATERIAL_SAMPLES:
            opts = set(MATERIAL_SAMPLES[c.material])
        elif c.quantity == "kind" and c.kind in KIND_SAMPLES:
            opts = set(KIND_SAMPLES[c.kind])
        if opts is not None:
            allowed = opts if allowed is None else allowed & opts
    return allowed or set()


def validate(spec: QuerySpec) -> list[str]:
    """Semantic validation beyond the JSON schema. Returns a list of problems (empty = valid)."""
    e = []
    if spec.schema_version != SCHEMA_VERSION:
        e.append(f"schema_version {spec.schema_version!r} != {SCHEMA_VERSION}")
    if spec.clarification_needed:
        if spec.clarification_reason not in CLARIFICATION_REASONS:
            e.append(f"clarification_reason {spec.clarification_reason!r} not in {CLARIFICATION_REASONS}")
        return e
    if spec.scope.sample not in SAMPLES:
        e.append(f"scope.sample {spec.scope.sample!r}")
    if spec.scope.field not in FIELDS:
        e.append(f"scope.field {spec.scope.field!r}")
    elif spec.scope.field != "any" and spec.scope.sample != "any" and spec.scope.field not in SAMPLE_FIELDS[spec.scope.sample]:
        e.append(f"field {spec.scope.field!r} does not belong to sample {spec.scope.sample!r}")
    for i, c in enumerate(spec.criteria):
        p = f"criteria[{i}]"
        if c.quantity not in QUANTITIES:
            e.append(f"{p}.quantity {c.quantity!r}")
            continue
        if c.relation not in RELATIONS:
            e.append(f"{p}.relation {c.relation!r}")
        if c.strength not in STRENGTHS:
            e.append(f"{p}.strength {c.strength!r}")
        if c.quantity in CATEGORICAL:
            v = getattr(c, CATEGORICAL[c.quantity])
            vocab = {"material": MATERIALS, "kind": KINDS, "cause": CAUSES}[CATEGORICAL[c.quantity]]
            if v not in vocab:
                e.append(f"{p}.{CATEGORICAL[c.quantity]} {v!r} not in {vocab}")
            if c.relation not in ("is", "is_not"):
                e.append(f"{p}: categorical quantity needs relation is/is_not")
        else:
            if c.relation not in ("gt", "lt", "between"):
                e.append(f"{p}: numeric quantity needs relation gt/lt/between")
            if c.value is None:
                e.append(f"{p}.value missing")
            if c.relation == "between" and c.value_max is None:
                e.append(f"{p}.value_max missing for between")
            if c.unit not in (CANONICAL_UNIT[c.quantity], "quantile"):
                e.append(f"{p}.unit {c.unit!r}: {c.quantity} takes {CANONICAL_UNIT[c.quantity]!r} or 'quantile'")
            if c.unit == "quantile":
                for v in (c.value, c.value_max):
                    if v is not None and not (0.0 <= v <= 1.0):
                        e.append(f"{p}: quantile {v} outside [0, 1]")
    if spec.goal.measurement not in MEASUREMENTS:
        e.append(f"goal.measurement {spec.goal.measurement!r}")
    if spec.goal.scale_um is not None and not (0 < spec.goal.scale_um <= 200):
        e.append(f"goal.scale_um {spec.goal.scale_um} outside (0, 200]")
    c = spec.constraints
    if c.time_budget_min is not None and not (0 < c.time_budget_min <= 24 * 60):
        e.append(f"constraints.time_budget_min {c.time_budget_min}")
    if c.max_sites is not None and not (1 <= c.max_sites <= 100):
        e.append(f"constraints.max_sites {c.max_sites}")
    if c.min_confidence is not None and not (0 <= c.min_confidence <= 1):
        e.append(f"constraints.min_confidence {c.min_confidence}")
    if c.coverage not in COVERAGES:
        e.append(f"constraints.coverage {c.coverage!r}")
    for ins in c.exclude_instruments:
        if ins not in INSTRUMENTS:
            e.append(f"constraints.exclude_instruments {ins!r}")
    if set(c.exclude_instruments) >= set(INSTRUMENTS):
        e.append("every instrument excluded")
    if spec.ranking.order_by not in ORDER_BY:
        e.append(f"ranking.order_by {spec.ranking.order_by!r}")
    if spec.ranking.order_by == "property_value" and spec.ranking.quantity not in QUANTITIES:
        e.append(f"ranking.quantity {spec.ranking.quantity!r} required for property_value")
    return e


def semantic_conflicts(spec: QuerySpec) -> tuple[str | None, str | None]:
    """(reason, question) if the spec is well-formed but cannot be satisfied, else (None, None)."""
    pos = {}
    for c in spec.criteria:
        if c.quantity == "material" and c.relation == "is":
            pos.setdefault("material", set()).add(c.material)
    mats = pos.get("material", set())
    exclusive = [{"cu_rich", "zn_rich"}, {"soft_phase", "stiff_phase"}, {"cu_rich", "nb_rich"}]
    for pair in exclusive:
        if pair <= mats:
            a, b = sorted(pair)
            return "contradictory", f"A region cannot be both {a} and {b}; which did you mean?"
    for c in spec.criteria:
        if c.quantity == "material" and c.relation == "is" and spec.scope.sample != "any":
            if spec.scope.sample not in MATERIAL_SAMPLES.get(c.material, SAMPLES):
                return "property_not_available", (f"{c.material} is not defined for the {spec.scope.sample} sample; "
                                                  f"it exists in {', '.join(MATERIAL_SAMPLES[c.material])}.")
        if c.quantity == "kind" and c.relation == "is" and spec.scope.sample != "any":
            if c.kind in KIND_SAMPLES and spec.scope.sample not in KIND_SAMPLES[c.kind]:
                return "property_not_available", f"{c.kind} features exist only in {', '.join(KIND_SAMPLES[c.kind])}."
    if spec.scope.sample == "any":
        mats_all = [c for c in spec.criteria if c.relation == "is" and c.quantity in ("material", "kind")]
        if mats_all and not implied_samples(mats_all) and any(
                (c.quantity == "material" and c.material in MATERIAL_SAMPLES) or (c.quantity == "kind" and c.kind in KIND_SAMPLES)
                for c in mats_all):
            sets = []
            for c in mats_all:
                if c.quantity == "material" and c.material in MATERIAL_SAMPLES:
                    sets.append(set(MATERIAL_SAMPLES[c.material]))
                if c.quantity == "kind" and c.kind in KIND_SAMPLES:
                    sets.append(set(KIND_SAMPLES[c.kind]))
            if len(sets) > 1 and not set.intersection(*sets):
                return "contradictory", "The materials/features named do not occur together in any one sample."
    by_q: dict[str, list[Criterion]] = {}
    for c in spec.criteria:
        if c.quantity not in CATEGORICAL and c.strength == "required":
            by_q.setdefault((c.quantity, c.unit), []).append(c)
    for (q, unit), cs in by_q.items():
        lo, hi = -float("inf"), float("inf")
        for c in cs:
            if c.relation == "gt":
                lo = max(lo, c.value)
            elif c.relation == "lt":
                hi = min(hi, c.value)
            elif c.relation == "between":
                lo, hi = max(lo, c.value), min(hi, c.value_max)
        if lo >= hi:
            return "contradictory", f"No value of {q} satisfies all the limits given ({lo:g} .. {hi:g} {unit})."
    cats = {}
    for c in spec.criteria:
        if c.quantity in CATEGORICAL:
            v = getattr(c, CATEGORICAL[c.quantity])
            cats.setdefault((c.quantity, v), set()).add(c.relation)
    for (q, v), rels in cats.items():
        if {"is", "is_not"} <= rels:
            return "contradictory", f"{q} both is and is not {v}."
    return None, None


# ----------------------------------------------------------------------------- JSON schema

def json_schema() -> dict:
    """The published JSON Schema (draft 2020-12). Semantic rules that a schema cannot express (unit per
    quantity, between needs value_max, clarification resets) are in the descriptions and in
    `validate()`."""
    num_or_null = {"type": ["number", "null"]}
    crit = {
        "type": "object",
        "additionalProperties": False,
        "required": ["quantity", "relation", "value", "value_max", "unit", "material", "kind", "cause", "strength"],
        "description": ("One condition a feature must meet. Criteria are combined with AND. Categorical quantities "
                        "(material, kind, contrast_cause) use relation is/is_not, unit 'none', value/value_max null, "
                        "and fill exactly one of material/kind/cause. Numeric quantities use relation gt/lt/between, "
                        "fill value (and value_max for between), and use either the quantity's canonical unit "
                        f"{json.dumps({k: v for k, v in CANONICAL_UNIT.items() if v != 'none'})} or 'quantile'. "
                        "Convert units: 0.2 um of depth is value 200 with unit nm. Vague adjectives become quantiles "
                        "of the field's features: notable/high/large/rough/deep/tall/significant/pronounced -> gt 0.75; "
                        "very/most/extreme -> gt 0.9; low/small/smooth/shallow/flat/little -> lt 0.25; very low/smoothest "
                        "-> lt 0.1. A negated material or kind ('not Cu-rich', 'excluding scratches') uses is_not; a "
                        "negated comparison flips gt/lt ('not elongated' -> elongation lt 2). 'preferably'/'ideally' make a criterion "
                        "'preferred'. 'Elongated' -> elongation gt 2 (ratio); 'round'/'equiaxed' -> elongation lt 1.5; 'longer/wider "
                        "than X um' -> size. 'Which X are deepest/roughest' (no count) -> a gt 0.9 quantile criterion, but 'the N "
                        "deepest X' -> ranking property_value on that quantity (size for largest) with max_sites N and no threshold "
                        "criterion. Words such as grain/phase/region/area that only restate a material add no kind. Spatial "
                        "relations ('near the inclusion') cannot be expressed and are dropped."),
        "properties": {
            "quantity": {"enum": QUANTITIES, "description": (
                "material: phase or composition class; kind: morphological feature type; contrast_cause: what makes "
                "the feature visible in SEM; relief: |height| relative to the local background (bumps or pits); "
                "height: signed, protrusions positive; depth: depressions, positive down; roughness: areal Sq; "
                "slope: surface slope; size: equivalent diameter; area; elongation: major/minor axis ratio; "
                "zn_fraction: EDS Zn/(Cu+Zn) on brass; stiffness_ratio/adhesion_ratio: FIRE value relative to "
                "the matrix on the polymer.")},
            "relation": {"enum": RELATIONS},
            "value": num_or_null,
            "value_max": num_or_null,
            "unit": {"enum": UNITS},
            "material": {"enum": MATERIALS + [None], "description": (
                "cu_rich: copper-rich, alpha phase, Zn-poor (brass) or Cu matrix (wire); zn_rich: zinc-rich, beta "
                "phase, Cu-poor (brass); nb_rich: niobium filaments/barrier (wire); sn_rich: tin-bearing (wire); "
                "soft_phase: soft/compliant domains (polymer; a request for 'LDPE' domains maps here, but which "
                "phase is LDPE and which PS has not been determined); stiff_phase: stiffer matrix (polymer; 'PS' maps "
                "here under the same caveat); foreign_particle: Pb, Mn, Fe or debris particles.")},
            "kind": {"enum": KINDS + [None], "description": (
                "pit: pits, holes, voids, depressions; inclusion; particle: particles, precipitates, specks, debris; "
                "scratch: scratches, grooves, polishing marks; domain: polymer domains, islands, droplets; "
                "phase_region: grains, phase regions; boundary: phase or domain boundaries, interfaces; "
                "protrusion: bumps, hillocks, asperities, mounds; filament; plateau; step: steps, ledges, terraces.")},
            "cause": {"enum": CAUSES + [None]},
            "strength": {"enum": STRENGTHS},
        },
    }
    return {
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "$id": "https://fimi.local/schemas/query_spec.schema.json",
        "title": "fimi QuerySpec",
        "description": ("A measurement request for the FusionScope correlative SEM/BSD/EDS/AFM datasets (brass, PS/LDPE "
                        "polymer film, Nb3Sn wire), mapped to enumerations. Emit exactly one JSON object with every "
                        "key present. If the request cannot be mapped (not about these samples or this instrument, "
                        "a measurement the instrument cannot make, a property the named sample does not have, "
                        "contradictory limits, or no identifiable target), set clarification_needed true, give a "
                        "clarification_reason and a short clarification_question, and leave every other field at its "
                        "default."),
        "type": "object",
        "additionalProperties": False,
        "required": ["schema_version", "clarification_needed", "clarification_reason", "clarification_question",
                     "scope", "criteria", "goal", "constraints", "ranking"],
        "properties": {
            "schema_version": {"const": SCHEMA_VERSION},
            "clarification_needed": {"type": "boolean"},
            "clarification_reason": {"enum": CLARIFICATION_REASONS + [None]},
            "clarification_question": {"type": ["string", "null"], "maxLength": 300,
                                       "description": "Free text, only when clarification_needed; not scored."},
            "scope": {
                "type": "object", "additionalProperties": False, "required": ["sample", "field"],
                "description": ("sample: the one named; else implied by a sample-specific material/kind "
                                "(soft_phase/stiff_phase/domain -> polymer; zn_rich -> brass; nb_rich/sn_rich/"
                                "filament/plateau -> wire); else 'any' (cu_rich implies nothing: brass and wire). "
                                f"field: 'any' unless named; fields per sample {json.dumps(SAMPLE_FIELDS)}."),
                "properties": {"sample": {"enum": SAMPLES}, "field": {"enum": FIELDS}},
            },
            "criteria": {"type": "array", "items": crit, "maxItems": 12},
            "goal": {
                "type": "object", "additionalProperties": False, "required": ["measurement", "scale_um"],
                "properties": {
                    "measurement": {"enum": MEASUREMENTS, "description": (
                        "roughness: AFM areal roughness; step_height: height/depth of a feature or step; "
                        "composition: EDS confirmation of phase/element; stiffness: FIRE stiffness/adhesion; "
                        "high_res_imaging: higher-magnification SE/BSD; registration: improve cross-modal "
                        "alignment/landmarks; locate_only: find and rank without a measurement. 'rough regions' is "
                        "a roughness criterion, 'measure roughness' is this goal.")},
                    "scale_um": {"type": ["number", "null"], "exclusiveMinimum": 0, "maximum": 200,
                                 "description": "Roughness window / scan size / field of view if stated, in um; else null."},
                },
            },
            "constraints": {
                "type": "object", "additionalProperties": False,
                "required": ["time_budget_min", "max_sites", "min_confidence", "coverage", "exclude_instruments",
                             "avoid_remeasure"],
                "properties": {
                    "time_budget_min": {"type": ["number", "null"], "exclusiveMinimum": 0, "maximum": 1440,
                                        "description": "Total instrument time allowed, minutes (1 h -> 60)."},
                    "max_sites": {"type": ["integer", "null"], "minimum": 1, "maximum": 100,
                                  "description": "Maximum number of sites/features to return or measure ('top 5' -> 5)."},
                    "min_confidence": {"type": ["number", "null"], "minimum": 0, "maximum": 1,
                                       "description": "Minimum match probability; 'high confidence only' -> 0.8; '90 % sure' -> 0.9."},
                    "coverage": {"enum": COVERAGES, "description": (
                        "within_afm: only where AFM already exists; outside_afm: only where it does not "
                        "('not yet scanned').")},
                    "exclude_instruments": {"type": "array", "items": {"enum": INSTRUMENTS}, "uniqueItems": True,
                                            "description": ("Instruments the plan must not use, sorted. 'no EDS' -> "
                                                            "['eds']; 'only AFM' -> ['bsd','eds','se']; 'SEM only' -> "
                                                            "['afm','eds'].")},
                    "avoid_remeasure": {"type": "boolean", "description": "False only if the user asks to re-measure places already measured."},
                },
            },
            "ranking": {
                "type": "object", "additionalProperties": False, "required": ["order_by", "quantity"],
                "properties": {
                    "order_by": {"enum": ORDER_BY, "description": (
                        "match_probability (default); property_value ('roughest first', 'deepest first'; set quantity); "
                        "information_per_time ('most efficient'); size ('largest first').")},
                    "quantity": {"enum": QUANTITIES + [None], "description": "Only with property_value; else null."},
                },
            },
        },
    }


def write_schema(path: Path | str = SCHEMA_PATH) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(json_schema(), indent=2) + "\n")
    return path


def schema_errors(d: dict) -> list[str]:
    """JSON-schema validation errors for a dict (requires jsonschema)."""
    import jsonschema
    v = jsonschema.Draft202012Validator(json_schema())
    return [f"{'/'.join(str(p) for p in e.absolute_path)}: {e.message}" for e in v.iter_errors(d)]


# ----------------------------------------------------------------------------- rule / grammar parser

_NUMWORDS = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9,
             "ten": 10, "eleven": 11, "twelve": 12, "fifteen": 15, "twenty": 20, "thirty": 30, "forty": 40,
             "forty-five": 45, "fifty": 50, "sixty": 60, "ninety": 90, "a dozen": 12, "dozen": 12, "a couple of": 2,
             "a couple": 2, "couple of": 2, "a pair of": 2, "a few": 3, "half a dozen": 6}

# keyword vocabulary for typo correction (multi-letter words that carry meaning)
_VOCAB = """
brass polymer wire alloy superconducting superconductor filament filaments niobium copper zinc tin
regions region features feature areas area roughness rough roughest smooth smoothest relief topography topographic
topographical surface height heights depth deep deeper deepest shallow tall taller tallest high higher
protrusions protrusion protruding bumps bump particles particle precipitates inclusions inclusion
scratches scratch grooves pits pit holes voids depressions domains domain islands boundaries boundary
interfaces grains phase phases alpha beta stiffness stiffer stiff soft softer compliant adhesion modulus
mechanical composition compositional chemical elemental spectra spectrum spectroscopy measure measurement
recommend recommendation suggest where locate find identify show list rank ranked candidates
resolution magnification image imaging registration register align alignment landmarks fiducials
contrast elongated elongation large larger largest small smaller smallest size diameter
minutes minute hours budget sites locations spots scans confidence confident outside inside scanned
excluding exclude except without avoid only polystyrene polyethylene matrix plateaus steps
significant notable pronounced considerable substantial prominent noticeable strongest
bumpy uneven rugged hilly wavy sticky glassy plastic spots boxes places debris specks mounds hillocks
strong stronger contaminant contamination steel titanium graphene perovskite superalloy carbides weather
little small tiny large narrow shallow nanometers nanometres microns micrometers profiles profile phase
measure suggest propose recommend minutes outside inside excluding avoiding existing current
shallower deeper taller larger smaller rougher smoother wider narrower bigger higher lower longer
sorted ranked first variations variation largest biggest deepest tallest roughest smoothest
particulates dimples measurements polished characterise characterize schedule areal metrology spectra
extremely sizeable equiaxed foreign manganese stick sticks sticking stuck""".split()

_STOP = set("""a an the of in on at to for with and or but not no is are be was were it its this that these those
there here what which who whom whose where when why how all any some each every both few more most other such only own
same so than too very can will just should now from into over under again further then once by about against between
through during before after above below up down out off we i me my you your our us they them their do does did please
let lets get give me want need look looking also just might could would""".split())


def _fix_typos(text: str) -> tuple[str, list[str]]:
    """Correct misspelt keywords (difflib ratio >= 0.84 against the keyword vocabulary)."""
    fixes = []
    vocab = set(_VOCAB)

    def repl(m):
        w = m.group(0)
        lw = w.lower()
        if len(lw) < 5 or lw in vocab or lw in _STOP:
            return w
        stem = re.sub(r"(er|est|s|es|ed|ing|ly|ness)$", "", lw)
        if stem in vocab or stem + "e" in vocab or (len(stem) > 2 and stem[-1] == stem[-2] and stem[:-1] in vocab):
            return w
        cand = []
        dedup = re.sub(r"(.)\1\1+", r"\1\1", lw)
        if dedup in vocab:
            cand = [dedup]
        for i in range(1, len(lw)):
            if not cand and lw[i] == lw[i - 1] and (lw[:i] + lw[i + 1:]) in vocab:
                cand = [lw[:i] + lw[i + 1:]]
        if not cand:
            cand = difflib.get_close_matches(lw, _VOCAB, n=1, cutoff=0.84)
        if not cand:
            for i in range(len(lw) - 1):
                sw = lw[:i] + lw[i + 1] + lw[i] + lw[i + 2:]
                if sw in vocab:
                    cand = [sw]
                    break
        if cand and cand[0] != lw:
            fixes.append(f"{lw}->{cand[0]}")
            return cand[0]
        return w
    return re.sub(r"[A-Za-z]+", repl, text), fixes


def _normalize_text(text: str) -> str:
    t = text.strip()
    t = t.replace("µ", "u").replace("μ", "u").replace("α", " alpha ").replace("β", " beta ")
    t = t.replace("–", "-").replace("—", " - ").replace("’", "'").replace("≥", " at least ").replace("≤", " at most ")
    t = t.replace(">", " more than ").replace("<", " less than ")
    t = t.lower()
    t = re.sub(r"(\d),(\d{3})", r"\1\2", t)
    t = re.sub(r"(\d)\s*(nm|um|mm|min|mins|minutes|h|hr|hrs|hours|s|sec|secs|seconds|%)\b", r"\1 \2", t)
    t = re.sub(r"\bmicrons?\b|\bmicrometers?\b|\bmicrometres?\b", "um", t)
    t = re.sub(r"\bnanometers?\b|\bnanometres?\b", "nm", t)
    t = re.sub(r"\bum\^?2\b|\bsquare um\b|\bum squared\b|\bsq\.? um\b", "um2", t)
    for w, n in sorted(_NUMWORDS.items(), key=lambda kv: -len(kv[0])):
        t = re.sub(rf"\b{w}\b", str(n), t)
    t = re.sub(r"\s+", " ", t)
    return t


_NUM = r"(\d+(?:\.\d+)?)"

_SAMPLE_PAT = [
    ("brass", r"\b(brass|cu-?zn|copper-zinc|duplex alloy|two-phase alloy|60/40|muntz)\b"),
    ("polymer", r"\b(polymer|ps/ldpe|ps-ldpe|lde-ps|ldpe/ps|polystyrene/polyethylene|blend|film on si|polymer film|plastic film|plastic|film)\b"),
    ("wire", r"\b(wire|nb3sn|nb 3 sn|superconduct\w*|strand|conductor)\b"),
]
_FIELD_PAT = [
    ("fine", r"\bfine (polymer |film )?(field|area|scan|region|frame)\b|\bfine-field\b"),
    ("broad", r"\bbroad (polymer |film )?(field|area|scan|region|frame)\b|\bbroad-field\b|\bwide field\b"),
    ("60um", r"\b60 ?um (wire )?(field|area|frame|image)\b|\b60um field\b"),
    ("main", r"\bmain (field|area|frame)\b"),
]
_UNKNOWN_SAMPLE = (r"\b(steel|titanium|aluminium alloy|aluminum alloy|graphene|gold film|silicon wafer|glass slide|"
                   r"bone|cells?|tissue|concrete|ceramic|wood|paper|perovskite|nickel superalloy|superalloy|"
                   r"inconel|magnesium alloy|carbon fibre|carbon fiber|mos2|hbn|battery cathode|cathode|teeth|"
                   r"tooth|semiconductor die|solder joint|bronze statue)\b")
_UNSUPPORTED_MEAS = (r"\b(xrd|x-ray diffraction|diffraction pattern|ebsd|crystal orientation|grain orientation|"
                     r"tem\b|transmission electron|raman|ftir|infrared spectr|xps|photoelectron|hardness|vickers|"
                     r"nanoindentation|tensile|conductivity|resistivity|critical current|magneti[sz]\w*|"
                     r"thermal|dsc|tga|molecular weight|gpc|contact angle|density|corrosion rate|"
                     r"fluorescence lifetime|optical spectr|ellipsometry|sims\b|mass spec|nmr|"
                     r"crystallinity|glass transition|melting point|t_c\b|tc measurement|transition temperature|"
                     r"secondary ion|atom probe)\b")
_OUT_OF_SCOPE = (r"\b(weather|lunch|dinner|email|e-mail|poem|joke|stock price|football|recipe|translate|"
                 r"spreadsheet|invoice|holiday|vacation|song|movie|calendar|meeting|bitcoin|password|website|"
                 r"order (a |some )?(pizza|coffee)|coffee|book a|flight|taxi|uber|hotel)\b")

_MATERIAL_PAT = [
    ("cu_rich", r"\b(cu-? ?rich|copper-? ?rich|alpha(-| )?(phase|brass|grains?|regions?)?|alpha|zn-? ?poor|zinc-? ?poor|"
                r"low(-| )?(zn|zinc)|zn-? ?depleted|zinc-? ?depleted|copper[- ]matrix|cu[- ]matrix|cu stabili[sz]er|"
                r"copper stabili[sz]er|stabili[sz]er|more copper|higher copper|high(er)? cu\b|less zinc|lower zinc|"
                r"fcc phase)\b"),
    ("zn_rich", r"\b(zn-? ?rich|zinc-? ?rich|beta(-| )?(phase|brass|grains?|regions?)?|beta|cu-? ?poor|copper-? ?poor|"
                r"high(er)?(-| )?(zn|zinc)|more zinc|less copper|lower copper|bcc phase)\b"),
    ("nb_rich", r"\b(nb-? ?rich|niobium-? ?rich|niobium|nb filaments?|nb barrier|barrier ring|nb3sn filaments?|nb\b)"),
    ("sn_rich", r"\b(sn-? ?rich|tin-? ?rich|tin-? ?bearing|sn-? ?bearing|high(er)? tin|reacted (nb-?sn|regions?))\b"),
    ("soft_phase", r"\b(soft(er)?|compliant|low(-| )?stiffness|low(-| )?modulus|ldpe(-| )?(rich|like|domains?|phase)|polyethylene(-| )?rich|"
                   r"rubbery|less stiff)\b(?! *(than|tip|lever|cantilever))"),
    ("stiff_phase", r"\b(stiff(er)?[- ](matrix|phase|regions?|areas?)|hard(er)?[- ](matrix|phase|regions?)|high(-| )?stiffness|"
                    r"glassy|ps(-| )?(rich|like|matrix)|polystyrene(-| )?(rich|matrix)|stiff matrix)\b"),
    ("foreign_particle", r"\b(pb|lead|mn|manganese|fe|iron|foreign|contaminant|contamination|debris|dirt|dust)\b"
                         r"(-| )?(rich )?(particles?|particulates?|specks?|inclusions?|precipitates?|bits?)?"),
]
_KIND_PAT = [
    ("pit", r"\b(pits?|holes?|voids?|depressions?|craters?|dimples?|cavit(y|ies)|recess(es)?)\b"),
    ("inclusion", r"\b(inclusions?)\b"),
    ("particle", r"\b(particles?|precipitates?|specks?|particulates?|debris)\b"),
    ("scratch", r"\b(scratch(es)?|grooves?|polishing marks?|score marks?|furrows?)\b"),
    ("domain", r"\b(domains?|islands?|droplets?|dispersed phase)\b"),
    ("phase_region", r"\b(grains?|phase regions?|phase areas?|lamellae)\b"),
    ("boundary", r"\b(boundar(y|ies)|interfaces?|phase edges?)\b"),
    ("protrusion", r"\b(protrusions?|bumps?|hillocks?|asperit(y|ies)|mounds?|lumps?|bulges?)\b"),
    ("filament", r"\b(filaments?|sub-?elements?)\b"),
    ("plateau", r"\b(plateaus?|plateaux|mesas?|terraces?)\b"),
    ("step", r"\b(steps?|ledges?|step edges?)\b"),
]
# A raised / elevated region is not one of the KINDS by name. The planner finds such a region by the step that
# bounds it (feature-table kind raised_region -> QuerySpec kind "step", fimi.planner.KIND_SYNONYMS), so the
# phrase maps to kind "step" instead of being dropped.
_RAISED_REGION = (r"\b(raised|elevated|upraised|uplifted) (film |polymer |surface )?"
                  r"(regions?|areas?|patch(es)?|zones?|parts?|portions?|sections?|islands?|plateaus?|plateaux)\b")
_NEG = r"(not|non|no|excluding|exclude|except|avoid|avoiding|other than|apart from|ignore|ignoring|but not|never|without|isn't|aren't|skip|outside( of)?( the)?)"

_Q_KEYWORDS = {
    "depth": r"(deep(er|est)?|depth|shallow(er)?|recessed)",
    "height": r"(tall(er|est)?|height|high(er)?|protrud\w*|stand(s|ing)? (up|proud|out)|stick(s|ing)? (up|out)|raised|above the surface|proud|low(er)?|short(er)?)",
    "relief": r"(relief|topograph\w*|height variation|height difference|z-?range|corrugation|undulation)",
    "roughness": r"(rough(ness|er|est)?|sq\b|rms|ra\b|texture)",
    "size": r"(size|diameter|wide|wider|across|large(r|st)?|big(ger|gest)?|small(er|est)?|tiny|width|dimension)",
    "area": r"(area)",
    "slope": r"(slope|steep(er)?|incline|tilt|angle)",
    "elongation": r"(elongat\w*|aspect ratio|long and thin|needle|elongate)",
    "stiffness_ratio": r"(stiff\w*|modulus)",
    "adhesion_ratio": r"(adhesion|adhesive|sticky|stickiness)",
    "zn_fraction": r"(zn fraction|zinc fraction|zn content|zinc content|zn %|% zn|zinc %|at\.? ?% zn|wt\.? ?% zn|zn)",
}
_GT = r"(more than|greater than|larger than|bigger than|higher than|taller than|deeper than|wider than|rougher than|over|above|exceeding|exceeds?|at least|beyond|>|in excess of|no less than|minimum of|min\.?|stiffer than|steeper than|longer than)"
_LT = r"(less than|smaller than|lower than|shorter than|shallower than|narrower than|smoother than|under|below|at most|up to|no more than|maximum of|max\.?|within|softer than|flatter than|thinner than)"


@dataclass
class ParseTrace:
    """Why the rule parser decided what it did (for debugging and the report)."""
    normalized: str = ""
    typo_fixes: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)


def _find_negated(t: str, span: tuple[int, int], window: int = 28) -> bool:
    pre = t[max(0, span[0] - window):span[0]]
    # a clause break between the negation and the match cancels it
    pre = re.split(r"[,;.]| and | with | but (?!not)| that are | which ", pre)[-1]
    return re.search(rf"\b{_NEG}\b|\bnon-?$|\bnon-? ", pre) is not None


def _quantile_level(t: str, span: tuple[int, int], polarity: str) -> float:
    """Adjective intensity near a vague quantity: 0.75 (high) / 0.9 (very) or 0.25 / 0.1 (low side)."""
    ctx = " ".join(t[max(0, span[0] - 30):span[0]].split()[-3:]) + " " + t[span[0]:span[1]]
    ctx = re.sub(r"\bat (most|least)\b", " ", ctx)
    very = re.search(r"\b(very|most|extreme(ly)?|strongest|highest|deepest|tallest|roughest|largest|biggest|"
                     r"exceptional(ly)?|really|extraordinar\w*|top \d+ ?%|most pronounced|severe(ly)?|maximum|"
                     r"smoothest|smallest|flattest|shallowest|lowest|least)\b", ctx)
    if polarity == "gt":
        return 0.9 if very else 0.75
    return 0.1 if very else 0.25


def parse_rules(text: str, return_trace: bool = False):
    """Deterministic rule/grammar baseline: text -> QuerySpec (always valid; may be a clarification)."""
    tr = ParseTrace()
    raw = text
    fixed, tr.typo_fixes = _fix_typos(raw)
    t = _normalize_text(fixed)
    tr.normalized = t
    spec = QuerySpec()

    def clar(reason, q):
        s = QuerySpec(clarification_needed=True, clarification_reason=reason, clarification_question=q)
        tr.notes.append(f"clarification: {reason}")
        return (normalize(s), tr) if return_trace else normalize(s)

    # ---- hard rejections
    if re.search(_OUT_OF_SCOPE, t):
        return clar("out_of_scope", "This tool plans SEM/BSD/EDS/AFM measurements on the brass, polymer and wire samples. What should it find or measure?")
    m = re.search(_UNKNOWN_SAMPLE, t)
    if m and not re.search(r"\b(brass|polymer|wire|nb3sn|ldpe)\b", t):
        return clar("unknown_sample", f"There is no {m.group(0)} sample in this dataset (brass, PS/LDPE polymer, Nb3Sn wire). Which sample did you mean?")
    m = re.search(_UNSUPPORTED_MEAS, t)
    if m:
        return clar("unsupported_measurement", f"This instrument (SEM with BSD, EDS and an in-situ AFM) cannot measure {m.group(0)}. Would roughness, step height, EDS composition or AFM stiffness mapping help instead?")

    # ---- scope
    for name, pat in _SAMPLE_PAT:
        if re.search(pat, t):
            spec.scope.sample = name
            break
    for name, pat in _FIELD_PAT:
        if re.search(pat, t):
            spec.scope.field = name
            break

    crits: list[Criterion] = []
    used_spans: list[tuple[int, int]] = []

    # ---- materials
    for mat, pat in _MATERIAL_PAT:
        for m in re.finditer(pat, t):
            s = m.span()
            if any(a <= s[0] < b for a, b in used_spans):
                continue
            word = m.group(0)
            if mat == "nb_rich" and re.fullmatch(r"nb\b", word) and not re.search(r"\bnb\b(?!3)", t):
                continue
            if mat == "soft_phase" and re.search(r"soft(er)? (than|tip|lever|cantilever)", t[s[0]:s[1] + 12]):
                continue
            if mat == "foreign_particle" and not re.search(r"(particles?|particulates?|specks?|inclusions?|precipitates?|bits?|contamina|debris|dust|dirt|foreign)", word + t[s[1]:s[1] + 14]):
                continue
            if mat == "cu_rich" and re.search(r"\b(cu|copper) (k|l)\b|signal|map", t[s[0]:s[1] + 8]):
                continue
            neg = _find_negated(t, s)
            strength = "preferred" if re.search(r"\b(preferably|ideally|if possible|bonus|nice to have)\b", t[max(0, s[0] - 25):s[1] + 20]) else "required"
            crits.append(Criterion("material", "is_not" if neg else "is", material=mat, strength=strength))
            used_spans.append(s)
            tr.notes.append(f"material {mat} from '{word}'" + (" (negated)" if neg else ""))
            break

    # brass: "high zinc" style already covered; explicit Zn fraction thresholds
    for m in re.finditer(rf"\b(zn|zinc) (fraction|content|concentration|level|ratio)\b[^.;,]{{0,15}}?{_LT}\s*{_NUM}\s*(%|percent|at\.? ?%|wt\.? ?%)?(?! ?(nm|um))|\b(zn|zinc)\b[^.;,]{{0,15}}?{_LT}\s*{_NUM}\s*(%|percent|at\.? ?%|wt\.? ?%)|{_LT}\s*{_NUM}\s*(%|percent)\s*(zn|zinc)\b", t):
        if re.search(r"(zn|zinc)-? ?(rich|poor)|\?", m.group(0)) or re.search(r"(cu|copper)[- ]$", t[max(0, m.start() - 4):m.start()]) \
                or re.search(r"^\s*(%|percent)?\s*(sure|confiden|certain|probab)", t[m.end():m.end() + 14]):
            continue
        nums = [g for g in m.groups() if g and re.fullmatch(_NUM, g)]
        v = float(nums[0])
        crits = [c for c in crits if not (c.quantity == "material" and c.material in ("cu_rich", "zn_rich"))]
        crits.append(Criterion("zn_fraction", "lt", value=v / 100 if v > 1 else v, unit="fraction"))
        used_spans.append(m.span())
    for m in re.finditer(rf"\b(zn|zinc) (fraction|content|concentration|level|ratio)\b[^.;,]{{0,15}}?{_GT}\s*{_NUM}\s*(%|percent|at\.? ?%|wt\.? ?%)?(?! ?(nm|um))|\b(zn|zinc)\b[^.;,]{{0,15}}?{_GT}\s*{_NUM}\s*(%|percent|at\.? ?%|wt\.? ?%)|{_GT}\s*{_NUM}\s*(%|percent)\s*(zn|zinc)\b", t):
        if re.search(r"(zn|zinc)-? ?(rich|poor)|\?", m.group(0)) or re.search(r"(cu|copper)[- ]$", t[max(0, m.start() - 4):m.start()]) \
                or re.search(r"^\s*(%|percent)?\s*(sure|confiden|certain|probab)", t[m.end():m.end() + 14]):
            continue
        nums = [g for g in m.groups() if g and re.fullmatch(_NUM, g)]
        v = float(nums[0])
        crits = [c for c in crits if not (c.quantity == "material" and c.material in ("cu_rich", "zn_rich"))]
        crits.append(Criterion("zn_fraction", "gt", value=v / 100 if v > 1 else v, unit="fraction"))
        used_spans.append(m.span())

    # ---- kinds
    for kind, pat in _KIND_PAT:
        for m in re.finditer(pat, t):
            s = m.span()
            w = m.group(0)
            if kind == "step" and re.search(r"step(-| )?heights?|next step|steps? to (take|follow|do)|first step|this step|step-by-step", t[max(0, s[0] - 6):s[1] + 8]):
                continue
            if kind == "boundary" and re.search(r"(phase|domain|grain)? ?boundar", w) and re.search(r"near|close to|adjacent|next to|along", t[max(0, s[0] - 25):s[0]]):
                pass
            if kind == "particle" and any(c.quantity == "material" and c.material == "foreign_particle" for c in crits):
                # "Pb particles": material carries the meaning, still a particle kind
                pass
            if kind == "domain" and re.search(r"(soft|stiff|ldpe|ps)\w* domains?", t[max(0, s[0] - 12):s[1]]) is None and spec.scope.sample in ("brass", "wire"):
                continue
            if kind == "phase_region" and re.search(r"\bgrains?\b", w) and re.search(r"grain (size|orientation)", t[s[0]:s[1] + 12]):
                continue
            if kind == "plateau" and spec.scope.sample not in ("wire", "any"):
                continue
            neg = _find_negated(t, s)
            crits.append(Criterion("kind", "is_not" if neg else "is", kind=kind))
            used_spans.append(s)
            tr.notes.append(f"kind {kind} from '{w}'" + (" (negated)" if neg else ""))
            break
    m = re.search(_RAISED_REGION, t)
    if m and not any(c.quantity == "kind" and c.kind == "step" for c in crits):
        neg = _find_negated(t, m.span())
        crits.append(Criterion("kind", "is_not" if neg else "is", kind="step"))
        used_spans.append(m.span())
        tr.notes.append(f"kind step from '{m.group(0)}' (a raised region, found by its step)" + (" (negated)" if neg else ""))
    # a "Cu-rich phase/grain" is a material statement, not a separate kind
    if any(c.quantity == "material" for c in crits):
        crits = [c for c in crits if not (c.quantity == "kind" and c.kind == "phase_region" and c.relation == "is")]

    # ---- contrast cause: every cause word near "contrast", each with its own negation
    if re.search(r"\bcontrast\b", t):
        cause_words = [("both", r"\b(both|mixed|combination|combined|partly (topographic|compositional))\b"),
                       ("undetermined", r"\b(ambiguous|unclear|uncertain|undetermined|unexplained|can't tell|cannot tell|unknown origin|not sure|unresolved)\b"),
                       ("topography", r"\b(topograph\w*|shading|surface shape|relief|tilt|edge effects?|shape)\b"),
                       ("composition", r"\b(composition\w*|chemical|chemistry|z|atomic[- ]number|material|elemental|mass[- ]thickness)\b")]
        pos, neg = [], []
        cm = list(re.finditer(r"\bcontrast\b", t))
        for cause, pat in cause_words:
            for m in re.finditer(pat, t):
                if not any(abs(m.start() - c.start()) < 45 for c in cm):
                    continue
                if cause == "composition" and re.search(r"(confirm|check|measure|eds|map)\w* (the |its |their )?$", t[max(0, m.start() - 20):m.start()]):
                    continue
                pre = t[max(0, m.start() - 14):m.start()]
                (neg if re.search(rf"\b{_NEG}\b\s*(\w+\s)?$|\bnon-?$", pre) else pos).append((m.start(), cause))
        pos.sort()
        if any(c == "both" for _, c in pos):
            cause_sel = [("is", "both")]
        elif any(c == "undetermined" for _, c in pos):
            cause_sel = [("is", "undetermined")]
        elif pos:
            causes = {c for _, c in pos}
            cause_sel = [("is", "both")] if causes >= {"topography", "composition"} and re.search(r"\band\b", t) else [("is", pos[0][1])]
        elif neg:
            cause_sel = [("is_not", neg[0][1])]
        else:
            cause_sel = []
        for rel, cause in cause_sel:
            crits.append(Criterion("contrast_cause", rel, cause=cause))
            tr.notes.append(f"contrast cause {rel} {cause}")

    # ---- goal (negated instrument mentions such as "no EDS" must not trigger a goal)
    t_goal = re.sub(r"\b(no|without|without using|don't use|do not use|not using|avoid(ing)?|skip(ping)?|exclude|excluding|never use|can't use|cannot use)( the)? (eds|edx|afm|fire|sem|bsd|x-ray|spectr\w*)\b", " ", t)
    goal = None
    goal_pats = [
        ("registration", r"\b(regist\w*|align\w*|co-?locat\w*|overlay|landmarks?|fiducials?|correlat\w* (the )?(afm|sem|eds)|tie points?|correct the (offset|shift))\b"),
        ("stiffness", r"\b((measure|map|mapping|quantify|characteri[sz]e|probe|get|check|test|assess|record|acquire|compare|determine|want|need|like)\w* (the |their |its |local )?(stiffness|modulus|adhesion|softness|mechanical \w+|elasticity)|(stiffness|modulus|adhesion|force|mechanical|nanomechanical) (maps?|mapping|measurements?|values?|data|curves?|spectroscopy|characteri[sz]ation|contrast map)|nanomechanic\w*|mechanically|fire\b|force curves?|how soft|how stiff|\w+ (stiffness|modulus|adhesion) mapped|(stiffness|adhesion|modulus) mapped)\b"),
        ("composition", r"\b(composition(ally)?|eds|edx|edxs|x-ray (map|spectr\w*)|point spectr\w*|elemental|chemistry|chemical (analysis|identity|makeup)|what element|which element|identify (the )?element|confirm (the |their |its )?(phase|material|identity|composition|element)|spectr(um|a)|zn content|zinc content|cu content|copper content|stoichiometr\w*|what (are|is) (they|it|these) made of|made of)\b"),
        ("high_res_imaging", r"\b(higher[- ]?(resolution|res|mag\w*)|high[- ]?(resolution|res|mag\w*)|zoom\w*|close-?ups?|closer look|detailed (image|images|look)|finer (image|scan|pixel)|re-?image|more magnification|magnif\w*|sharper image|better image)\b"),
        ("step_height", r"\b(step(-| )heights?|how (deep|tall|high)|depth profiles?|line profiles?|height profiles?|cross-?sections?|profile|profiles|profiling|(measure|quantify|determine|get|check)\w* (the |their |its )?(depth|height|relief|step|height difference)s?|depth measurements?|height measurements?|how much relief|thickness)\b"),
        ("roughness", r"\b(measure (the )?(surface )?roughness|roughness (measurements?|maps?|scans?|characteri[sz]ation|analysis|values?|numbers?|statistics|metrology|check|reference)|(for|get|obtain|measure|need|want|of) (the )?sq\b|sq (values?|measurements?|metrology|numbers?|characteri[sz]ation)|\(sq\)|surface texture|(quantify|characteri[sz]e|assess|evaluate|determine|check|map|get|obtain|study|analy[sz]e|compare|report|scan for|collect|probe)( the)?( local| surface)? roughness|roughness (of|on|in|at)|where to (measure|scan|check)\b[^.]{0,30}rough\w*|rough\w* (afm|scan))\b"),
    ]
    for name, pat in goal_pats:
        if re.search(pat, t_goal):
            if name == "composition" and re.search(r"\bcontrast\b", t_goal) and not re.search(r"\b(eds|edx|spectr|confirm|elemental|made of|which element|what element)\b", t_goal):
                continue
            if name == "stiffness" and not re.search(r"\b(measure|measurements?|schedule|map|mapped|maps|mapping|quantify|characteri[sz]e|probe|get|check|test|assess|record|acquire|fire|force|nanomechanic|how soft|how stiff|recommend|plan|where)\b", t_goal):
                continue
            goal = name
            break
    if goal is None and re.search(r"\(sq\)", t_goal):
        goal = "roughness"
    if goal is None and re.search(r"\b(measure|characteri[sz]e|quantify|assess|evaluate)\b[^.;,]{0,25}\b(rough\w*|depth|height|relief)", t_goal):
        if re.search(r"rough", t):
            goal = "roughness"
        elif re.search(r"\b(depth|height|relief|deep|tall)\b", t):
            goal = "step_height"
    spec.goal.measurement = goal or "locate_only"

    # scale (roughness window / scan size / FOV)
    m = re.search(rf"{_NUM} ?um\b(?: x {_NUM} ?um)?(?:-| )?(?:(?!deep|tall|high|wide|across|long|of)[a-z]+ ){{0,2}}(window|scale|scan|box|square|area|field of view|fov|tile|patch|frame|images?|boxes|windows)", t) \
        or re.search(rf"(window|scale|scan size|box size|boxes|field of view|fov|over|at|on|with|in|tiles?|patches|squares?) (of |size of )?(about |~)?{_NUM} ?um\b(?! (deep|tall|high|wide|across|in diameter|diameter|long|of (relief|depth|height)))", t)
    if m:
        nums = [g for g in m.groups() if g and re.fullmatch(_NUM, g)]
        ctx = t[max(0, m.start() - 20):m.end() + 5]
        if nums and not re.search(rf"{_GT}|{_LT}|between|larger|smaller|bigger|diameter|wide|across|deep|tall|size", ctx):
            spec.goal.scale_um = float(nums[0])
            used_spans.append(m.span())
            tr.notes.append(f"scale {nums[0]} um")

    # ---- numeric criteria with explicit numbers
    def quantity_near(span, unit, num_start=None):
        ns = span[0] if num_start is None else num_start
        lo = max(0, ns - 45)
        left = t[lo:ns]
        right = t[span[1]:span[1] + 30]
        best = None
        # a quantity word attached right after the number wins ("30 nm deep", "0.3 um of relief")
        mr = re.match(r"\s*(of |in )?(surface )?(relief|depth|height|roughness|sq\b|rms|deep|tall|high|wide|across|in diameter|long|diameter|step height)", right)
        if mr:
            w = mr.group(3)
            qr = {"relief": "relief", "depth": "depth", "deep": "depth", "height": "height", "tall": "height", "high": "height",
                  "step height": "height", "roughness": "roughness", "sq": "roughness", "rms": "roughness"}.get(w.strip(), "size")
            if unit == "um" and qr == "size" or unit != "um2":
                best = (-1, qr)
        # else the nearest quantity keyword to the left (within clause), else to the right
        for q, pat in (_Q_KEYWORDS.items() if best is None else []):
            for mm in re.finditer(rf"\b{pat}\b", left):
                d = len(left) - mm.end()
                if best is None or d < best[0]:
                    best = (d, q)
        if best is None or best[0] > 30:
            for q, pat in _Q_KEYWORDS.items():
                mm = re.match(rf"\s*(of |in )?\b{pat}\b", right)
                if mm:
                    best = (0, q)
                    break
        q = best[1] if best else None
        if q in ("stiffness_ratio", "adhesion_ratio", "zn_fraction"):
            q = None
        if unit == "nm" and q == "size" and best is not None and best[0] == -1:
            return "size"
        if unit == "nm" and q in (None, "size", "area", "elongation", "slope"):
            q = "relief" if not any(c.quantity == "kind" and c.kind == "pit" for c in crits) else "depth"
        if unit in ("um",) and q is None:
            q = "size"
        if unit == "um" and q in ("depth", "height", "relief", "roughness"):
            pass
        if unit == "um2":
            q = "area"
        if q == "height" and re.search(r"(high(er)?) (than|confidence)", t[max(0, span[0] - 20):span[0]]) and unit == "um":
            q = "size"
        return q

    numeric_spans = []
    # between X and Y unit
    for m in re.finditer(rf"\bbetween {_NUM} ?(nm|um|um2)? (and|-|to) {_NUM} ?(nm|um|um2)\b|\b{_NUM} ?(nm|um|um2)? ?(-|to) {_NUM} ?(nm|um|um2)\b(?! (window|scale|scan|box|field))", t):
        g = [x for x in m.groups()]
        nums = [x for x in g if x and re.fullmatch(_NUM, x)]
        units = [x for x in g if x in ("nm", "um", "um2")]
        if len(nums) < 2 or not units:
            continue
        unit = units[-1]
        q = quantity_near(m.span(), unit)
        if q is None:
            continue
        a, b = float(nums[0]), float(nums[1])
        if unit == "um" and CANONICAL_UNIT[q] == "nm":
            a, b = a * 1000, b * 1000
        if unit == "nm" and CANONICAL_UNIT[q] == "um":
            a, b = a / 1000, b / 1000
        crits.append(Criterion(q, "between", value=a, value_max=b, unit=CANONICAL_UNIT[q]))
        numeric_spans.append(m.span())
    for m in re.finditer(rf"(?:\b({_GT}|{_LT})\s+)?{_NUM}\s?(nm|um2|um)\b", t):
        if any(a <= m.start() < b for a, b in numeric_spans + used_spans):
            continue
        comp_txt = m.group(1)
        nums = [x for x in m.groups() if x and re.fullmatch(_NUM, x)]
        v = float(nums[-1])
        unit = m.group(m.lastindex)
        q = quantity_near(m.span(), unit, num_start=m.start(m.lastindex - 1))
        if q is None:
            continue
        left = t[max(0, m.start() - 40):m.start()]
        right = t[m.end():m.end() + 25]
        rel = None
        if comp_txt:
            rel = "gt" if re.fullmatch(_GT, comp_txt) else "lt"
        else:
            if re.search(r"(deeper|taller|higher|larger|bigger|wider|rougher|longer|over|above|exceed\w*|at least|more|greater)\s*(than)?\s*$", left):
                rel = "gt"
            elif re.search(r"(shallower|shorter|lower|smaller|narrower|smoother|under|below|at most|less|fewer|within)\s*(than)?\s*$", left):
                rel = "lt"
            elif re.search(r"^\s*(or more|and (up|above|more)|plus|\+|or (deeper|taller|larger|bigger|higher|greater))", right):
                rel = "gt"
            elif re.search(r"^\s*(or less|or (smaller|shallower|lower|shorter)|and below|max)", right):
                rel = "lt"
            elif re.search(r"(about|around|approximately|roughly|~|of)\s*$", left) or re.search(r"^\s*(deep|tall|high|wide|across|in diameter)", right):
                rel = "gt"
        if rel is None:
            continue
        if re.search(rf"\b(not|never|isn't|aren't)\s+(\w+\s+)?$", t[max(0, m.start() - 30):m.start() - (len(comp_txt) if comp_txt else 0)]):
            rel = "lt" if rel == "gt" else "gt"
        if unit == "um" and CANONICAL_UNIT[q] == "nm":
            v = v * 1000
        elif unit == "nm" and CANONICAL_UNIT[q] == "um":
            v = v / 1000
        if q == "roughness" and spec.goal.measurement == "roughness" and not re.search(r"(rough\w*|sq|rms)[^.;]{0,25}$", left) and not re.search(r"^\s*(sq|rms|roughness)", right):
            q = "relief"
        crits.append(Criterion(q, rel, value=v, unit=CANONICAL_UNIT[q]))
        numeric_spans.append(m.span())
        tr.notes.append(f"numeric {q} {rel} {v}")

    # stiffness / adhesion explicit ratios ("stiffness below 0.5 of the matrix")
    for q, kw in (("stiffness_ratio", r"stiff\w*"), ("adhesion_ratio", r"adhesion")):
        m = re.search(rf"{kw}[^.;]{{0,25}}?({_GT}|{_LT})\s*{_NUM}\s*(x\b|times|of (the )?matrix|of the (surrounding|background)|ratio|relative)", t) \
            or re.search(rf"{kw} ratio[^.;]{{0,10}}?({_GT}|{_LT})\s*{_NUM}()", t)
        if m:
            comp = m.group(1)
            v = float([g for g in m.groups() if g and re.fullmatch(_NUM, g)][0])
            if v <= 5:
                crits.append(Criterion(q, "gt" if re.fullmatch(_GT, comp) else "lt", value=v, unit="ratio"))
                numeric_spans.append(m.span())

    have_q = {c.quantity for c in crits}

    # ---- ranking
    r = spec.ranking
    rank_spans = []
    m = re.search(r"\b(largest|biggest) first\b|\bby size\b|\bsort(ed)? by (size|area)\b|\brank(ed)? by (size|area)\b|\bsize order\b", t)
    if m:
        r.order_by = "size"
        rank_spans.append(m.span())
    m = re.search(r"\b(roughest|deepest|tallest|highest|steepest|most elongated|softest|stiffest)\b[^.;]{0,20}\b(first|on top|at the top)\b|\b(sort|rank|order)(ed)? (them |it |these )?by (roughness|depth|height|relief|slope|elongation|stiffness|adhesion)\b|\b(by|in order of) (decreasing|increasing) (roughness|depth|height|relief|stiffness)\b", t)
    if m:
        rank_spans.append(m.span())
        w = m.group(0)
        q = ("roughness" if "rough" in w else "depth" if ("deep" in w or "depth" in w) else "height" if ("tall" in w or "height" in w or "highest" in w)
             else "relief" if "relief" in w else "slope" if ("steep" in w or "slope" in w) else "elongation" if "elongat" in w
             else "stiffness_ratio" if ("soft" in w or "stiff" in w) else "adhesion_ratio")
        r.order_by, r.quantity = "property_value", q
    if re.search(r"\b(most efficient|best value|information per (unit )?time|best bang|quickest wins?|most informative per|efficien(t|cy) first)\b", t):
        r.order_by = "information_per_time"

    # ranking phrases ("roughest first") are not criteria: blank them for the vague-adjective detectors
    t_full = t
    for a_, b_ in rank_spans:
        t = t[:a_] + " " * (b_ - a_) + t[b_:]

    # ---- vague (quantile) criteria
    def add_q(q, rel, level, span):
        if q in have_q:
            return
        crits.append(Criterion(q, rel, value=level, unit="quantile"))
        have_q.add(q)
        tr.notes.append(f"quantile {q} {rel} {level}")

    goal_rough = spec.goal.measurement == "roughness"
    # relief / topography: find the noun, then read the preceding words for intensity
    hi_adj = (r"\b(notable|significant|pronounced|considerable|substantial|strong|large|high|big|marked|prominent|"
              r"noticeable|appreciable|visible|clear|obvious|lots of|a lot of|much|deep|tall|some|real|measurable|"
              r"meaningful|interesting|serious|major|extreme|very|most|strongest|highest|biggest|largest|greatest|"
              r"distinct|evident|sizeable|sizable|stronger|more|any|with|having|show(s|ing)?|exhibit(s|ing)?|"
              r"display(s|ing)?|carry(ing)?|has|have)\b")
    lo_adj = (r"\b(little|low|no|minimal|without|flat|negligible|minor|weak|small|least|not much|lacking|lack of|"
              r"hardly any|barely any|limited|modest|slight)\b")
    for m in re.finditer(r"\b(surface |topographic |height )?(relief|topograph(y|ic|ical)( variations?| features?)?|"
                         r"height variations?|height differences?|corrugation|undulations?|bumpiness|unevenness|"
                         r"bumpy|uneven|hilly|rugged|wavy)\b", t):
        if "relief" in have_q:
            break
        if re.search(r"topograph\w*( contrast)", t[m.start():m.end() + 9]) or re.search(r"(contrast)[^.;]{0,25}$", t[max(0, m.start() - 30):m.start()]):
            continue
        if re.search(r"(measure|quantify|map|characteri[sz]e) (the |their |its )?(surface )?$|how much $", t[max(0, m.start() - 25):m.start()]):
            continue
        if re.search(r"(topograph\w*) (scan|map|image|data|channel)", t[m.start():m.end() + 8]):
            continue
        pre = " ".join(t[max(0, m.start() - 40):m.start()].split()[-4:])
        if re.search(lo_adj, pre) or re.search(r"\b(flat|smooth)\b", t[m.end():m.end() + 10]):
            add_q("relief", "lt", _quantile_level(t, m.span(), "lt"), m.span())
        elif re.search(hi_adj, pre) or m.group(2) in ("bumpy", "uneven", "hilly", "rugged", "wavy"):
            add_q("relief", "gt", _quantile_level(t, m.span(), "gt"), m.span())
    # roughness as a criterion
    for m in re.finditer(r"\b(very |most |extremely |really |the )?(rough(est|er)?)\b(?! (estimate|idea|guess|sketch|location|position|area of|draft))", t):
        pre_r = t[max(0, m.start() - 40):m.start()]
        if re.search(r"(measure|quantify|characteri[sz]e|assess|evaluate|map|check|determine|get|obtain|analy[sz]e|report|compare|study|probe|collect)\w* (the |surface |local |their |its |areal )*$", pre_r):
            continue
        if re.search(r"roughness", t[m.start():m.end() + 4]):
            continue
        add_q("roughness", "gt", _quantile_level(t, m.span(), "gt"), m.span())
    m = re.search(r"\b(high|large|elevated|significant|notable|higher|strong|greatest|highest|maximum|most) (local |surface |areal )?roughness\b|\broughness (is |that is )?(high|large|elevated)\b", t)
    if m and "roughness" not in have_q:
        add_q("roughness", "gt", _quantile_level(t, m.span(), "gt"), m.span())
    m = re.search(r"\b(smooth(est|er)?|flat(test)?|featureless|polished|mirror-like|pristine|low(est)? roughness|least rough|minimal roughness)\b", t)
    if m and "roughness" not in have_q and not re.search(r"flat(-| )?field|flat(ten)\w*|flat background", t):
        add_q("roughness", "lt", _quantile_level(t, m.span(), "lt"), m.span())
    # depth / height
    m = re.search(r"(?<!how )\b(very |extremely |the )?(deep(er|est)?)\b(?! (learning|dive|look|(are|is) (they|it)))", t)
    if m and "depth" not in have_q:
        add_q("depth", "gt", _quantile_level(t, m.span(), "gt"), m.span())
    m = re.search(r"\b(shallow(er|est)?)\b", t)
    if m and "depth" not in have_q:
        add_q("depth", "lt", _quantile_level(t, m.span(), "lt"), m.span())
    m = re.search(r"(?<!how )\b(very |extremely |the )?(tall(er|est)?|protrud\w* (strongly|a lot|the most)|highest (protrusions?|bumps?|particles?|domains?|features?)|stand(s|ing)? (up|proud))\b", t)
    if m and "height" not in have_q:
        add_q("height", "gt", _quantile_level(t, m.span(), "gt"), m.span())
    # size
    m = re.search(r"\b(very |the |extremely )?(large(r|st)?|big(ger|gest)?|huge|sizeable|sizable|major)\b(?![- ](relief|roughness|area of|number|field|scan|budget|topograph\w*|height|depth|amount))", t)
    if m and "size" not in have_q and not re.search(r"large (relief|height|depth|roughness|topograph|stiffness)", t[m.start():m.end() + 14]):
        add_q("size", "gt", _quantile_level(t, m.span(), "gt"), m.span())
    m = re.search(r"\b(very |the |extremely )?(small(er|est)?|tiny|little|minor|fine)\b(?![- ](relief|roughness|field|area|budget|number|amount|scan|topograph\w*|height|depth))", t)
    if m and "size" not in have_q and not re.search(r"\b(little|minor) (relief|topograph|roughness)|fine (field|area)|small (number|budget|amount)", t[m.start():m.end() + 14]):
        add_q("size", "lt", _quantile_level(t, m.span(), "lt"), m.span())
    m = re.search(r"\b(elongat\w*|needle-?like|long and thin|high aspect ratio|stringy|streak\w*|lath\w*)\b", t)
    if m and "elongation" not in have_q:
        add_q_val = Criterion("elongation", "gt", value=2.0, unit="ratio")
        crits.append(add_q_val)
        have_q.add("elongation")
    m = re.search(r"\b(round|circular|equiaxed|compact|blob-?like)\b", t)
    if m and "elongation" not in have_q:
        crits.append(Criterion("elongation", "lt", value=1.5, unit="ratio"))
        have_q.add("elongation")
    m = re.search(r"\b(steep(est|er)?|sharp edges?|high slopes?|large slopes?|steep(ly)? (sloped|inclined)|steep walls?)\b", t)
    if m and "slope" not in have_q:
        add_q("slope", "gt", _quantile_level(t, m.span(), "gt"), m.span())
    m = re.search(r"\b(sticky|high adhesion|adhesive|low adhesion|less sticky|non-?sticky)\b", t)
    if m and "adhesion_ratio" not in have_q and spec.goal.measurement != "stiffness":
        lowside = re.search(r"low adhesion|less sticky|non-?sticky", m.group(0))
        add_q("adhesion_ratio", "lt" if lowside else "gt", 0.25 if lowside else 0.75, m.span())

    t = t_full

    # ---- constraints
    c = spec.constraints
    m = re.search(rf"{_NUM}[- ]?(h|hr|hrs|hours?)\b(?: and {_NUM} ?(min|mins|minutes))?", t)
    tb = None
    if m:
        tb = float(m.group(1)) * 60 + (float(m.group(3)) if m.group(3) else 0)
    m2 = re.search(rf"{_NUM}[- ]?(min|mins|minutes|minute)\b", t)
    if tb is None and m2:
        tb = float(m2.group(1))
    m3 = re.search(r"\b(an|one|1) hour and a half\b|\bhalf an hour\b|\bhalf hour\b|\bquarter of an hour\b|\b(an|one|1) hour\b|\b(a|one) coffee break\b", t)
    if tb is None and m3:
        w = m3.group(0)
        tb = 90.0 if "and a half" in w else 30.0 if "half" in w else 15.0 if "quarter" in w else 15.0 if "coffee" in w else 60.0
    m4 = re.search(rf"{_NUM} ?(s|sec|secs|seconds)\b", t)
    if tb is None and m4 and re.search(r"budget|total|in|within|only have|spend", t):
        tb = float(m4.group(1)) / 60
    if tb is not None and re.search(r"(budget|in|within|under|only|have|spend|no more than|at most|less than|max|allow|limit|got|quick|total|minutes? of|hours? of|time)", t):
        c.time_budget_min = tb
    m = re.search(rf"\b(top|best|first|at most|up to|no more than|maximum of|max(?:imum)?|only|just|pick|choose|select|give me|recommend|suggest|list|find|show me|show|rank|return|propose|the) {_NUM} ?(?:(?:most|best|top|highest|deepest|tallest|largest|roughest|smoothest|likely|promising|candidate|good|interesting|certain|confident|probable|reliable|obvious|clear|prominent|different|separate|distinct|afm|scan|measurement|eds|[a-z]+-[a-z]+)\s+){{0,3}}(sites?|locations?|spots?|places?|regions?|areas?|scans?|boxes|candidates?|features?|targets?|positions?|points?|pits?|particles?|domains?|grains?|inclusions?|scratches?|filaments?|bumps?|protrusions?|frames?|images?|spectra|ones?)\b", t)
    if not m:
        m = re.search(rf"\b{_NUM} (sites?|locations?|spots?|places?|scans?|boxes|candidates?|targets?|positions?|points?)\s*(max|maximum|at most|tops|or fewer|or less)\b", t)
    if not m:
        m = re.search(rf"\b(top|best) {_NUM}\b", t)
    if m:
        n = float([g for g in m.groups() if g and re.fullmatch(_NUM, g)][0])
        if n == int(n) and 1 <= n <= 100:
            c.max_sites = int(n)
    m = re.search(r"\b(the single best|the best one|one site|a single site|single location|only one)\b", t)
    if m and c.max_sites is None:
        c.max_sites = 1
    m = re.search(rf"\b(confidence|certainty|probability|sure|certain)\b[^.;]{{0,20}}?(more than|above|over|at least|of|>=|exceeding)?\s*{_NUM}\s*(%|percent)?|{_NUM}\s*(%|percent) (sure|confident|certain|confidence|probability)", t)
    if m:
        v = float([g for g in m.groups() if g and re.fullmatch(_NUM, g)][0])
        v = v / 100 if v > 1 else v
        if 0 < v <= 1:
            c.min_confidence = v
    elif re.search(r"\b(high(ly)?[- ]confiden\w*|confident ones|only (the )?(sure|certain|confident)|certain ones|reliable ones|only reliable|well-?established|high certainty|sure bets?|definite)\b", t) \
            and not re.search(rf"{_NUM} most (certain|confident|reliable|sure)", t):
        c.min_confidence = 0.8
    if re.search(r"\b((outside|beyond|away from) (of )?(the )?([a-z]+ )?(afm|scan|scanned|measured)|not (yet )?(covered|scanned|measured|imaged) by|not (yet |already )?(scanned|covered)|no afm (data|coverage)|without afm (data|coverage)|where (there is|we have) no afm|unscanned|new (areas?|regions?|places?)|not in the (existing )?afm|haven't (been )?scanned|unmeasured|not already measured|missing afm|lacking afm)\b[^.;]{0,30}", t) and re.search(r"afm|scan|measured|covered|unscanned|new (area|region|place)", t):
        c.coverage = "outside_afm"
    elif re.search(r"\b(within|inside|in|covered by|under) (the )?([a-z]+ )?afm (scan|area|field|footprint|frame|image|coverage|data)|\balready (scanned|imaged|measured) (by|with) (the )?afm\b|\bwhere (we|there) (already )?(have|is) afm\b|\bwith afm coverage\b", t):
        c.coverage = "within_afm"
    excl = set()
    inst_words = {"afm": r"afm|atomic force|probe microscop\w*|tip", "eds": r"eds|edx|edxs|x-ray|spectr\w*", "se": r"se\b|secondary electron|sem imag\w*|sem images?", "bsd": r"bsd|backscatter\w*|bse"}
    for ins, pat in inst_words.items():
        if re.search(rf"\b(no|without|don't use|do not use|not using|avoid(ing)?|skip(ping)?|exclude|excluding|no more|never use|can't use|cannot use|isn't available|unavailable|is down|is broken|not available)\b[^.;]{{0,12}}\b({pat})\b(?! (data|coverage|scans?|yet|images?|maps?|area|footprint))|\b({pat})\b[^.;]{{0,15}}\b(is down|is broken|unavailable|isn't available|is not available|not available|offline|out of service)", t):
            excl.add(ins)
    m = re.search(r"\b(only|just|exclusively|purely) (use |using |with )?(the )?(afm|eds|edx|sem|se|bsd|electron (imaging|microscopy))\b|\b(afm|eds|sem|bsd)[- ]only\b", t)
    if m:
        w = m.group(0)
        keep = {"afm"} if "afm" in w else {"eds"} if re.search(r"eds|edx", w) else {"se", "bsd"} if re.search(r"sem|electron", w) else {"bsd"} if "bsd" in w else {"se"}
        excl |= set(INSTRUMENTS) - keep
    c.exclude_instruments = sorted(excl)
    if re.search(r"\b(re-?measure|re-?scan|again|repeat(ed)?|even if (already )?(scanned|measured)|already (scanned|measured) (areas|regions|places) too|including already)\b", t):
        c.avoid_remeasure = False

    spec.criteria = crits
    if spec.scope.field != "any" and spec.scope.sample == "any":
        spec.scope.sample = {"fine": "polymer", "broad": "polymer", "60um": "wire", "main": "brass"}[spec.scope.field]

    # ---- consistency checks
    spec = normalize(spec)
    reason, q = semantic_conflicts(spec)
    if reason:
        return clar(reason, q)
    errs = validate(spec)
    if errs:
        return clar("ambiguous", "Could not map the request: " + "; ".join(errs[:3]))
    if not spec.criteria and spec.goal.measurement == "locate_only":
        return clar("ambiguous", "What should be found (material, feature type, relief, size) or measured (roughness, step height, composition, stiffness)?")
    return (spec, tr) if return_trace else spec


# ----------------------------------------------------------------------------- LLM backend (no network here)

SYSTEM_PROMPT = """You translate a microscopist's request into a QuerySpec JSON object for an AI-guided correlative \
microscope (Quantum Design FusionScope: SEM secondary electrons (SE), four-quadrant backscatter detector (BSD), EDS, and \
AFM with FIRE force-curve mapping inside the SEM).

Samples available: brass (two-phase Cu-Zn: alpha = Cu-rich, beta = Zn-rich; one field "main"), polymer (PS/LDPE \
phase-separated film on Si; fields "fine" and "broad"; soft domains in a stiffer matrix; which phase is PS and which \
LDPE has not been determined, so map a user's "LDPE"/"PS" wording to soft_phase/stiff_phase as the user's own \
assumption), wire (Nb3Sn \
superconducting wire; field "60um"; Nb-Sn filaments in a Cu matrix).

Rules:
1. Output exactly one JSON object that validates against the schema below. Every key must be present. No prose, no code fences.
2. Use only the enumerated values. Never invent new keys or values.
3. Canonical units: relief/height/depth/roughness in nm; size in um; area in um2; zn_fraction as a fraction 0-1; \
stiffness_ratio/adhesion_ratio as ratio to matrix; slope in deg. Convert (0.2 um deep -> depth gt 200 nm).
4. Vague adjectives become quantiles of the field's features (unit "quantile"): notable/high/large/rough/deep/tall/\
significant/pronounced -> gt 0.75; very/most/extreme -> gt 0.9; low/small/smooth/shallow/flat -> lt 0.25; very low/\
smoothest -> lt 0.1.
5. "Measure roughness" is goal.measurement "roughness"; "rough regions" is a roughness criterion. Find/locate only -> \
"locate_only".
6. scope.sample: the sample named; else implied by a sample-specific material or kind (soft_phase/stiff_phase/domain -> \
polymer; zn_rich -> brass; nb_rich/sn_rich/filament/plateau -> wire); else "any". Cu-rich alone implies "any". \
scope.field is "any" unless a field is named.
7. Negations: a negated material or kind uses relation "is_not"; a negated comparison flips gt/lt.
8. "The N deepest/roughest/largest X" is ranking (property_value or size) with max_sites N and no threshold criterion; \
"which X are deepest" is a gt 0.9 quantile criterion. Grain/phase/region words that only restate a material add no kind. \
Spatial relations ("near the inclusion") are dropped.
9. If the request is not about these samples or this instrument, asks for a measurement the instrument cannot make \
(XRD, EBSD, TEM, Raman, hardness, conductivity, ...), names a property the sample does not have, has contradictory \
limits, or has no identifiable target, set clarification_needed true with a clarification_reason and a short \
clarification_question, and leave every other field at its default (empty criteria, goal locate_only, ...)."""


def default_spec_dict() -> dict:
    return QuerySpec().to_dict()


def render_llm_messages(text: str, examples: list[tuple[str, dict]] | None = None, n_shots: int = 8,
                        include_schema: bool = True) -> list[dict]:
    """Chat messages (system + few-shot user/assistant pairs + the request) for any chat model.

    examples: (request, gold spec dict) pairs; default: `FEW_SHOT` below (written by hand, not from the
    benchmark test set)."""
    ex = (examples if examples is not None else FEW_SHOT)[:n_shots]
    sys = SYSTEM_PROMPT
    if include_schema:
        sys += "\n\nJSON Schema:\n" + json.dumps(json_schema(), separators=(",", ":"))
    msgs = [{"role": "system", "content": sys}]
    for req, gold in ex:
        msgs.append({"role": "user", "content": req})
        msgs.append({"role": "assistant", "content": json.dumps(QuerySpec.from_dict(gold).to_dict(), separators=(",", ":"))})
    msgs.append({"role": "user", "content": text})
    return msgs


def render_llm_prompt(text: str, **kw) -> str:
    """Single-string version of `render_llm_messages` for completion-style / local models."""
    parts = []
    for m in render_llm_messages(text, **kw):
        parts.append(f"<|{m['role']}|>\n{m['content']}")
    parts.append("<|assistant|>\n")
    return "\n".join(parts)


_ENUM_SYNONYMS = {
    "copper_rich": "cu_rich", "alpha": "cu_rich", "alpha_phase": "cu_rich", "cu-rich": "cu_rich",
    "zinc_rich": "zn_rich", "beta": "zn_rich", "beta_phase": "zn_rich", "zn-rich": "zn_rich",
    "soft": "soft_phase", "soft_domain": "soft_phase", "soft_domains": "soft_phase", "ldpe": "soft_phase",
    "stiff": "stiff_phase", "matrix": "stiff_phase", "ps": "stiff_phase",
    "pits": "pit", "particles": "particle", "scratches": "scratch", "domains": "domain", "inclusions": "inclusion",
    "boundaries": "boundary", "protrusions": "protrusion", "filaments": "filament", "steps": "step",
    "rms_roughness": "roughness", "sq": "roughness", "rough": "roughness", "diameter": "size",
    "greater_than": "gt", ">": "gt", "less_than": "lt", "<": "lt", "above": "gt", "below": "lt",
    "eq": "is", "==": "is", "=": "is", "not": "is_not", "!=": "is_not", "isnot": "is_not",
    "µm": "um", "μm": "um", "micron": "um", "microns": "um", "nanometer": "nm", "nanometers": "nm",
    "percentile": "quantile", "quantiles": "quantile", "um^2": "um2", "µm2": "um2", "degrees": "deg",
    "step": "step", "stepheight": "step_height", "step-height": "step_height", "height": "height",
    "imaging": "high_res_imaging", "high_resolution": "high_res_imaging", "eds": "composition",
    "locate": "locate_only", "find": "locate_only", "none": None, "null": None,
}


def _extract_json(raw: str) -> dict | None:
    s = raw.strip()
    s = re.sub(r"^```(?:json)?\s*|\s*```$", "", s)
    try:
        return json.loads(s)
    except Exception:
        pass
    start = s.find("{")
    while start >= 0:
        depth = 0
        for i in range(start, len(s)):
            if s[i] == "{":
                depth += 1
            elif s[i] == "}":
                depth -= 1
                if depth == 0:
                    try:
                        return json.loads(s[start:i + 1])
                    except Exception:
                        break
        start = s.find("{", start + 1)
    return None


def _repair_enum(v, vocab, repairs, where):
    if v is None or v in vocab:
        return v
    k = str(v).strip().lower().replace(" ", "_")
    k2 = _ENUM_SYNONYMS.get(k, k)
    if k2 in vocab:
        repairs.append(f"{where}: {v!r} -> {k2!r}")
        return k2
    close = difflib.get_close_matches(k, [x for x in vocab if x is not None], n=1, cutoff=0.8)
    if close:
        repairs.append(f"{where}: {v!r} -> {close[0]!r}")
        return close[0]
    return v


def validate_llm_output(raw: str | dict) -> tuple[QuerySpec | None, list[str], list[str]]:
    """Repair or reject a model's output. Returns (spec or None, repairs applied, errors remaining).

    Repairs: code fences / surrounding prose stripped; enum spellings and synonyms mapped; unknown keys
    dropped; missing keys defaulted; length units converted to the canonical unit; percentages to
    fractions/quantiles; reversed between bounds swapped. Anything still invalid is rejected."""
    repairs: list[str] = []
    d = raw if isinstance(raw, dict) else _extract_json(raw)
    if d is None:
        return None, repairs, ["no JSON object found"]
    if not isinstance(d, dict):
        return None, repairs, ["top level is not an object"]
    d = copy.deepcopy(d)
    out = default_spec_dict()
    for k in list(d):
        if k not in out:
            repairs.append(f"dropped unknown key {k!r}")
            d.pop(k)
    out["clarification_needed"] = bool(d.get("clarification_needed", False))
    out["clarification_reason"] = _repair_enum(d.get("clarification_reason"), CLARIFICATION_REASONS + [None], repairs, "clarification_reason")
    out["clarification_question"] = d.get("clarification_question")
    sc = d.get("scope") or {}
    if isinstance(sc, dict):
        out["scope"]["sample"] = _repair_enum(sc.get("sample", "any"), SAMPLES, repairs, "scope.sample")
        f = sc.get("field", "any")
        f = str(f).replace(" ", "").replace("µ", "u") if f is not None else "any"
        out["scope"]["field"] = _repair_enum(f, FIELDS, repairs, "scope.field")
    crits = []
    for i, c in enumerate(d.get("criteria") or []):
        if not isinstance(c, dict):
            repairs.append(f"criteria[{i}] not an object: dropped")
            continue
        cc = {k: c.get(k) for k in Criterion.__dataclass_fields__}
        for k in set(c) - set(cc):
            repairs.append(f"criteria[{i}]: dropped key {k!r}")
        cc["quantity"] = _repair_enum(cc["quantity"], QUANTITIES, repairs, f"criteria[{i}].quantity")
        cc["relation"] = _repair_enum(cc["relation"], RELATIONS, repairs, f"criteria[{i}].relation")
        cc["unit"] = _repair_enum(cc["unit"] or "none", UNITS, repairs, f"criteria[{i}].unit")
        cc["material"] = _repair_enum(cc["material"], MATERIALS + [None], repairs, f"criteria[{i}].material")
        cc["kind"] = _repair_enum(cc["kind"], KINDS + [None], repairs, f"criteria[{i}].kind")
        cc["cause"] = _repair_enum(cc["cause"], CAUSES + [None], repairs, f"criteria[{i}].cause")
        cc["strength"] = _repair_enum(cc["strength"] or "required", STRENGTHS, repairs, f"criteria[{i}].strength")
        q = cc["quantity"]
        if q in CANONICAL_UNIT and q not in CATEGORICAL:
            want = CANONICAL_UNIT[q]
            for a in ("value", "value_max"):
                if isinstance(cc[a], str):
                    try:
                        cc[a] = float(re.sub(r"[^\d.eE+-]", "", cc[a]))
                        repairs.append(f"criteria[{i}].{a}: string -> number")
                    except ValueError:
                        pass
            u = cc["unit"]
            conv = {("um", "nm"): 1000.0, ("nm", "um"): 1e-3}
            if u != want and (u, want) in conv:
                f = conv[(u, want)]
                cc["value"] = None if cc["value"] is None else cc["value"] * f
                cc["value_max"] = None if cc["value_max"] is None else cc["value_max"] * f
                repairs.append(f"criteria[{i}]: converted {u} -> {want}")
                cc["unit"] = want
            if cc["unit"] == "quantile" and cc["value"] is not None and 1 < cc["value"] <= 100:
                cc["value"] /= 100
                if cc["value_max"] is not None:
                    cc["value_max"] /= 100
                repairs.append(f"criteria[{i}]: percentile -> quantile fraction")
            if q == "zn_fraction" and cc["unit"] == "fraction" and cc["value"] is not None and 1 < cc["value"] <= 100:
                cc["value"] /= 100
                repairs.append(f"criteria[{i}]: percent -> fraction")
            if cc["unit"] == "none":
                cc["unit"] = want
                repairs.append(f"criteria[{i}]: unit none -> {want}")
        elif q in CATEGORICAL:
            if cc["relation"] in ("gt", "lt", "between"):
                repairs.append(f"criteria[{i}]: relation {cc['relation']} -> is")
                cc["relation"] = "is"
            slot = CATEGORICAL[q]
            if cc[slot] is None:
                for other in ("material", "kind", "cause"):
                    if other != slot and cc[other] is not None:
                        pass
        crits.append(cc)
    out["criteria"] = crits
    g = d.get("goal") or {}
    if isinstance(g, str):
        g = {"measurement": g}
    out["goal"]["measurement"] = _repair_enum(g.get("measurement", "locate_only"), MEASUREMENTS, repairs, "goal.measurement")
    out["goal"]["scale_um"] = g.get("scale_um")
    cons = d.get("constraints") or {}
    for k in out["constraints"]:
        if k in cons:
            out["constraints"][k] = cons[k]
    ex = out["constraints"].get("exclude_instruments") or []
    if isinstance(ex, str):
        ex = [ex]
    out["constraints"]["exclude_instruments"] = [_repair_enum(x, INSTRUMENTS, repairs, "exclude_instruments") for x in ex]
    out["constraints"]["coverage"] = _repair_enum(out["constraints"].get("coverage") or "any", COVERAGES, repairs, "coverage")
    if out["constraints"].get("avoid_remeasure") is None:
        out["constraints"]["avoid_remeasure"] = True
    mc = out["constraints"].get("min_confidence")
    if isinstance(mc, (int, float)) and 1 < mc <= 100:
        out["constraints"]["min_confidence"] = mc / 100
        repairs.append("min_confidence percent -> fraction")
    rk = d.get("ranking") or {}
    if isinstance(rk, dict):
        out["ranking"]["order_by"] = _repair_enum(rk.get("order_by", "match_probability"), ORDER_BY, repairs, "ranking.order_by")
        out["ranking"]["quantity"] = _repair_enum(rk.get("quantity"), QUANTITIES + [None], repairs, "ranking.quantity")
    out["schema_version"] = SCHEMA_VERSION
    try:
        spec = QuerySpec.from_dict(out)
    except (ValueError, TypeError) as e:
        return None, repairs, [str(e)]
    errs = schema_errors(spec.to_dict())
    if errs:
        return None, repairs, errs
    return spec, repairs, []


LLMCallable = Callable[[list[dict]], str]


def parse(text: str, backend: str = "rules", llm: LLMCallable | None = None, fallback: str | None = "rules",
          **kw) -> QuerySpec:
    """One interface for every parser.

    backend "rules": `parse_rules`. backend "llm": `llm(render_llm_messages(text))` must return the model's
    text (any chat model; no network call is made by this module); the output is repaired or rejected by
    `validate_llm_output`. On rejection, falls back to `fallback` ("rules"), or returns a clarification
    spec (fallback=None)."""
    if backend == "rules":
        return parse_rules(text)
    if backend == "llm":
        if llm is None:
            raise ValueError("backend='llm' needs llm=callable(messages)->str; none is configured (no API key in this repo)")
        raw = llm(render_llm_messages(text, **kw))
        spec, repairs, errs = validate_llm_output(raw)
        if spec is not None:
            return spec
        if fallback == "rules":
            return parse_rules(text)
        return normalize(QuerySpec(clarification_needed=True, clarification_reason="ambiguous",
                                   clarification_question="The model output could not be validated: " + "; ".join(errs[:2])))
    raise ValueError(f"unknown backend {backend!r}")


# ----------------------------------------------------------------------------- comparison (benchmark scoring)

SCORED_FIELDS = ["clarification_needed", "clarification_reason", "scope.sample", "scope.field", "criteria",
                 "criteria.quantities", "goal.measurement", "goal.scale_um", "constraints.time_budget_min",
                 "constraints.max_sites", "constraints.min_confidence", "constraints.coverage",
                 "constraints.exclude_instruments", "constraints.avoid_remeasure", "ranking.order_by",
                 "ranking.quantity"]


def _get(d: dict, path: str):
    if path == "criteria":
        return sorted(json.dumps(c, sort_keys=True) for c in d["criteria"])
    if path == "criteria.quantities":
        return sorted({(c["quantity"], c["relation"] in ("is", "gt", "between")) for c in d["criteria"]})
    a, *b = path.split(".")
    v = d[a]
    for k in b:
        v = v[k]
    return v


def compare_specs(pred: QuerySpec | dict, gold: QuerySpec | dict) -> dict:
    """Exact match plus per-field agreement and criterion-level TP/FP/FN (order-insensitive)."""
    p = pred.to_dict() if isinstance(pred, QuerySpec) else QuerySpec.from_dict(pred).to_dict()
    g = gold.to_dict() if isinstance(gold, QuerySpec) else QuerySpec.from_dict(gold).to_dict()
    p2 = {k: v for k, v in p.items() if k != "clarification_question"}
    g2 = {k: v for k, v in g.items() if k != "clarification_question"}
    out = {"exact": p2 == g2, "fields": {f: _get(p, f) == _get(g, f) for f in SCORED_FIELDS}}
    pc = [json.dumps(c, sort_keys=True) for c in p["criteria"]]
    gc = [json.dumps(c, sort_keys=True) for c in g["criteria"]]
    tp = len([c for c in pc if c in gc])
    out["crit_tp"], out["crit_fp"], out["crit_fn"] = tp, len(pc) - tp, len(gc) - tp
    return out


# ----------------------------------------------------------------------------- few-shot examples (hand-written)

def _c(q, rel, value=None, unit=None, **kw):
    d = {"quantity": q, "relation": rel, "value": value, "value_max": kw.pop("value_max", None),
         "unit": unit or ("none" if q in CATEGORICAL else CANONICAL_UNIT[q]), "material": None, "kind": None,
         "cause": None, "strength": kw.pop("strength", "required")}
    d.update(kw)
    return d


FEW_SHOT: list[tuple[str, dict]] = [
    ("Find Cu-rich regions with notable surface relief and recommend where to measure roughness",
     {"criteria": [_c("material", "is", material="cu_rich"), _c("relief", "gt", 0.75, "quantile")],
      "goal": {"measurement": "roughness", "scale_um": None}}),
    ("On the polymer fine field, which soft domains stick up more than 20 nm? I'd like their stiffness mapped, max 4 sites.",
     {"scope": {"sample": "polymer", "field": "fine"},
      "criteria": [_c("material", "is", material="soft_phase"), _c("kind", "is", kind="domain"), _c("height", "gt", 20.0)],
      "goal": {"measurement": "stiffness", "scale_um": None}, "constraints": {"max_sites": 4}}),
    ("brass: pits deeper than 0.1 um, give me AFM line profiles, 15 minutes total",
     {"scope": {"sample": "brass", "field": "any"},
      "criteria": [_c("kind", "is", kind="pit"), _c("depth", "gt", 100.0)],
      "goal": {"measurement": "step_height", "scale_um": None}, "constraints": {"time_budget_min": 15}}),
    ("Show me particles whose contrast is compositional, not topographic, and confirm them with EDS. No AFM please.",
     {"criteria": [_c("kind", "is", kind="particle"), _c("contrast_cause", "is", cause="composition")],
      "goal": {"measurement": "composition", "scale_um": None}, "constraints": {"exclude_instruments": ["afm"]}}),
    ("Can you run XRD on the wire to check the Nb3Sn phase?",
     {"clarification_needed": True, "clarification_reason": "unsupported_measurement",
      "clarification_question": "The FusionScope cannot do X-ray diffraction. Would EDS point spectra on the filaments help?"}),
    ("Smoothest beta-phase areas outside the existing AFM scan, for a reference roughness at 2 um windows",
     {"criteria": [_c("material", "is", material="zn_rich"), _c("roughness", "lt", 0.1, "quantile")],
      "goal": {"measurement": "roughness", "scale_um": 2.0}, "constraints": {"coverage": "outside_afm"}}),
    ("filaments in the wire larger than 2 microns, roughest first, top 5",
     {"scope": {"sample": "wire", "field": "any"},
      "criteria": [_c("kind", "is", kind="filament"), _c("size", "gt", 2.0)],
      "constraints": {"max_sites": 5}, "ranking": {"order_by": "property_value", "quantity": "roughness"}}),
    ("Find features taller than 200 nm that are also lower than 50 nm",
     {"clarification_needed": True, "clarification_reason": "contradictory",
      "clarification_question": "Height > 200 nm and < 50 nm cannot both hold. Which limit did you mean?"}),
    ("Where are the best landmarks to tighten the AFM-to-SEM registration on brass? Only high-confidence ones.",
     {"scope": {"sample": "brass", "field": "any"}, "goal": {"measurement": "registration", "scale_um": None},
      "constraints": {"min_confidence": 0.8}}),
    ("Elongated scratches that are not in the Cu-rich phase, higher-mag SE images please",
     {"criteria": [_c("kind", "is", kind="scratch"), _c("material", "is_not", material="cu_rich"),
                   _c("elongation", "gt", 2.0)],
      "goal": {"measurement": "high_res_imaging", "scale_um": None}}),
]
