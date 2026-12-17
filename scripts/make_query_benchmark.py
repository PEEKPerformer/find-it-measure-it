"""Build and score the natural-language -> QuerySpec benchmark (Task 3).

    .venv/bin/python -I scripts/make_query_benchmark.py            # generate train/val, expand held-out test
    .venv/bin/python -I scripts/make_query_benchmark.py --eval     # also score the rule baseline on every split

Outputs (benchmarks/queries/):
    train.jsonl, val.jsonl        programmatic (request, gold spec) pairs; val uses template families AND
                                  synonym-bank entries that never occur in train
    heldout_test.jsonl            the hand-written test set (heldout_test.source.jsonl), expanded to full
                                  gold specs; written by hand, not from the templates
    baseline_rules.json / .md     rule-baseline scores (with --eval)
    README.md                     the format (written by this script)

Each JSONL line: {"id", "split", "family", "tags", "text", "spec"} where "spec" is a full, normalised
QuerySpec dict (fimi.query.QuerySpec.to_dict(); validates against schemas/query_spec.schema.json).
No sponsor data values are embedded: texts use element names, sample types and generic numbers only.
"""
from __future__ import annotations

import argparse
import json
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

from fimi.query import (CANONICAL_UNIT, CATEGORICAL, SCORED_FIELDS, QuerySpec, compare_specs, parse_rules,
                        schema_errors, write_schema)

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "benchmarks" / "queries"

# ----------------------------------------------------------------------------- phrase banks
# Every bank is split: entries listed after the "|" marker are reserved for the validation split.


def bank(*items):
    """bank("a", "b", "|", "c") -> {"train": [a, b], "val": [c]}; without a marker both splits share all."""
    if "|" in items:
        i = items.index("|")
        return {"train": list(items[:i]), "val": list(items[i + 1:])}
    return {"train": list(items), "val": list(items)}


SAMPLE_PHR = {
    "brass": bank("brass", "the brass sample", "the Cu-Zn alloy", "the duplex brass", "|", "the two-phase brass", "the 60/40 brass", "brass specimen"),
    "polymer": bank("the polymer", "the polymer film", "the PS/LDPE film", "|", "the PS/LDPE blend", "the polymer blend", "the polystyrene/polyethylene film"),
    "wire": bank("the wire", "the Nb3Sn wire", "the superconducting wire", "|", "the superconductor", "the Nb3Sn strand", "the superconducting strand"),
}
FIELD_PHR = {
    "main": bank("the main field", "|", "the main area"),
    "fine": bank("the fine field", "the fine area", "|", "the fine-field scan"),
    "broad": bank("the broad field", "the broad area", "|", "the wide field"),
    "60um": bank("the 60 um field", "|", "the 60 µm field"),
}
# material adjective phrases per (material, sample)
MAT_PHR = {
    ("cu_rich", "brass"): bank("Cu-rich", "copper-rich", "alpha-phase", "Zn-poor", "low-zinc", "|", "α-phase", "zinc-depleted", "zinc-poor", "copper rich"),
    ("cu_rich", "wire"): bank("Cu-rich", "copper-rich", "Cu matrix", "|", "copper stabiliser", "copper-matrix"),
    ("zn_rich", "brass"): bank("Zn-rich", "zinc-rich", "beta-phase", "Cu-poor", "|", "β-phase", "copper-poor", "high-zinc"),
    ("nb_rich", "wire"): bank("Nb-rich", "niobium-rich", "|", "niobium", "Nb"),
    ("sn_rich", "wire"): bank("Sn-rich", "tin-rich", "|", "tin-bearing", "Sn-bearing"),
    ("soft_phase", "polymer"): bank("soft", "compliant", "LDPE-like", "low-stiffness", "|", "softer", "LDPE-rich", "low-modulus"),
    ("stiff_phase", "polymer"): bank("stiff-matrix", "PS-rich", "glassy", "|", "PS-like", "high-stiffness"),
    ("foreign_particle", "brass"): bank("Pb", "lead", "Mn-rich", "|", "Fe-rich", "manganese", "foreign"),
    ("foreign_particle", "polymer"): bank("debris", "contaminant", "|", "foreign", "dust"),
}
SAMPLE_MATERIALS = {"brass": ["cu_rich", "zn_rich", "foreign_particle"], "polymer": ["soft_phase", "stiff_phase", "foreign_particle"],
                    "wire": ["cu_rich", "nb_rich", "sn_rich"]}
KIND_PHR = {
    "pit": bank("pits", "holes", "depressions", "|", "voids", "dimples", "craters"),
    "inclusion": bank("inclusions", "|", "inclusion"),
    "particle": bank("particles", "precipitates", "|", "specks", "particulates"),
    "scratch": bank("scratches", "grooves", "|", "polishing marks", "furrows"),
    "domain": bank("domains", "islands", "|", "droplets"),
    "boundary": bank("phase boundaries", "interfaces", "|", "boundaries"),
    "protrusion": bank("bumps", "protrusions", "|", "hillocks", "asperities", "mounds"),
    "filament": bank("filaments", "|", "sub-elements"),
    "plateau": bank("plateaus", "|", "mesas"),
    "step": bank("steps", "|", "ledges"),
}
SAMPLE_KINDS = {"brass": ["pit", "inclusion", "particle", "scratch", "boundary", "protrusion"],
                "polymer": ["domain", "particle", "pit", "protrusion", "step"],
                "wire": ["filament", "plateau", "pit", "scratch", "boundary"]}
GENERIC_NOUN = bank("regions", "areas", "features", "zones", "|", "spots", "places", "parts")

# vague geometry: (quantity, relation, level, phrases-as-"with X", phrases-as-adjective)
VAGUE = [
    ("relief", "gt", 0.75, bank("notable surface relief", "significant relief", "pronounced topography", "strong height variations", "|", "noticeable relief", "considerable surface relief", "marked topography"), None),
    ("relief", "gt", 0.9, bank("very strong relief", "|", "extremely pronounced relief"), None),
    ("relief", "lt", 0.25, bank("little relief", "low relief", "|", "minimal topography", "hardly any relief"), None),
    ("roughness", "gt", 0.75, bank("high roughness", "|", "elevated roughness"), bank("rough", "|", "rougher")),
    ("roughness", "lt", 0.25, None, bank("smooth", "|", "polished")),
    ("roughness", "lt", 0.1, None, bank("very smooth", "|", "extremely smooth")),
    ("depth", "gt", 0.75, None, bank("deep", "|", "deeper")),
    ("depth", "lt", 0.25, None, bank("shallow", "|", "shallower")),
    ("height", "gt", 0.75, None, bank("tall", "|", "taller")),
    ("size", "gt", 0.75, None, bank("large", "big", "|", "sizeable")),
    ("size", "lt", 0.25, None, bank("small", "|", "tiny")),
    ("slope", "gt", 0.75, None, bank("steep", "|", "steep-walled")),
]
SHAPE = [("elongation", "gt", 2.0, bank("elongated", "|", "needle-like")), ("elongation", "lt", 1.5, bank("round", "|", "equiaxed"))]

NM_VALUES = [10, 15, 20, 25, 30, 40, 50, 75, 100, 150, 200, 250, 300, 400, 500]
UM_VALUES = [0.5, 1, 1.5, 2, 3, 5]


def render_nm(v, rng, split):
    opts = [f"{v:g} nm", f"{v:g}nm", f"{v:g} nanometers"]
    if v >= 100:
        opts += [f"{v / 1000:g} um", f"{v / 1000:g} µm"] if split == "train" else [f"{v / 1000:g} microns", f"{v / 1000:g}um"]
    return rng.choice(opts)


def render_um(v, rng, split):
    opts = [f"{v:g} um", f"{v:g} µm"] if split == "train" else [f"{v:g} microns", f"{v:g}um", f"{v * 1000:g} nm"]
    return rng.choice(opts)


NUMERIC = {
    # quantity: (relation, value bank, renderer, phrase templates)
    "depth": [("gt", bank("deeper than {v}", "more than {v} deep", "|", "with a depth over {v}", "at least {v} deep")),
              ("lt", bank("shallower than {v}", "|", "less than {v} deep"))],
    "height": [("gt", bank("taller than {v}", "protruding more than {v}", "|", "standing more than {v} above the surface", "higher than {v}")),
               ("lt", bank("lower than {v}", "|", "less than {v} tall"))],
    "relief": [("gt", bank("with more than {v} of relief", "|", "with relief above {v}"))],
    "roughness": [("gt", bank("with Sq above {v}", "|", "with an rms roughness over {v}"))],
    "size": [("gt", bank("larger than {v}", "bigger than {v} across", "|", "over {v} in diameter", "wider than {v}")),
             ("lt", bank("smaller than {v}", "|", "under {v} across"))],
}

GOAL_PHR = {
    "roughness": bank("recommend where to measure roughness", "suggest where to measure surface roughness", "plan AFM roughness scans",
                      "pick sites for roughness measurements", "|", "propose areal roughness (Sq) measurements",
                      "tell me where to characterise the roughness", "quantify their roughness"),
    "step_height": bank("measure their depth", "get AFM line profiles", "measure the step height", "|", "profile them with the AFM", "quantify how deep they are"),
    "composition": bank("confirm the composition with EDS", "take EDS point spectra", "|", "check the chemistry by EDS", "verify what they are made of"),
    "stiffness": bank("map their stiffness", "measure stiffness with FIRE", "|", "characterise them mechanically", "measure their modulus"),
    "high_res_imaging": bank("take higher-resolution SE images", "zoom in with high-magnification SE", "|", "re-image them at higher magnification", "get close-up images"),
    "registration": bank("improve the AFM-SEM registration", "find landmarks for alignment", "|", "use them as fiducials to align AFM and SEM"),
    "locate_only": bank("", "list them", "|", "show me where they are"),
}
SCALE_PHR = bank("at {v} um windows", "using {v} um scans", "|", "on a {v} µm scale", "with {v} micron boxes")
BUDGET_PHR = bank("in {t} minutes", "within {t} min", "with a {t}-minute budget", "|", "in under {t} minutes", "{t} min max")
HOUR_PHR = bank(("within an hour", 60), ("in half an hour", 30), "|", ("in an hour and a half", 90), ("within 2 hours", 120))
SITES_PHR = bank("top {n}", "at most {n} sites", "no more than {n} locations", "|", "{n} sites max", "pick {n} spots", "up to {n} sites")
CONF_PHR = bank(("high confidence only", 0.8), ("at least 90% confidence", 0.9), "|", ("only if you are 95% sure", 0.95), ("only the confident ones", 0.8))
COVER_PHR = bank(("outside the existing AFM scan", "outside_afm"), ("inside the current AFM area", "within_afm"), "|",
                 ("only where we have no AFM data yet", "outside_afm"), ("within the AFM scan area", "within_afm"))
EXCL_PHR = bank(("no EDS", ["eds"]), ("AFM only", ["bsd", "eds", "se"]), ("without using EDS", ["eds"]), "|",
                ("don't use the AFM", ["afm"]), ("skip EDS", ["eds"]), ("only use the AFM", ["bsd", "eds", "se"]))
RANK_PHR = bank(("largest first", "size", None), ("roughest first", "property_value", "roughness"), ("sorted by depth", "property_value", "depth"), "|",
                ("biggest first", "size", None), ("ranked by height", "property_value", "height"), ("most efficient first", "information_per_time", None))
CAUSE_PHR = bank(("whose contrast is mainly topographic", "is", "topography"), ("with compositional contrast", "is", "composition"),
                 ("where the contrast is mixed", "is", "both"), "|", ("with ambiguous contrast", "is", "undetermined"),
                 ("whose contrast is not compositional", "is_not", "composition"), ("with contrast from both topography and composition", "is", "both"))

UNKNOWN_SAMPLES = bank("steel", "titanium", "graphene", "silicon wafer", "|", "aluminium alloy", "superalloy", "perovskite", "bone")
UNSUPPORTED = bank("hardness", "conductivity", "crystal orientation by EBSD", "XRD pattern", "|", "Raman spectrum", "critical current", "nanoindentation hardness", "TEM image")
OUT_SCOPE = bank("What's the weather tomorrow?", "Send an email to my advisor about this", "Write a poem about brass", "Book a flight to Boston",
                 "Order pizza for the group", "|", "Tell me a joke about microscopes", "What is the stock price of Quantum Design?", "Translate this into French",
                 "Schedule a meeting for Friday")
AMBIGUOUS = bank("Find stuff", "Show me something", "Help me out here", "Do it again", "|", "Look at the sample", "Can you check it?", "Analyse this")


def pick(rng, b, split):
    return rng.choice(b[split])


# ----------------------------------------------------------------------------- spec helpers

def crit(q, rel, value=None, unit=None, **kw):
    d = {"quantity": q, "relation": rel, "value": value, "value_max": kw.get("value_max"),
         "unit": unit or ("none" if q in CATEGORICAL else CANONICAL_UNIT[q]), "material": kw.get("material"),
         "kind": kw.get("kind"), "cause": kw.get("cause"), "strength": kw.get("strength", "required")}
    return d


def make_spec(sample=None, field=None, criteria=(), goal="locate_only", scale=None, **cons):
    d = {"scope": {"sample": sample or "any", "field": field or "any"}, "criteria": list(criteria),
         "goal": {"measurement": goal, "scale_um": scale},
         "constraints": {k: v for k, v in cons.items() if k in ("time_budget_min", "max_sites", "min_confidence", "coverage",
                                                               "exclude_instruments", "avoid_remeasure")},
         "ranking": cons.get("ranking", {"order_by": "match_probability", "quantity": None})}
    return QuerySpec.from_dict(d).to_dict()


def clar_spec(reason):
    return QuerySpec.from_dict({"clarification_needed": True, "clarification_reason": reason}).to_dict()


# ----------------------------------------------------------------------------- slot sampler

class Slots:
    """Random draw of every slot for one example; families decide which to render and how."""

    def __init__(self, rng, split, want_kind=0.6, want_mat=0.7):
        self.rng, self.split = rng, split
        r = rng.random()
        self.sample = None if r < 0.3 else rng.choice(["brass", "polymer", "wire"])
        smp = self.sample or rng.choice(["brass", "polymer", "wire"])   # the sample the content belongs to
        self.content_sample = smp
        self.field = None
        if self.sample and rng.random() < 0.25:
            self.field = rng.choice({"brass": ["main"], "polymer": ["fine", "broad"], "wire": ["60um"]}[smp])
        self.mat = rng.choice(SAMPLE_MATERIALS[smp]) if rng.random() < want_mat else None
        if self.mat == "foreign_particle":
            self.kind = "particle"
        else:
            self.kind = rng.choice(SAMPLE_KINDS[smp]) if rng.random() < want_kind else None
        if self.mat == "soft_phase" and self.kind is None and rng.random() < 0.5:
            self.kind = "domain"
        self.mat_neg = False
        self.kind_neg = False

    def sample_phrase(self):
        if not self.sample:
            return ""
        s = pick(self.rng, SAMPLE_PHR[self.sample], self.split)
        if self.field:
            f = pick(self.rng, FIELD_PHR[self.field], self.split)
            return self.rng.choice([f"{f} of {s}", f"{s}, {f}"])
        return s

    def noun_phrase(self, adj_extra=""):
        """e.g. 'deep Cu-rich pits' -> (text, criteria)"""
        rng, sp = self.rng, self.split
        crits = []
        words = []
        if adj_extra:
            words.append(adj_extra)
        if self.mat:
            words.append(pick(rng, MAT_PHR[(self.mat, self.content_sample)], sp))
            crits.append(crit("material", "is", material=self.mat))
        if self.kind:
            noun = pick(rng, KIND_PHR[self.kind], sp)
            crits.append(crit("kind", "is", kind=self.kind))
        else:
            noun = pick(rng, GENERIC_NOUN, sp)
        if self.mat == "foreign_particle" and self.kind == "particle" and words and words[-1] in ("debris", "dust"):
            noun = rng.choice(["particles", "specks"]) if sp == "train" else "specks"
        txt = " ".join(words + [noun])
        return txt, crits


def numeric_criterion(rng, split, sample):
    q = rng.choice(["depth", "height", "relief", "roughness", "size"] if sample != "wire" else ["depth", "height", "size", "roughness"])
    rel, phr = rng.choice(NUMERIC[q])
    if q == "size":
        v = rng.choice(UM_VALUES)
        vt = render_um(v, rng, split)
        val = float(v)
    else:
        v = rng.choice(NM_VALUES if q != "roughness" else [5, 10, 15, 20, 30, 50])
        vt = render_nm(v, rng, split)
        val = float(v)
    text = pick(rng, phr, split).format(v=vt)
    return text, crit(q, rel, val)


def vague_criterion(rng, split, as_adjective):
    opts = [v for v in VAGUE if (v[4] if as_adjective else v[3]) is not None]
    q, rel, lvl, with_b, adj_b = rng.choice(opts)
    b = adj_b if as_adjective else with_b
    return pick(rng, b, split), crit(q, rel, lvl, "quantile")


def constraints(rng, split, p=0.5):
    """Random constraint phrases -> (list of text fragments, dict of spec constraint fields)."""
    frags, cons = [], {}
    if rng.random() < p * 0.6:
        if rng.random() < 0.75:
            t = rng.choice([5, 10, 15, 20, 30, 45])
            frags.append(pick(rng, BUDGET_PHR, split).format(t=t))
            cons["time_budget_min"] = float(t)
        else:
            phr, t = pick(rng, HOUR_PHR, split)
            frags.append(phr)
            cons["time_budget_min"] = float(t)
    if rng.random() < p * 0.6:
        n = rng.choice([2, 3, 4, 5, 6, 8, 10])
        frags.append(pick(rng, SITES_PHR, split).format(n=n))
        cons["max_sites"] = n
    if rng.random() < p * 0.3:
        phr, c = pick(rng, CONF_PHR, split)
        frags.append(phr)
        cons["min_confidence"] = c
    if rng.random() < p * 0.25:
        phr, c = pick(rng, COVER_PHR, split)
        frags.append(phr)
        cons["coverage"] = c
    if rng.random() < p * 0.25:
        phr, ex = pick(rng, EXCL_PHR, split)
        frags.append(phr)
        cons["exclude_instruments"] = ex
    return frags, cons


def goal_for(rng, slots):
    g = rng.choice(["roughness"] * 4 + ["step_height"] * 2 + ["composition", "stiffness", "high_res_imaging", "locate_only"])
    smp = slots.content_sample
    if g == "stiffness" and smp != "polymer":
        g = "roughness"
    if g == "composition" and smp == "polymer" and slots.mat not in ("foreign_particle",):
        g = "step_height"
    return g


def goal_text(rng, split, g, with_scale=False):
    t = pick(rng, GOAL_PHR[g], split)
    scale = None
    if with_scale and g == "roughness":
        scale = float(rng.choice([1, 2, 5]))
        t = f"{t} {pick(rng, SCALE_PHR, split).format(v=f'{scale:g}')}"
    return t, scale


def join_frags(frags, rng):
    frags = [f for f in frags if f]
    if not frags:
        return ""
    sep = rng.choice([", ", "; ", ". "])
    return sep + sep.join(frags)


# ----------------------------------------------------------------------------- template families

def fam_sponsor(rng, split):
    """Find {np} with {geo} and {goal}."""
    s = Slots(rng, split, want_kind=0.3, want_mat=0.9)
    np_, cr = s.noun_phrase()
    geo, gc = vague_criterion(rng, split, False) if rng.random() < 0.7 else numeric_criterion(rng, split, s.content_sample)
    g = goal_for(rng, s)
    gt, scale = goal_text(rng, split, g, rng.random() < 0.2)
    sp = s.sample_phrase()
    verb = rng.choice(["Find", "Locate", "Identify"]) if split == "train" else rng.choice(["Search for", "Look for", "Spot"])
    geo_txt = geo if geo.startswith("with") else ("with " + geo if gc["unit"] == "quantile" else geo)
    text = f"{verb} {np_}{' in ' + sp if sp else ''} {geo_txt}" + (f" and {gt}" if gt else "")
    frags, cons = constraints(rng, split, 0.4)
    text += join_frags(frags, rng)
    return text, make_spec(s.sample, s.field, cr + [gc], g, scale, **cons)


def fam_where(rng, split):
    """Where should I measure X on {np} ... ?"""
    s = Slots(rng, split)
    adj, ac = vague_criterion(rng, split, True) if rng.random() < 0.5 else ("", None)
    np_, cr = s.noun_phrase(adj)
    g = rng.choice(["roughness", "roughness", "step_height"])
    q = {"roughness": bank("Where should I measure roughness on", "Where would you measure the roughness of", "|", "Which spots are best for roughness measurements on"),
         "step_height": bank("Where should I take line profiles across", "|", "Where should the AFM profile")}[g]
    sp = s.sample_phrase()
    text = f"{pick(rng, q, split)} {np_}{' in ' + sp if sp else ''}?"
    frags, cons = constraints(rng, split, 0.5)
    if frags:
        text += " " + rng.choice(["I have ", "Constraints: ", ""]) + ", ".join(frags) + "."
    return text, make_spec(s.sample, s.field, cr + ([ac] if ac else []), g, None, **cons)


def fam_terse(rng, split):
    """sample: np numeric, goal, constraints"""
    s = Slots(rng, split, want_kind=0.8)
    np_, cr = s.noun_phrase()
    num, nc = numeric_criterion(rng, split, s.content_sample)
    g = goal_for(rng, s)
    gt, scale = goal_text(rng, split, g, rng.random() < 0.3)
    sp = s.sample_phrase()
    frags, cons = constraints(rng, split, 0.6)
    head = f"{sp}: " if sp else ""
    text = f"{head}{np_} {num}" + join_frags([gt] + frags, rng)
    return text, make_spec(s.sample, s.field, cr + [nc], g, scale, **cons)


def fam_casual(rng, split):
    s = Slots(rng, split)
    adj, ac = vague_criterion(rng, split, True)
    np_, cr = s.noun_phrase(adj)
    g = goal_for(rng, s)
    casual_goal = {"roughness": bank("wanna know the roughness", "need roughness numbers", "|", "gotta get Sq values"),
                   "step_height": bank("how deep r they", "need line profiles", "|", "how tall are they"),
                   "composition": bank("eds em", "need spectra", "|", "what r they made of, eds pls"),
                   "stiffness": bank("poke em with FIRE", "need stiffness maps", "|", "how stiff r they"),
                   "high_res_imaging": bank("zoom in pls", "|", "get me close-ups"),
                   "locate_only": bank("just show me", "|", "where r they")}
    sp = s.sample_phrase()
    opener = pick(rng, bank("yo", "hey", "ok so", "|", "quick one", "pls"), split)
    text = f"{opener} {np_}{' on ' + sp if sp else ''}? {pick(rng, casual_goal[g], split)}"
    frags, cons = constraints(rng, split, 0.3)
    text += join_frags(frags, rng)
    text = text.lower() if rng.random() < 0.7 else text
    return text, make_spec(s.sample, s.field, cr + [ac], g, None, **cons)


def fam_formal(rng, split):
    """Materials-science register."""
    s = Slots(rng, split, want_mat=0.9)
    np_, cr = s.noun_phrase()
    form = {"relief": bank("exhibiting pronounced topographic relief", "|", "displaying significant surface relief"),
            "rough": bank("exhibiting elevated surface roughness", "|", "with high areal roughness")}
    which = rng.choice(["relief", "rough"])
    gc = crit("relief" if which == "relief" else "roughness", "gt", 0.75, "quantile")
    g = goal_for(rng, s)
    goal_f = {"roughness": bank("propose AFM sites for areal roughness (Sq) characterisation", "|", "recommend locations for Sq metrology"),
              "step_height": bank("propose AFM line profiles to quantify their depth", "|", "recommend profilometry to quantify step heights"),
              "composition": bank("propose EDS point analyses to confirm the phase assignment", "|", "recommend spectroscopic confirmation by EDS"),
              "stiffness": bank("propose FIRE nanomechanical mapping", "|", "recommend nanomechanical (FIRE) characterisation"),
              "high_res_imaging": bank("propose higher-magnification SE acquisition", "|", "recommend high-resolution imaging"),
              "locate_only": bank("enumerate the candidates", "|", "report their locations")}[g]
    sp = s.sample_phrase()
    text = f"{pick(rng, bank('Identify', 'Determine', '|', 'Characterise'), split)} {np_}{' within ' + sp if sp else ''} {pick(rng, form[which], split)}; {pick(rng, goal_f, split)}."
    return text, make_spec(s.sample, s.field, cr + [gc], g)


def fam_negation(rng, split):
    s = Slots(rng, split, want_kind=0.9, want_mat=1.0)
    if s.kind is None or s.mat is None or s.mat == "foreign_particle":
        s.kind = rng.choice([k for k in SAMPLE_KINDS[s.content_sample] if k != "particle"] or ["pit"])
        s.mat = rng.choice([m for m in SAMPLE_MATERIALS[s.content_sample] if m != "foreign_particle"])
    kind_txt = pick(rng, KIND_PHR[s.kind], split)
    mat_txt = pick(rng, MAT_PHR[(s.mat, s.content_sample)], split)
    sp = s.sample_phrase()
    if rng.random() < 0.6:
        neg = pick(rng, bank("that are not {m}", "outside the {m} phase", "excluding {m} ones", "|", "but not in the {m} regions", "other than {m} ones"), split).format(m=mat_txt)
        cr = [crit("kind", "is", kind=s.kind), crit("material", "is_not", material=s.mat)]
        text = f"Find {kind_txt}{' in ' + sp if sp else ''} {neg}"
        sample = s.sample
    else:
        neg = pick(rng, bank("excluding {k}", "but not on {k}", "|", "avoiding {k}", "except on {k}"), split).format(k=kind_txt)
        np_ = f"{mat_txt} {pick(rng, GENERIC_NOUN, split)}"
        cr = [crit("material", "is", material=s.mat), crit("kind", "is_not", kind=s.kind)]
        text = f"Find {np_}{' in ' + sp if sp else ''}, {neg}"
        sample = s.sample
    g = rng.choice(["roughness", "locate_only", "step_height"])
    gt, scale = goal_text(rng, split, g)
    text += (f", and {gt}" if gt else "")
    return text, make_spec(sample, s.field, cr, g, scale)


def fam_budget_first(rng, split):
    s = Slots(rng, split)
    frags, cons = constraints(rng, split, 1.0)
    if "time_budget_min" not in cons:
        t = rng.choice([10, 15, 20, 30])
        frags.insert(0, f"in {t} minutes")
        cons["time_budget_min"] = float(t)
    adj, ac = vague_criterion(rng, split, True) if rng.random() < 0.6 else ("", None)
    np_, cr = s.noun_phrase(adj)
    g = goal_for(rng, s)
    if g == "locate_only":
        g = "roughness"
    gq = {"roughness": "roughness", "step_height": "step heights", "composition": "composition", "stiffness": "stiffness",
          "high_res_imaging": "high-resolution images"}[g]
    sp = s.sample_phrase()
    lead = pick(rng, bank("I have {f}.", "Budget: {f}.", "|", "Time is short ({f})."), split).format(f=", ".join(frags))
    text = f"{lead} {pick(rng, bank('Plan', 'Recommend', '|', 'Schedule'), split)} {gq} measurements on {np_}{' in ' + sp if sp else ''}."
    return text, make_spec(s.sample, s.field, cr + ([ac] if ac else []), g, None, **cons)


def fam_contrast(rng, split):
    s = Slots(rng, split, want_kind=0.8, want_mat=0.3)
    np_, cr = s.noun_phrase()
    phr, rel, cause = pick(rng, CAUSE_PHR, split)
    g = rng.choice(["composition", "locate_only", "high_res_imaging", "roughness"])
    gt, _ = goal_text(rng, split, g)
    sp = s.sample_phrase()
    text = f"{pick(rng, bank('Show', 'Find', '|', 'Highlight'), split)} {np_}{' on ' + sp if sp else ''} {phr}" + (f"; {gt}" if gt else "")
    return text, make_spec(s.sample, s.field, cr + [crit("contrast_cause", rel, cause=cause)], g)


def fam_rank(rng, split):
    s = Slots(rng, split, want_kind=1.0, want_mat=0.4)
    np_, cr = s.noun_phrase()
    phr, ob, q = pick(rng, RANK_PHR, split)
    n = rng.choice([3, 4, 5, 8, 10])
    sp = s.sample_phrase()
    text = f"{pick(rng, bank('List', 'Rank', '|', 'Give me'), split)} {np_}{' in ' + sp if sp else ''}, {phr}, top {n}"
    return text, make_spec(s.sample, s.field, cr, "locate_only", None, max_sites=n, ranking={"order_by": ob, "quantity": q})


def fam_question(rng, split):
    s = Slots(rng, split, want_kind=1.0, want_mat=0.4)
    np_, cr = s.noun_phrase()
    num, nc = numeric_criterion(rng, split, s.content_sample)
    sp = s.sample_phrase()
    g = rng.choice(["step_height", "roughness", "high_res_imaging", "locate_only"])
    gt, _ = goal_text(rng, split, g)
    text = f"{pick(rng, bank('Are there', 'Do we have', '|', 'Can you find'), split)} {np_}{' in ' + sp if sp else ''} {num}?" + (f" If so, {gt}." if gt else "")
    return text, make_spec(s.sample, s.field, cr + [nc], g)


def fam_shape(rng, split):
    s = Slots(rng, split, want_kind=1.0, want_mat=0.5)
    q, rel, v, b = rng.choice(SHAPE)
    np_, cr = s.noun_phrase(pick(rng, b, split))
    g = rng.choice(["high_res_imaging", "step_height", "locate_only", "composition" if s.content_sample != "polymer" else "stiffness"])
    gt, _ = goal_text(rng, split, g)
    sp = s.sample_phrase()
    text = f"{pick(rng, bank('Find', 'Show me', '|', 'Point out'), split)} {np_}{' in ' + sp if sp else ''}" + (f" and {gt}" if gt else "")
    return text, make_spec(s.sample, s.field, cr + [crit(q, rel, v, "ratio")], g)


def fam_special_goal(rng, split):
    """registration / imaging requests without a geometric criterion."""
    s = Slots(rng, split, want_kind=0.5, want_mat=0.3)
    g = rng.choice(["registration", "high_res_imaging"])
    sp = s.sample_phrase() or pick(rng, SAMPLE_PHR[s.content_sample], split)
    sample = s.sample or s.content_sample
    if g == "registration":
        text = pick(rng, bank("Which features on {s} would make good landmarks to improve the AFM-SEM registration?",
                              "Find fiducials on {s} so I can align the AFM with the SEM", "|",
                              "Help me tighten the registration between AFM and SEM on {s}"), split).format(s=sp)
        cr = []
    else:
        np_, cr = s.noun_phrase()
        text = pick(rng, bank("Take higher-resolution SE images of the {n} on {s}", "|", "Re-image the {n} on {s} at higher magnification"), split).format(n=np_, s=sp)
    frags, cons = constraints(rng, split, 0.4)
    text += join_frags(frags, rng)
    return text, make_spec(sample, s.field, cr, g, None, **cons)


def fam_clar_scope(rng, split):
    return pick(rng, OUT_SCOPE, split), clar_spec("out_of_scope")


def fam_clar_ambiguous(rng, split):
    return pick(rng, AMBIGUOUS, split), clar_spec("ambiguous")


def fam_clar_unknown(rng, split):
    x = pick(rng, UNKNOWN_SAMPLES, split)
    k = pick(rng, KIND_PHR[rng.choice(["pit", "particle", "scratch"])], split)
    t = pick(rng, bank("Find {k} in the {x} sample", "Measure roughness on the {x}", "|", "Where are the {k} on the {x} specimen?"), split)
    return t.format(k=k, x=x), clar_spec("unknown_sample")


def fam_clar_unsupported(rng, split):
    m = pick(rng, UNSUPPORTED, split)
    smp = pick(rng, SAMPLE_PHR[rng.choice(["brass", "polymer", "wire"])], split)
    t = pick(rng, bank("Measure the {m} of {s}", "Get a {m} for {s}", "|", "Can you do a {m} measurement on {s}?"), split)
    return t.format(m=m, s=smp), clar_spec("unsupported_measurement")


def fam_clar_contradictory(rng, split):
    if rng.random() < 0.5:
        a, b = sorted(rng.sample(NM_VALUES, 2))
        k = pick(rng, KIND_PHR["pit"], split)
        t = pick(rng, bank("Find {k} deeper than {hi} but shallower than {lo}", "|", "{k} more than {hi} deep and less than {lo} deep"), split)
        return t.format(k=k, hi=render_nm(b, rng, split), lo=render_nm(a, rng, split)), clar_spec("contradictory")
    t = pick(rng, bank("Find regions that are both Cu-rich and Zn-rich", "|", "Areas that are simultaneously alpha and beta phase"), split)
    return t, clar_spec("contradictory")


def fam_clar_unavailable(rng, split):
    combos = [("soft_phase", "polymer", "brass"), ("zn_rich", "brass", "wire"), ("nb_rich", "wire", "polymer"),
              ("soft_phase", "polymer", "wire"), ("zn_rich", "brass", "polymer"), ("sn_rich", "wire", "brass")]
    m, home, other = rng.choice(combos)
    mt = pick(rng, MAT_PHR[(m, home)], split)
    sp = pick(rng, SAMPLE_PHR[other], split)
    t = pick(rng, bank("Find {m} regions in {s}", "|", "Where are the {m} areas on {s}?"), split)
    return t.format(m=mt, s=sp), clar_spec("property_not_available")


FAMILIES = {
    # name: (function, split, weight)
    "sponsor_like": (fam_sponsor, "train", 4), "where_question": (fam_where, "train", 3), "terse_numeric": (fam_terse, "train", 3),
    "negation": (fam_negation, "train", 2), "contrast": (fam_contrast, "train", 2), "rank": (fam_rank, "train", 2),
    "special_goal": (fam_special_goal, "train", 1), "clar_scope": (fam_clar_scope, "train", 0.5),
    "clar_unsupported": (fam_clar_unsupported, "train", 0.7), "clar_contradictory": (fam_clar_contradictory, "train", 0.7),
    # validation families: surface forms never used in training
    "casual": (fam_casual, "val", 3), "formal": (fam_formal, "val", 2), "budget_first": (fam_budget_first, "val", 2),
    "question_numeric": (fam_question, "val", 2), "shape": (fam_shape, "val", 1.5), "clar_unknown": (fam_clar_unknown, "val", 0.7),
    "clar_unavailable": (fam_clar_unavailable, "val", 0.7), "clar_ambiguous": (fam_clar_ambiguous, "val", 0.4),
}


def typo(text, rng, n=1):
    words = text.split(" ")
    idx = [i for i, w in enumerate(words) if len(w) >= 6 and w.isalpha()]
    rng.shuffle(idx)
    for i in idx[:n]:
        w = list(words[i])
        j = rng.randrange(1, len(w) - 2)
        op = rng.choice(["swap", "drop", "dup"])
        if op == "swap":
            w[j], w[j + 1] = w[j + 1], w[j]
        elif op == "drop":
            del w[j]
        else:
            w.insert(j, w[j])
        words[i] = "".join(w)
    return " ".join(words)


def generate(n_train=3000, n_val=800, seed=0):
    rows = {"train": [], "val": []}
    for split, n in (("train", n_train), ("val", n_val)):
        rng = random.Random(seed + (0 if split == "train" else 1))
        fams = [(k, v) for k, v in FAMILIES.items() if v[1] == split]
        names, fns, ws = [k for k, _ in fams], [v[0] for _, v in fams], [v[2] for _, v in fams]
        seen = set()
        tries = 0
        while len(rows[split]) < n and tries < n * 20:
            tries += 1
            i = rng.choices(range(len(fns)), ws)[0]
            text, spec = fns[i](rng, split)
            text = re.sub(r"\s+", " ", text).strip()
            text = re.sub(r" ([,.;?])", r"\1", text)
            tags = [names[i]]
            if rng.random() < 0.15 and not spec["clarification_needed"]:
                text = typo(text, rng, rng.choice([1, 1, 2]))
                tags.append("typo")
            if text in seen:
                continue
            seen.add(text)
            errs = schema_errors(spec)
            assert not errs, (text, errs)
            rows[split].append({"id": f"{split[0]}{len(rows[split]):05d}", "split": split, "family": names[i], "tags": tags,
                                "text": text, "spec": spec})
    return rows


# ----------------------------------------------------------------------------- held-out expansion

def expand_heldout(src: Path) -> list[dict]:
    rows = []
    for line in src.read_text().splitlines():
        if not line.strip():
            continue
        h = json.loads(line)
        if "clar" in h:
            spec = clar_spec(h["clar"])
        else:
            crits = []
            for c in h.get("crit", []):
                p = c.split()
                strength = "preferred" if p[0].startswith("~") else "required"
                p[0] = p[0].lstrip("~")
                q, rel = p[0], p[1]
                if q in CATEGORICAL:
                    crits.append(crit(q, rel, strength=strength, **{CATEGORICAL[q]: p[2]}))
                elif rel == "between":
                    crits.append(crit(q, rel, float(p[2]), p[4], value_max=float(p[3]), strength=strength))
                else:
                    crits.append(crit(q, rel, float(p[2]), p[3], strength=strength))
            rank = h.get("rank")
            ranking = {"order_by": "match_probability", "quantity": None}
            if rank:
                ob, _, q = rank.partition(":")
                ranking = {"order_by": ob, "quantity": q or None}
            cons = {k2: h[k1] for k1, k2 in (("budget", "time_budget_min"), ("max_sites", "max_sites"), ("min_conf", "min_confidence"),
                                             ("coverage", "coverage"), ("exclude", "exclude_instruments"), ("avoid_remeasure", "avoid_remeasure")) if k1 in h}
            spec = make_spec(h.get("sample"), h.get("field"), crits, h.get("goal", "locate_only"), h.get("scale"), ranking=ranking, **cons)
        errs = schema_errors(spec)
        assert not errs, (h["id"], errs)
        rows.append({"id": h["id"], "split": "test", "family": "handwritten", "tags": h.get("tags", []), "text": h["text"], "spec": spec})
    return rows


# ----------------------------------------------------------------------------- scoring

def wilson(k, n, z=1.96):
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * (p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5 / d
    return (round(c - h, 4), round(c + h, 4))


def score(rows, parser=parse_rules):
    n = len(rows)
    ex = 0
    fields = Counter()
    tp = fp = fn = 0
    by_tag = defaultdict(lambda: [0, 0])
    failures = []
    for r in rows:
        pred = parser(r["text"])
        cmp = compare_specs(pred, r["spec"])
        ex += cmp["exact"]
        for f, ok in cmp["fields"].items():
            fields[f] += ok
        tp += cmp["crit_tp"]; fp += cmp["crit_fp"]; fn += cmp["crit_fn"]
        for t in r["tags"] + [r["family"]]:
            by_tag[t][0] += cmp["exact"]; by_tag[t][1] += 1
        if not cmp["exact"]:
            failures.append({"id": r["id"], "text": r["text"], "wrong_fields": [f for f, ok in cmp["fields"].items() if not ok],
                             "pred": QuerySpec.from_dict(pred.to_dict()).summary(), "gold": QuerySpec.from_dict(r["spec"]).summary()})
    prec = tp / (tp + fp) if tp + fp else float("nan")
    rec = tp / (tp + fn) if tp + fn else float("nan")
    return {"n": n, "exact_match": round(ex / n, 4), "exact_match_ci95": wilson(ex, n),
            "field_accuracy": {f: round(fields[f] / n, 4) for f in SCORED_FIELDS},
            "mean_field_accuracy": round(sum(fields[f] for f in SCORED_FIELDS) / (n * len(SCORED_FIELDS)), 4),
            "criteria_precision": round(prec, 4), "criteria_recall": round(rec, 4),
            "criteria_f1": round(2 * prec * rec / (prec + rec), 4) if prec + rec else 0.0,
            "exact_by_tag": {t: {"exact": round(a / b, 3), "n": b} for t, (a, b) in sorted(by_tag.items())},
            "failures": failures}


README = """# Query benchmark: natural-language request -> QuerySpec

Generated by `scripts/make_query_benchmark.py`; schema `schemas/query_spec.schema.json`; code `src/fimi/query.py`.

## Files

| file | rows | what |
|---|---|---|
| `train.jsonl` | {n_train} | programmatic pairs, {n_train_fam} template families |
| `val.jsonl` | {n_val} | programmatic pairs from {n_val_fam} *different* template families; synonym-bank entries after the split marker occur only here |
| `heldout_test.source.jsonl` | {n_test} | hand-written requests with compact gold (the file a human edits) |
| `heldout_test.jsonl` | {n_test} | the same, expanded to full gold specs |
| `baseline_rules.json`, `baseline_rules.md` | | rule-baseline scores (`--eval`) |\n| `baseline_rules_heldout_firstrun.json` | | the first (untuned) held-out evaluation, kept for honesty; later parser fixes touched three held-out items, so quote this one |

## Line format (train / val / heldout_test)

```json
{{"id": "t00012", "split": "train", "family": "sponsor_like", "tags": ["sponsor_like", "typo"],
  "text": "Find Cu-rich regions with notable surface relief and recommend where to measure roughness",
  "spec": {{ ... full QuerySpec, every key present, canonical form ... }}}}
```

`spec` is exactly what a model must emit: `fimi.query.QuerySpec.from_dict(spec).to_dict() == spec`.
For fine-tuning, the input is `text` (optionally wrapped by `fimi.query.render_llm_messages`, which adds
the system prompt, schema and few-shot examples) and the target is `json.dumps(spec)`.

## Scoring (`fimi.query.compare_specs`)

* **Exact match**: every field equal after normalisation (criteria compared as an unordered set; the free-text
  `clarification_question` is not scored).
* **Field accuracy**: per field in `fimi.query.SCORED_FIELDS`; `criteria` is the full criterion set,
  `criteria.quantities` only which quantities are constrained and in which direction.
* **Criterion precision/recall**: micro-averaged over individual criteria.

## Conventions the gold follows (also stated in the schema and system prompt)

Canonical units per quantity; vague adjectives -> field quantiles (0.75 / 0.9 / 0.25 / 0.1); sample implied by a
sample-specific material or kind; field "any" unless named; "the N deepest X" -> ranking + max_sites, no
threshold; "which X are deepest" -> a 0.9-quantile criterion; words like grain/phase/region that only restate a
material add no kind; spatial relations ("near the inclusion") are not expressible and are dropped; a clarification
spec has every other field at its default.

## Splits

Train and validation use disjoint template families (surface structures) and disjoint halves of the synonym banks,
so validation is not a paraphrase of training. The hand-written test set was written before the rule parser was
tuned and was not used for tuning (see docs/findings/task3_planner.md for the first-run numbers).
"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-train", type=int, default=3000)
    ap.add_argument("--n-val", type=int, default=800)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--eval", action="store_true", help="score the rule baseline on train/val/test")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    write_schema()
    rows = generate(a.n_train, a.n_val, a.seed)
    test = expand_heldout(OUT / "heldout_test.source.jsonl")
    for split, rs in (("train", rows["train"]), ("val", rows["val"]), ("heldout_test", test)):
        with open(OUT / f"{split}.jsonl", "w") as f:
            for r in rs:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
    fam = Counter(r["family"] for r in rows["train"]), Counter(r["family"] for r in rows["val"])
    (OUT / "README.md").write_text(README.format(n_train=len(rows["train"]), n_val=len(rows["val"]), n_test=len(test),
                                                 n_train_fam=len(fam[0]), n_val_fam=len(fam[1])))
    print(f"train {len(rows['train'])} ({dict(fam[0])})\nval {len(rows['val'])} ({dict(fam[1])})\ntest {len(test)}")
    if a.eval:
        res = {}
        for split, rs in (("train", rows["train"]), ("val", rows["val"]), ("heldout_test", test)):
            res[split] = score(rs)
            print(f"{split:13s} n={res[split]['n']:5d} exact={res[split]['exact_match']:.3f} {res[split]['exact_match_ci95']} "
                  f"mean-field={res[split]['mean_field_accuracy']:.3f} crit-F1={res[split]['criteria_f1']:.3f}")
        (OUT / "baseline_rules.json").write_text(json.dumps(res, indent=1, ensure_ascii=False))
        lines = ["# Rule baseline (fimi.query.parse_rules)", "", "| split | n | exact match (95% CI) | mean field acc. | criterion P / R / F1 |", "|---|---|---|---|---|"]
        for split, r in res.items():
            lines.append(f"| {split} | {r['n']} | {r['exact_match']:.3f} ({r['exact_match_ci95'][0]:.3f}-{r['exact_match_ci95'][1]:.3f}) | "
                         f"{r['mean_field_accuracy']:.3f} | {r['criteria_precision']:.3f} / {r['criteria_recall']:.3f} / {r['criteria_f1']:.3f} |")
        lines += ["", "## Field accuracy", "", "| field | " + " | ".join(res) + " |", "|---|" + "---|" * len(res)]
        for f in SCORED_FIELDS:
            lines.append(f"| {f} | " + " | ".join(f"{res[s]['field_accuracy'][f]:.3f}" for s in res) + " |")
        lines += ["", "## Held-out failures", ""]
        for fl in res["heldout_test"]["failures"]:
            lines.append(f"- **{fl['id']}** `{fl['text']}`  \n  wrong: {', '.join(fl['wrong_fields'])}  \n  pred: {fl['pred']}  \n  gold: {fl['gold']}")
        (OUT / "baseline_rules.md").write_text("\n".join(lines) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
