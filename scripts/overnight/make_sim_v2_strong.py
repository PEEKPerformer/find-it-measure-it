"""configs/sim_v2_strong.json = configs/sim_v2.json with the v2 nuisance terms widened (variant v2_nuis):
upper bounds x2 for relief darkening, composition quadrupole, charging, gain field and line artifacts,
and their probabilities raised. Scene generators, presets and every v1 range are unchanged."""
import collections
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
c = json.loads((ROOT / "configs/sim_v2.json").read_text(), object_pairs_hook=collections.OrderedDict)
v = c["v2"]
v["relief_darkening"]["strength"][1] *= 2; v["relief_darkening"]["probability"] = 1.0
v["comp_quadrupole"]["magnitude"][1] *= 2
v["charging"]["amplitude"][1] *= 2; v["charging"]["probability"] = {"polymer": 0.9, "other": 0.5}
v["gain_field"]["amplitude"][1] *= 2; v["gain_field"]["probability"] = 0.9
v["line_artifacts"]["row_offset_sigma"][1] *= 2; v["line_artifacts"]["glitch_row_fraction"][1] *= 2
v["line_artifacts"]["probability"] = 0.9
c["_comment_v2_strong"] = __doc__.strip()
(ROOT / "configs/sim_v2_strong.json").write_text(json.dumps(c, indent=2))
print("wrote configs/sim_v2_strong.json")
