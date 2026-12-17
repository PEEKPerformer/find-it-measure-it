"""Verification: Kanaya-Okayama ranges and Reuter eta(Z) ratios quoted in the findings.
R(um) = 0.0276 A E^1.67 / (Z^0.89 rho), mass-weighted A and Z for compounds/alloys.
Reuter: eta = -0.0254 + 0.016 Z - 1.86e-4 Z^2 + 8.3e-7 Z^3 (UNVERIFIED-LEAD in docs/literature.md)."""
import json
from pathlib import Path


def ko(A, Z, rho, E):
    return 0.0276 * A * E ** 1.67 / (Z ** 0.89 * rho)


def mix(ws, As, Zs):
    return sum(w * a for w, a in zip(ws, As)), sum(w * z for w, z in zip(ws, Zs))


def reuter(Z):
    return -0.0254 + 0.016 * Z - 1.86e-4 * Z ** 2 + 8.3e-7 * Z ** 3


out = {}
A_b, Z_b = mix([0.6, 0.4], [63.546, 65.38], [29, 30])
out["brass_60_40_15kV_um"] = ko(A_b, Z_b, 8.45, 15)
A_ps, Z_ps = mix([12.011 * 8 / 104.15, 1.008 * 8 / 104.15], [12.011, 1.008], [6, 1])
A_pe, Z_pe = mix([12.011 / 14.027, 2 * 1.008 / 14.027], [12.011, 1.008], [6, 1])
for E in (7.5, 15):
    out[f"PS_{E}kV_um"] = ko(A_ps, Z_ps, 1.05, E)
    out[f"LDPE_{E}kV_um"] = ko(A_pe, Z_pe, 0.92, E)
out["Si_15kV_um"] = ko(28.086, 14, 2.33, 15)
out["Z_mass_PS_PE"] = [Z_ps, Z_pe]
out["eta_Si_over_PS_massZ"] = reuter(14) / reuter(Z_ps)
out["eta_PE_vs_PS_massZ_percent"] = 100 * (reuter(Z_pe) / reuter(Z_ps) - 1)
wps, wpe = 12.011 * 8 / 104.15, 12.011 / 14.027
out["eta_PE_vs_PS_mixing_percent"] = 100 * ((wpe * reuter(6) + (1 - wpe) * reuter(1)) / (wps * reuter(6) + (1 - wps) * reuter(1)) - 1)
out["reuter_dlneta_dZ_at_29.35_per_unit_Zn_wt_fraction"] = (reuter(29.35 + 1e-3) - reuter(29.35)) / 1e-3 / reuter(29.35)
d = Path(__file__).resolve().parents[2] / "outputs" / "verify" / "simnn"
d.mkdir(parents=True, exist_ok=True)
(d / "ko_reuter.json").write_text(json.dumps(out, indent=1))
print(json.dumps(out, indent=1))
