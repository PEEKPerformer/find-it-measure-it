# Rule baseline (fimi.query.parse_rules)

| split | n | exact match (95% CI) | mean field acc. | criterion P / R / F1 |
|---|---|---|---|---|
| train | 3000 | 0.998 (0.995-0.999) | 1.000 | 1.000 / 0.999 / 1.000 |
| val | 800 | 0.979 (0.966-0.987) | 0.998 | 0.998 / 0.993 / 0.995 |
| heldout_test | 100 | 0.670 (0.573-0.754) | 0.960 | 0.930 / 0.898 / 0.913 |

## Field accuracy

| field | train | val | heldout_test |
|---|---|---|---|
| clarification_needed | 1.000 | 1.000 | 0.980 |
| clarification_reason | 1.000 | 1.000 | 0.970 |
| scope.sample | 1.000 | 1.000 | 0.980 |
| scope.field | 1.000 | 1.000 | 1.000 |
| criteria | 0.999 | 0.984 | 0.800 |
| criteria.quantities | 0.999 | 0.984 | 0.810 |
| goal.measurement | 0.999 | 0.996 | 0.890 |
| goal.scale_um | 1.000 | 1.000 | 1.000 |
| constraints.time_budget_min | 1.000 | 1.000 | 1.000 |
| constraints.max_sites | 1.000 | 1.000 | 0.960 |
| constraints.min_confidence | 1.000 | 1.000 | 1.000 |
| constraints.coverage | 1.000 | 0.999 | 0.990 |
| constraints.exclude_instruments | 1.000 | 1.000 | 1.000 |
| constraints.avoid_remeasure | 1.000 | 1.000 | 1.000 |
| ranking.order_by | 1.000 | 1.000 | 0.990 |
| ranking.quantity | 1.000 | 1.000 | 0.990 |

## Held-out failures

- **h004** `I want roughness numbers for the Zn-poor phase, but only where the surface isn't flat`  
  wrong: criteria, criteria.quantities  
  pred: scope=any/any; material is cu_rich; roughness below the field's 25th percentile; goal=roughness  
  gold: scope=any/any; material is cu_rich; relief above the field's 75th percentile; goal=roughness
- **h005** `cu rich + bumpy -> where to put the AFM for roughness?`  
  wrong: goal.measurement  
  pred: scope=any/any; material is cu_rich; relief above the field's 75th percentile; goal=locate_only  
  gold: scope=any/any; material is cu_rich; relief above the field's 75th percentile; goal=roughness
- **h010** `Find regions rich in copper that have more than 20 nm of relief and tell me where to measure roughness at the 1 um scale`  
  wrong: criteria, criteria.quantities  
  pred: scope=any/any; relief > 20 nm; goal=roughness @ 1 um  
  gold: scope=any/any; material is cu_rich; relief > 20 nm; goal=roughness @ 1 um
- **h013** `Confirm by EDS whether the bright particles in brass are lead`  
  wrong: clarification_needed, clarification_reason, scope.sample, criteria, criteria.quantities, goal.measurement  
  pred: CLARIFICATION NEEDED (out_of_scope): This tool plans SEM/BSD/EDS/AFM measurements on the brass, polymer and wire samples. What should it find or measure?  
  gold: scope=brass/any; kind is particle; goal=composition
- **h016** `Zinc fraction above 0.37: where are those areas and are they rough?`  
  wrong: criteria, criteria.quantities, goal.measurement  
  pred: scope=any/any; roughness above the field's 75th percentile; zn_fraction > 0.37 fraction; goal=locate_only  
  gold: scope=any/any; zn_fraction > 0.37 fraction; goal=roughness
- **h020** `Image the alpha/beta boundary region at higher magnification in brass`  
  wrong: clarification_needed, clarification_reason, scope.sample, criteria, criteria.quantities, goal.measurement  
  pred: CLARIFICATION NEEDED (contradictory): A region cannot be both cu_rich and zn_rich; which did you mean?  
  gold: scope=brass/any; kind is boundary; goal=high_res_imaging
- **h022** `Find Mn-rich particles near the inclusion and get EDS spectra`  
  wrong: criteria  
  pred: scope=any/any; kind is inclusion; kind is particle; material is foreign_particle; goal=composition  
  gold: scope=any/any; kind is particle; material is foreign_particle; goal=composition
- **h023** `brass protrusions taller than 30 nm, max 5, rank tallest first`  
  wrong: constraints.max_sites  
  pred: scope=brass/any; height > 30 nm; kind is protrusion; goal=locate_only; rank=property_value:height  
  gold: scope=brass/any; height > 30 nm; kind is protrusion; goal=locate_only; max_sites=5; rank=property_value:height
- **h025** `Are there any pits in the Cu-rich phase that are deeper than 0.3 um? Plan AFM.`  
  wrong: goal.measurement  
  pred: scope=any/any; depth > 300 nm; kind is pit; material is cu_rich; goal=locate_only  
  gold: scope=any/any; depth > 300 nm; kind is pit; material is cu_rich; goal=step_height
- **h032** `Do the soft domains on the fine field have topographic or compositional contrast? Find ones where the contrast is mixed.`  
  wrong: criteria, criteria.quantities  
  pred: scope=polymer/fine; contrast_cause is both; kind is domain; material is soft_phase; relief above the field's 75th percentile; goal=locate_only  
  gold: scope=polymer/fine; contrast_cause is both; kind is domain; material is soft_phase; goal=locate_only
- **h033** `polymer: sticky regions with low stiffness - characterise them mechanically, 30 minutes`  
  wrong: criteria, criteria.quantities  
  pred: scope=polymer/any; material is soft_phase; goal=stiffness; budget=30 min  
  gold: scope=polymer/any; adhesion_ratio above the field's 75th percentile; material is soft_phase; goal=stiffness; budget=30 min
- **h036** `Find depressions in the polymer matrix deeper than 15 nm`  
  wrong: criteria, criteria.quantities  
  pred: scope=polymer/any; depth > 15 nm; kind is pit; goal=locate_only  
  gold: scope=polymer/any; depth > 15 nm; kind is pit; material is stiff_phase; goal=locate_only
- **h037** `Recommend AFM roughness scans on the polymer fine field at 2 um windows, avoiding the soft domains`  
  wrong: criteria, criteria.quantities  
  pred: scope=polymer/fine; kind is not domain; material is not soft_phase; goal=roughness @ 2 um  
  gold: scope=polymer/fine; material is not soft_phase; goal=roughness @ 2 um
- **h039** `Find PS-rich matrix regions on the polymer that are flat, for calibrating the BSD height`  
  wrong: criteria, criteria.quantities  
  pred: scope=polymer/any; material is stiff_phase; roughness below the field's 25th percentile; goal=locate_only  
  gold: scope=polymer/any; material is stiff_phase; relief below the field's 25th percentile; goal=locate_only
- **h044** `Find plateaus on the wire with low roughness and recommend 5 um AFM scans`  
  wrong: goal.measurement  
  pred: scope=wire/any; kind is plateau; roughness below the field's 25th percentile; goal=locate_only @ 5 um  
  gold: scope=wire/any; kind is plateau; roughness below the field's 25th percentile; goal=roughness @ 5 um
- **h046** `In the wire, are the filaments topographically raised? Plan line profiles across 3 of them.`  
  wrong: constraints.max_sites  
  pred: scope=wire/any; kind is filament; goal=step_height  
  gold: scope=wire/any; kind is filament; goal=step_height; max_sites=3
- **h047** `Find copper-rich areas with notable relief in the wire, then give me roughness sites, 45 minutes`  
  wrong: goal.measurement  
  pred: scope=wire/any; material is cu_rich; relief above the field's 75th percentile; goal=locate_only; budget=45 min  
  gold: scope=wire/any; material is cu_rich; relief above the field's 75th percentile; goal=roughness; budget=45 min
- **h048** `Nb-rich filaments that are not elongated, rank by size`  
  wrong: criteria, criteria.quantities  
  pred: scope=wire/any; elongation > 2 ratio; kind is filament; material is nb_rich; goal=locate_only; rank=size  
  gold: scope=wire/any; elongation < 2 ratio; kind is filament; material is nb_rich; goal=locate_only; rank=size
- **h049** `Look for Ta-rich regions in the wire barrier`  
  wrong: clarification_reason  
  pred: CLARIFICATION NEEDED (ambiguous): What should be found (material, feature type, relief, size) or measured (roughness, step height, composition, stiffness)?  
  gold: CLARIFICATION NEEDED (property_not_available): 
- **h050** `Find the low network regions of the wire that are rough, and scan them with AFM at 1 um windows`  
  wrong: goal.measurement  
  pred: scope=wire/any; roughness above the field's 75th percentile; goal=locate_only @ 1 um  
  gold: scope=wire/any; roughness above the field's 75th percentile; goal=roughness @ 1 um
- **h053** `Roughness sites on brass beta phase, at least 90% confidence, no EDS`  
  wrong: goal.measurement  
  pred: scope=brass/any; material is zn_rich; goal=locate_only; min_conf=0.9; exclude=eds  
  gold: scope=brass/any; material is zn_rich; goal=roughness; min_conf=0.9; exclude=eds
- **h057** `Only regions outside the existing AFM scan: Cu-rich with high relief, roughness please`  
  wrong: goal.measurement  
  pred: scope=any/any; material is cu_rich; relief above the field's 75th percentile; goal=locate_only; coverage=outside_afm  
  gold: scope=any/any; material is cu_rich; relief above the field's 75th percentile; goal=roughness; coverage=outside_afm
- **h058** `Within the area already covered by AFM, which soft domains are tallest? Rank by height.`  
  wrong: constraints.coverage  
  pred: scope=polymer/any; height above the field's 90th percentile; kind is domain; material is soft_phase; goal=locate_only; rank=property_value:height  
  gold: scope=polymer/any; height above the field's 90th percentile; kind is domain; material is soft_phase; goal=locate_only; coverage=within_afm; rank=property_value:height
- **h059** `Re-measure the roughest brass areas even if AFM already covered them, 2 sites`  
  wrong: criteria, criteria.quantities, constraints.max_sites  
  pred: scope=brass/any; goal=roughness; remeasure allowed  
  gold: scope=brass/any; roughness above the field's 90th percentile; goal=roughness; max_sites=2; remeasure allowed
- **h060** `Find the 5 deepest pits on brass`  
  wrong: criteria, criteria.quantities, ranking.order_by, ranking.quantity  
  pred: scope=brass/any; depth above the field's 90th percentile; kind is pit; goal=locate_only; max_sites=5  
  gold: scope=brass/any; kind is pit; goal=locate_only; max_sites=5; rank=property_value:depth
- **h062** `Particles on the brass, excluding the Pb ones`  
  wrong: criteria, criteria.quantities  
  pred: scope=brass/any; kind is particle; goal=locate_only  
  gold: scope=brass/any; kind is particle; material is not foreign_particle; goal=locate_only
- **h064** `Pits that are not deeper than 50 nm`  
  wrong: criteria, criteria.quantities  
  pred: scope=any/any; depth > 50 nm; kind is pit; goal=locate_only  
  gold: scope=any/any; depth < 50 nm; kind is pit; goal=locate_only
- **h067** `Any sites without scratches in the alpha phase, for a clean roughness reference`  
  wrong: criteria, criteria.quantities  
  pred: scope=any/any; kind is not scratch; material is not cu_rich; goal=roughness  
  gold: scope=any/any; kind is not scratch; material is cu_rich; goal=roughness
- **h072** `superconductr wire filamnets rougness?`  
  wrong: goal.measurement  
  pred: scope=wire/any; kind is filament; goal=locate_only  
  gold: scope=wire/any; kind is filament; goal=roughness
- **h074** `nb3sn: wheres the copper w/ the most relief, 10 min tops`  
  wrong: criteria, criteria.quantities  
  pred: scope=wire/any; relief above the field's 90th percentile; goal=locate_only; budget=10 min  
  gold: scope=wire/any; material is cu_rich; relief above the field's 90th percentile; goal=locate_only; budget=10 min
- **h095** `Steep-walled pits in brass: line profiles, max 2`  
  wrong: constraints.max_sites  
  pred: scope=brass/any; kind is pit; slope above the field's 75th percentile; goal=step_height  
  gold: scope=brass/any; kind is pit; slope above the field's 75th percentile; goal=step_height; max_sites=2
- **h097** `Show me elongated features with a depth of 20-50 nm`  
  wrong: criteria, criteria.quantities  
  pred: scope=any/any; elongation > 2 ratio; goal=locate_only  
  gold: scope=any/any; depth between 20 and 50 nm; elongation > 2 ratio; goal=locate_only
- **h098** `Find domains with an area above 2 µm² in the fine field`  
  wrong: criteria, criteria.quantities  
  pred: scope=polymer/fine; kind is domain; goal=locate_only  
  gold: scope=polymer/fine; area > 2 um2; kind is domain; goal=locate_only
