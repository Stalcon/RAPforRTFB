# ROP313 experimental redox benchmark

## Sources

- Neugebauer, Bohle, Bursch, Hansen and Grimme (2020). [Benchmark Study of Electrochemical Redox Potentials Calculated with Semiempirical and DFT Methods](https://doi.org/10.1021/acs.jpca.0c05052). Original ROP313 compilation, including the OROP organic subset.
- Hruska, Gale and Liu (2022). [Bridging the Experiment-Calculation Divide](https://doi.org/10.1021/acs.jctc.1c01040). The [pinned supporting data](https://github.com/Liu-group/SI_data_redox_paper/tree/26af3059cbf131a01ff818cd602b485fcc3fece5) provide the experimental voltages and matching inputs used here.

The files below are unchanged copies from Liu-group/SI_data_redox_paper at commit 26af3059cbf131a01ff818cd602b485fcc3fece5. The snapshot covers the inputs used by the preparation script. It omits model weights, unrelated solvents and other unused data. The upstream tree has no explicit license file. Check redistribution terms before publishing these files.

| File | Use |
|---|---|
| [implicit_solvation_results.csv](implicit_solvation_results.csv) | Join by system number. Use only the experimental column (exp. redox pot. [V]) for reference potentials. The other voltage columns are predictions. |
| [OROP features](features/feature_input_implicit_OROP_B3LYP-D3.csv) | Spin multiplicity and charge of the oxidized state. Data rows 1 through 193 identify systems by position after two header lines. |
| [XYZ files](implicit_optimized_xyz/) | All 382 available MeCN files for those indices, including structures checked and discarded. States 1 and 2 are used to check connectivity. |
| [README.txt](README.txt) | Original upstream notes. |

[redox_expr.csv](../../redox_expr.csv) is a separate local input introduced in RAPforRTFB commit fcde05e887cf3900994b5ca7c6ee24c3576da766. Its original external source is unverified. It supplies candidate SMILES, identifiers, charges and unpaired electron counts. The helper retains its voltage as local_exp_V for auditing. The benchmark uses exp_V from the upstream experimental column on the project's Fc+/Fc scale without an additional shift.

## Verification

Run from the RAPforRTFB root with the project environment active. SHA256SUMS includes the local CSV and every upstream file in this snapshot. The original panel hashes cover only the CSV inputs and the XYZ pairs that passed the initial connectivity check.

```sh
shasum -a 256 -c data/validation/rop313/SHA256SUMS
python scripts/validation/helpers/prep_rop313.py --upstream data/validation/rop313 --out calcs/validation/rop313_rebuilt.json
python - <<'PY'
import json
from pathlib import Path

def load(name):
    panel = json.loads((Path("calcs/validation") / name).read_text())
    hashes = panel["input_hashes"]
    panel["input_hashes"] = {Path(k).name: v for k, v in hashes.items()}
    assert len(panel["input_hashes"]) == len(hashes) == 351
    return panel

assert load("rop313_rebuilt.json") == load("rop313_panel.json")
print("Panel and input hashes match")
PY
```

Expected result from 175 local rows is 129 matched redox steps and 46 rejected rows. The [archived panel](../../../calcs/validation/rop313_panel.json) lists each source system, local ID and rejection reason. Only machine-specific input directories are ignored in the comparison. This verifies data preparation independently of any GPU calculations.
