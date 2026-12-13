"""Check dry theoretical capacities using independently specified repeat formulas."""
import argparse
from pathlib import Path
import re

from common import OUTPUT, run_report
from core.properties.polymer import polymer_capacity, vinylbenzyl_repeat
from core.selection.output import write_table

WEIGHTS = {"C": 12.011, "H": 1.008, "N": 14.007, "O": 15.999, "P": 30.974, "F": 18.998}
# Each case specifies the entire dry repeat, including any resting counterions.
CASES = [
    ("PTMA", "C13H22NO3", 1, 111.52, None, 0),
    ("Poly(1,4-anthraquinone)", "C14H6O2", 2, 260, None, 0),
    ("Vinylbenzyl alcohol mass control", "C9H10O", 1, None, "Cc1ccc(CO)cc1", 0),
    ("Pyridinium with PF6", "C14H14NF6P", 1, None, "Cc1ccc(C[n+]2ccccc2)cc1", 1),
    ("Carboxylate with tetrabutylammonium", "C27H47NO3", 1, None, "Cc1ccc(COCC(=O)[O-])cc1", 1),
]


def run(args):
    rows = []
    for name, formula, electrons, published, smiles, ions in CASES:
        mass = sum(WEIGHTS[element] * int(count or 1)
                   for element, count in re.findall(r"([A-Z])([0-9]*)", formula))
        reference = published if published is not None else 26801.48 * electrons / mass
        model = (vinylbenzyl_repeat(smiles, electrons) if smiles
                 else polymer_capacity(mass, 1, electrons))
        actual = model["capacity_ceiling_mAh_g"]
        tolerance = 0.5 if published is not None else 0.05
        passed = (abs(actual-reference) <= tolerance and abs(model["mass_g_mol"]-mass) <= .03
                  and model.get("added_counterions", 0) == ions)
        rows.append(dict(name=name, formula=formula, electrons=electrons, expected_counterions=ions,
                         actual_counterions=model.get("added_counterions", 0),
                         formula_mass_g_mol=mass, calculated_mass_g_mol=model["mass_g_mol"],
                         reference_type="literature" if published is not None else "formula control",
                         reference_mAh_g=reference, calculated_mAh_g=actual, difference_mAh_g=actual-reference,
                         tolerance_mAh_g=tolerance, passed=passed))
    write_table(rows, args.out.with_suffix(".csv"))
    return {"status": "complete" if all(row["passed"] for row in rows) else "failed",
            "scope": "Dry theoretical capacity arithmetic and resting counterion mass accounting",
            "results": rows}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUTPUT / "capacity" / "capacity.json")
    raise SystemExit(run_report(parser, run))
