"""Prepare a benchmark panel from matched ROP313 acetonitrile records."""
import argparse
from collections import defaultdict
import csv
from pathlib import Path
import sys

from rdkit import Chem
from rdkit.Chem import rdDetermineBonds

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import OUTPUT, input_hashes, run_report
from core.paths import ROOT, to_float


def graph_key(molecule):
    """Compare element connectivity with explicit hydrogens and no bond orders."""
    graph = Chem.RWMol()
    for atom in molecule.GetAtoms():
        node = Chem.Atom(atom.GetAtomicNum())
        node.SetNoImplicit(True)
        graph.AddAtom(node)
    for bond in molecule.GetBonds():
        graph.AddBond(bond.GetBeginAtomIdx(), bond.GetEndAtomIdx(), Chem.BondType.SINGLE)
    return Chem.MolToSmiles(graph)


def xyz_key(path):
    molecule = Chem.MolFromXYZFile(str(path))
    if molecule is None:
        raise ValueError(f"Invalid XYZ {path}")
    rdDetermineBonds.DetermineConnectivity(molecule, useVdw=True)
    return graph_key(molecule)


def label(charge):
    return "neu" if charge == 0 else f"ox{charge}" if charge > 0 else f"red{-charge}"


def run(args):
    upstream = args.upstream
    features = upstream / "features/feature_input_implicit_OROP_B3LYP-D3.csv"
    measurements = upstream / "implicit_solvation_results.csv"
    geometries = upstream / "implicit_optimized_xyz"
    with measurements.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream, skipinitialspace=True)
        reader.fieldnames = [name.strip() for name in reader.fieldnames]
        voltages = {int(r["system number"]): to_float(r["exp. redox pot. [V]"]) for r in reader}
    index = defaultdict(list)
    paths = [args.csv, features, measurements]
    with features.open(newline="") as stream:
        next(stream)
        next(stream)
        for gid, feature in enumerate(csv.reader(stream), 1):
            if not feature:
                break
            oxidized, reduced = (geometries / f"{gid}-{state}-MeCN.xyz" for state in (1, 2))
            if not (oxidized.is_file() and reduced.is_file()):
                continue
            graph = xyz_key(oxidized)
            if graph == xyz_key(reduced):
                charge, spin = int(float(feature[3])), int(float(feature[2]))
                index[graph, charge, spin].append(gid)
                paths.extend((oxidized, reduced))

    selected, rejected = defaultdict(list), []
    with args.csv.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            local_id = row["LHS Id"]
            try:
                high, low = int(row["LHS Charge"]), int(row["RHS Charge"])
                spin = int(row["LHS Unpaired Electrons"]) + 1
                if high - low != 1:
                    raise ValueError("requires an adjacent charge pair")
                molecule = Chem.MolFromSmiles(row["LHS Compound"])
                if molecule is None:
                    raise ValueError("invalid LHS SMILES")
                if Chem.FindPotentialStereo(molecule):
                    raise ValueError("stereochemistry cannot be verified by this connectivity match")
                matches = index[graph_key(Chem.AddHs(molecule)), high, spin]
                if len(matches) != 1:
                    raise ValueError(f"expected one upstream MeCN match, found {matches}")
                gid = matches[0]
                selected[gid].append(dict(id=f"rop313_{gid}", name=f"ROP313 system {gid}",
                    family="OROP", wave=1, study_id="ROP313", event=f"{label(high)}->{label(low)}",
                    parent_smiles=Chem.MolToSmiles(molecule), exp_V=voltages[gid],
                    local_id=local_id, local_exp_V=to_float(row["Experimental Redox"])))
            except (RuntimeError, ValueError) as exc:
                rejected.append({"local_id": local_id, "reason": str(exc)})
    endpoints = []
    for gid, rows in sorted(selected.items()):
        if len({row["parent_smiles"] for row in rows}) != 1:
            rejected.extend({"local_id": row["local_id"], "reason": f"conflicting structures for upstream {gid}"}
                            for row in rows)
            continue
        endpoints.append({**rows[0], "local_ids": [row["local_id"] for row in rows]})
    return {"status": "complete" if endpoints else "incomplete",
            "scope": "Unique explicit-H connectivity, oxidation charge and spin matches in upstream MeCN data.",
            "name": "rop313", "reference": "Fc+/Fc", "solvent": "acetonitrile", "endpoints": endpoints,
            "rejected": rejected, "input_hashes": input_hashes(*paths)}



if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--upstream", type=Path, required=True)
    parser.add_argument("--csv", type=Path, default=ROOT / "data/redox_expr.csv")
    parser.add_argument("--out", type=Path, default=OUTPUT / "redox/rop313/rop313_panel.json")
    raise SystemExit(run_report(parser, run))
