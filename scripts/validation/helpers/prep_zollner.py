"""Convert a Zollner CSV into a readable JSON array."""

import argparse
import csv
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path, help="Input CSV, such as DS1.csv")
    args = parser.parse_args()

    with args.csv.open(encoding="utf-8-sig", newline="") as stream:
        rows = [
            {
                "id": row["ID_No"],
                "smiles": row["SMILES"],
                "hole_reorganization_eV": float(row["Hole Reorganisation Energy (eV)"]),
                "electron_reorganization_eV": float(row["Electron Reorganisation Energy (eV)"]),
            }
            for row in csv.DictReader(stream)
        ]

    output = args.csv.with_suffix(".json")
    with output.open("x", encoding="utf-8") as stream:
        json.dump(rows, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(f"Wrote {len(rows)} molecules to {output}")


if __name__ == "__main__":
    main()
