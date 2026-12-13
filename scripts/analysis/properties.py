"""Compare family labels, structural descriptors and redox steps."""
import inspect
import pandas as pd
from rdkit import Chem
from rdkit.Chem import Lipinski
from common import BLUE, ORANGE, collect, options, panels, save, summary, table
from core.properties.potentials import disproportionation


def structures(frame):
    rows = []
    for r in frame.itertuples():
        mol = Chem.MolFromSmiles(r.smiles)
        if mol is None:
            rows.append(dict(id=r.id, review="SMILES parsing failed"))
            continue
        # Structural flags prompt review rather than silently changing the family assignment.
        rings = mol.GetRingInfo().AtomRings()
        charged_n_rings = [len(ring) for ring in rings if any(
            mol.GetAtomWithIdx(i).GetAtomicNum() == 7 and mol.GetAtomWithIdx(i).GetFormalCharge() > 0
            and mol.GetAtomWithIdx(i).GetIsAromatic() for i in ring)]
        flags = []
        if "pyridinium" in r.family and 6 not in charged_n_rings:
            flags.append("No aromatic cationic N in a six-membered ring")
        if "nitroxide" in r.family and not mol.HasSubstructMatch(Chem.MolFromSmarts("[#7]~[#8]")):
            flags.append("No N-O bond")
        rows.append(dict(id=r.id, rotatable_bonds=Lipinski.NumRotatableBonds(mol),
                         aromatic_rings=Lipinski.NumAromaticRings(mol), heavy_atoms=mol.GetNumHeavyAtoms(),
                         review="; ".join(flags)))
    return frame.merge(pd.DataFrame(rows), on="id", validate="one_to_one")


def two_steps(m):
    keys = ["id", "pool", "family"]
    pairs = m[m.step == 1].merge(m[m.step == 2], on=keys, suffixes=("_1", "_2"), validate="one_to_one")
    rows = []
    for p in pairs.itertuples():
        # Oxidations are stored in the reverse order of the reduction sequence.
        sign = 1 if p.pool == "anolyte" else -1
        before = sign * (p.potential_V_initial_1 - p.potential_V_initial_2)
        a, b = p.potential_V_1, p.potential_V_2
        result = disproportionation(a, b) if sign == 1 else disproportionation(b, a)
        rows.append(dict(id=p.id, family=p.family, pool=p.pool, first_V=a, second_V=b,
                         both_usable=p.inside_1 and p.inside_2,
                         first_four_eV=p.four_eV_1, second_four_eV=p.four_eV_2,
                         initial_spacing_V=before, spacing_change_V=result["step_spacing_V"]-before,
                         **result))
    return pd.DataFrame(rows)


def family_plot(ax, frame, field, title):
    groups = [(name, g[field].dropna()) for name, g in frame.groupby("family") if g[field].count()]
    if groups:
        direction = {"orientation": "horizontal"} if "orientation" in inspect.signature(ax.boxplot).parameters else {"vert": False}
        ax.boxplot([v for _, v in groups], **direction, patch_artist=True,
                   boxprops={"facecolor": "#bcded8"}, medianprops={"color": BLUE},
                   flierprops={"markersize": 3})
        ax.set_yticks(range(1, len(groups)+1), [f"{name} ({len(v)})" for name, v in groups])
    ax.set(title=title, xlabel=field.replace("_", " "))


def run(data, args):
    folder = args.output / "properties"
    m = data.matched
    desc = structures(data.candidates.query("stage == 'refined' and redox == 'complete'"))
    table(folder, "structures", desc)
    roles = data.refined[data.refined.electrons > 0].merge(
        desc[["id", "rotatable_bonds", "aromatic_rings", "heavy_atoms"]], on="id")
    metrics = ["mass_g_mol", "cLogP", "tpsa_A2", "rotatable_bonds", "aromatic_rings", "heavy_atoms",
               "mean_V", "capacity_mAh_g", "max_four_eV", "max_outer_eV"]
    for pool, group in roles.groupby("pool"):
        table(folder, f"{pool}_spearman", group[metrics].corr(method="spearman").reset_index())
        present = group[metrics].notna().astype(int)
        table(folder, f"{pool}_correlation_counts", (present.T @ present).reset_index())
    stats = roles.groupby(["pool", "family", "electrons"])[metrics].agg(["count", "mean", "median", "std"])
    stats.columns = ["_".join(col) for col in stats.columns]
    table(folder, "role_properties", stats.reset_index())
    pairs = two_steps(m)
    table(folder, "two_step_transitions", pairs)
    if not pairs.empty:
        fig, (ax, hist) = panels(2)
        ax.scatter(pairs.first_V, pairs.second_V, alpha=.65)
        ax.set(title="Successive redox steps", xlabel="First (V vs Fc)", ylabel="Second (V vs Fc)")
        hist.hist(pairs.spacing_change_V, bins=28, color=ORANGE)
        hist.set(title="Change in signed wave spacing", xlabel="Refined minus initial (V)", ylabel="Branches")
        save(fig, folder, "two_steps")
    table(folder, "reorganization_by_family", m.groupby("family").agg(
        waves=("id", "size"), valid_four=("four_eV", "count"), median_four_eV=("four_eV", "median"),
        valid_outer=("outer_eV", "count"), median_outer_eV=("outer_eV", "median")).reset_index())
    table(folder, "reorganization_review", m[m.four_eV.isna() | m.outer_eV.isna()])
    fig, (ax, other) = panels(2)
    family_plot(ax, m, "abs_shift_V", "Absolute voltage change")
    family_plot(other, m, "four_eV", "Four-point distortion")
    save(fig, folder, "families")
    fig, (ax, other) = panels(2)
    for axis, field, title in [(ax, "four_eV", "Minimum-consistent four-point costs"),
                               (other, "outer_eV", "Outer-sphere estimates")]:
        axis.hist(m[field].dropna(), bins=35, color=BLUE)
        axis.set(title=title, xlabel="Energy (eV)", ylabel="Transitions")
    save(fig, folder, "energy_distributions")
    paired = m.dropna(subset=["four_shift_eV"])
    if len(paired):
        fig, (ax,) = panels()
        ax.scatter(paired.four_eV_initial, paired.four_eV, s=20)
        bounds = [0, paired[["four_eV_initial", "four_eV"]].max().max()]
        ax.plot(bounds, bounds, "--", color=ORANGE)
        ax.set(title=f"Matched four-point estimates (n = {len(paired)})",
               xlabel="Initial (eV)", ylabel="Refined (eV)")
        save(fig, folder, "paired_distortion")
    fig, (ax, other) = panels(2)
    ax.scatter(m.four_eV, m.outer_eV, s=12, alpha=.5)
    ax.set(title="Separate reorganization estimates", xlabel="Four-point (eV)", ylabel="Outer sphere (eV)")
    other.scatter(m.radius_A, m.outer_eV, s=12, color=ORANGE, alpha=.5)
    other.set(title="Continuum model dependence", xlabel="Cavity radius (angstrom)", ylabel="Outer sphere (eV)")
    save(fig, folder, "reorganization")
    fig, (ax, other) = panels(2)
    for pool, group in roles.groupby("pool"):
        ax.scatter(group.capacity_mAh_g, group.max_four_eV, label=pool, alpha=.55, s=14)
        other.scatter(group.mean_V, group.max_four_eV, label=pool, alpha=.55, s=14)
    ax.set(title="Capacity and distortion", xlabel="Repeat capacity (mAh/g)", ylabel="Largest four-point cost (eV)")
    other.set(title="Potential and distortion", xlabel="Mean potential (V vs Fc)", ylabel="Largest four-point cost (eV)")
    ax.legend()
    save(fig, folder, "tradeoffs")
    summary(folder, valid_four=m.four_eV.count(), completed_four=m.raw_four_eV.count(),
            inconsistent=m.minimum_consistent.eq(False).sum(), median_four_eV=m.four_eV.median(),
            outer_count=m.outer_eV.count(), median_outer_eV=m.outer_eV.median(),
            two_step_branches=len(pairs), two_usable=roles.electrons.eq(2).sum(),
            structural_review=desc.review.ne("").sum())


if __name__ == "__main__":
    args = options()
    run(collect(args), args)
