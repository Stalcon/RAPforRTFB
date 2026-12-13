"""Summarize the funnel and compare paired geometry protocols."""
import numpy as np
import pandas as pd
from rdkit import Chem
from common import BLUE, ORANGE, GREEN, collect, options, panels, save, summary, table, read_json


def canonical(smiles):
    mol = Chem.MolFromSmiles(smiles)
    return Chem.MolToSmiles(mol) if mol else None


def compare_reference(data, path, folder):
    if not path.is_file():
        print(f"Reference comparison skipped. Missing {path}")
        return
    ref = pd.read_csv(path).rename(columns={"id": "reference_id"})
    ref["structure"] = ref.smiles.map(canonical)
    rows, stats = [], []
    fig, axes = panels(2)
    for ax, frame, label in zip(axes, [data.initial, data.refined], ["Initial", "Refined"]):
        current = frame[frame.electrons > 0].copy()
        current["structure"] = current.smiles.map(canonical)
        matches = current.dropna(subset=["structure"]).merge(
            ref[["structure", "pool", "n", "E_mean_V", "reference_id"]],
            left_on=["structure", "pool", "electrons"], right_on=["structure", "pool", "n"])
        matches["difference_V"] = matches.mean_V - matches.E_mean_V
        rows.append(matches)
        x, y, diff = matches.E_mean_V, matches.mean_V, matches.difference_V
        stats.append(dict(stage=label, matches=len(matches), mean_difference_V=diff.mean(),
                          mean_absolute_difference_V=diff.abs().mean(), rms_difference_V=np.sqrt((diff**2).mean()),
                          pearson=x.corr(y) if len(x)>1 else None,
                          spearman=x.corr(y, method="spearman") if len(x)>1 else None))
        parity(ax, x, y, label, "Reference mean (V vs Fc)")
    table(folder, "reference_matches", pd.concat(rows))
    table(folder, "reference_agreement", pd.DataFrame(stats))
    fig.suptitle("Agreement with computed potentials from Table S7")
    save(fig, folder, "reference_agreement")


def parity(ax, x, y, label, xlabel):
    ax.scatter(x, y, s=17, alpha=.6)
    if len(x):
        low, high = min(x.min(), y.min()), max(x.max(), y.max())
        ax.plot([low, high], [low, high], "--", color=ORANGE)
    ax.set(title=f"{label} (n = {len(x)})", xlabel=xlabel, ylabel=f"{label} (V vs Fc)")


def run(data, args):
    folder = args.output / "screening"
    c, m = data.candidates, data.matched
    initial, refined = c[c.stage == "initial"], c[c.stage == "refined"]
    counts = {"Screened": len(initial), "Initial redox": int(initial.redox.eq("complete").sum()),
              "Shortlisted": len(refined), "Refined redox": int(refined.redox.eq("complete").sum()),
              "Fully complete": int(refined.status.eq("complete").sum())}
    fig, (ax, time_ax) = panels(2)
    bars = ax.barh(list(counts), list(counts.values()), color=[BLUE, BLUE, GREEN, GREEN, GREEN])
    ax.bar_label(bars, padding=4)
    ax.invert_yaxis()
    ax.set(xlim=(0, max(counts.values())*1.23), title="Screening progress", xlabel="Candidates")
    for frame, label in [(initial, "Initial"), (refined, "Refined")]:
        subset = frame[frame.seconds > 0]
        time_ax.scatter(subset.mass_g_mol, subset.seconds/60, s=8, alpha=.35, label=label)
    time_ax.set(yscale="log", xlabel="Capped molecule mass (g/mol)", ylabel="Minutes (log scale)",
                title="Recorded candidate duration")
    time_ax.legend()
    save(fig, folder, "screening")
    for group in [["stage", "family"], ["stage", "mass_bin"]]:
        grouped = c.assign(mass_bin=pd.cut(c.mass_g_mol, [0, 250, 350, 450, 550, np.inf]))
        stats = grouped.groupby(group, observed=True, dropna=False).agg(
            candidates=("id", "size"), redox_complete=("redox", lambda x: x.eq("complete").sum()),
            failed_fraction=("status", lambda x: x.eq("failed").mean()),
            median_seconds=("seconds", "median"), timed=("seconds", "count"))
        table(folder, f"outcomes_by_{group[-1]}", stats.reset_index())
    shifts = m.groupby("family").agg(waves=("id", "size"), median_shift_V=("shift_V", "median"),
                                     median_absolute_shift_V=("abs_shift_V", "median"))
    table(folder, "geometry_by_family", shifts.reset_index())
    table(folder, "potential_shifts", m.shift_V.describe(percentiles=[.05,.25,.5,.75,.95]).reset_index())
    table(folder, "large_shifts", m[m.review_shift].sort_values("abs_shift_V", ascending=False))
    table(folder, "window_changes", m.groupby(["inside_initial", "inside"]).size().reset_index(name="waves"))
    matched_roles = data.initial.merge(data.refined, on=["id", "pool"], suffixes=("_initial", "_refined"),
                                       validate="one_to_one")
    matched_roles["capacity_change_mAh_g"] = (matched_roles.capacity_mAh_g_refined -
                                             matched_roles.capacity_mAh_g_initial)
    table(folder, "capacity_changes", matched_roles)
    fig, (ax, hist) = panels(2)
    parity(ax, m.potential_V_initial, m.potential_V, "Refined", "Initial (V vs Fc)")
    hist.hist(m.shift_V, bins=65, color=GREEN)
    hist.axvline(0, color="black", lw=.9)
    hist.set(title="Change after geometry refinement", xlabel="Refined minus initial (V)", ylabel="Transitions")
    save(fig, folder, "geometry_comparison")
    compare_reference(data, args.reference, folder)
    completion = args.refined / "completion.json"
    timing = read_json(completion) if completion.exists() else {}
    hours = ((timing["finished_at"] - timing["started_at"]) / 3600
             if timing.get("finished_at") and timing.get("started_at") else None)
    summary(folder, counts=counts, refinement_wall_hours=hours,
            fraction_avoiding_refinement=1-len(refined)/len(initial), matched_waves=len(m),
            median_absolute_shift_V=m.abs_shift_V.median(), over_0_1_V=m.abs_shift_V.gt(.1).sum(),
            over_1_V=m.review_shift.sum(), entered=(~m.inside_initial & m.inside).sum(),
            exited=(m.inside_initial & ~m.inside).sum(),
            matched_four_points=m.four_shift_eV.count(), decreased=m.four_shift_eV.lt(0).sum(),
            median_four_shift_eV=m.four_shift_eV.median())


if __name__ == "__main__":
    args = options(all_sections=True)
    data = collect(args)
    run(data, args)
    if args.all:
        import properties
        import selection
        import cells
        for section in (properties, selection, cells):
            section.run(data, args)
