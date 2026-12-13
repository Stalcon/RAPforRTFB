"""Compare matched electrode fronts and test selection sensitivity."""
import json
import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import Draw
from common import (BLUE, GREEN, ORANGE, LIMITS, WINDOW, POOLS, branches, collect,
                    options, panels, save, summary, table)
from core.selection.output import raw_pareto_front, pareto_shortlist


def front(frame, pool, third=False, floor=0):
    group = frame[(frame.pool == pool) & (frame.capacity_mAh_g > 0) & (frame.capacity_mAh_g >= floor)]
    if third:
        group = group.dropna(subset=["max_four_eV"])
        rows = group.assign(status="eligible", electrode_pool=pool, operating_context="screening",
                            route_context="ideal_repeat").to_dict("records")
        selected = pareto_shortlist(rows, {"mean_V": "min" if pool == "anolyte" else "max",
                                           "capacity_mAh_g": "max", "max_four_eV": "min"})
    else:
        selected = raw_pareto_front(group.to_dict("records"), pool=pool,
                                    e_key="mean_V", cap_key="capacity_mAh_g")
    ids = {row["id"] for row in selected}
    return group[group.id.isin(ids)].sort_values("mean_V")


def sensitivity(data):
    """Hypothetical common voltage offsets, applied before electron counting."""
    rows = []
    candidates = data.candidates[data.candidates.stage == "refined"]
    scenarios = [("offset", v) for v in (-.25, -.1, -.05, 0, .05, .1, .25)]
    scenarios += [("capacity_floor", v) for v in sorted({LIMITS["material_capacity"][0], 50, 75, 100})]
    scenarios += [("window_inset", .1), ("window_inset", .25), ("exclude_flagged", 1)]
    for name, value in scenarios:
        frame = data.refined
        if name in ("offset", "window_inset"):
            lo, hi = WINDOW
            window = (lo-value, hi-value) if name == "offset" else (lo+value, hi-value)
            frame = branches(data.matched, candidates, window)
        if name == "exclude_flagged":
            frame = frame[(~frame.review_shift) & (~frame.review_reorganization)
                          & frame.max_four_eV.notna() & frame.max_outer_eV.notna()]
        for pool in POOLS:
            selected = front(frame, pool, floor=value if name == "capacity_floor" else 0)
            for gid in selected.id:
                rows.append(dict(scenario=name, value=value, pool=pool, id=gid))
    return pd.DataFrame(rows, columns=["scenario", "value", "pool", "id"])


def individual_offsets(data, report_path, trials=500, seed=2026):
    """Draw one common shift per molecule, preserving its internal wave spacing."""
    rng = np.random.default_rng(seed)
    if report_path:
        report = json.loads(report_path.read_text(encoding="utf-8"))
        if report.get("mode") != "screening":
            raise ValueError("Expected a paired redox screening report")
        errors = [r["refined_error_V"] for r in report["results"]
                  if r["initial_V"] is not None and r["refined_V"] is not None]
        if len(errors) < 2:
            raise ValueError("At least two paired errors are required")
        scenarios = {"empirical_residuals": -np.asarray(errors)}
    else:
        scenarios = {f"uniform_+/-{v}V": v for v in (.05, .1, .25)}
    ids = sorted(data.matched.id.unique())
    lookup = {gid: i for i, gid in enumerate(ids)}
    rows = []
    for name, scale in scenarios.items():
        shape = (trials, len(ids))
        shifts = rng.choice(scale, size=shape) if report_path else rng.uniform(-scale, scale, size=shape)
        for pool in POOLS:
            panel = data.matched[data.matched.pool == pool].pivot(index="id", columns="step", values="potential_V")
            if panel.empty:
                continue
            panel = panel.reindex(columns=range(1, int(panel.columns.max())+1))
            masses = data.refined[data.refined.pool == pool].set_index("id").repeat_g_mol.reindex(panel.index)
            volts = panel.to_numpy()[None, :, :] + shifts[:, [lookup[i] for i in panel.index], None]
            valid = np.logical_and.accumulate((volts >= WINDOW[0]) & (volts <= WINDOW[1]), axis=2)
            count = valid.sum(axis=2)
            mean = np.where(valid, volts, 0).sum(axis=2) / np.maximum(count, 1)
            # Capacity ordering is identical to ordering by usable electrons per gram.
            capacity_order = count / masses.to_numpy()
            oriented = mean if pool == "anolyte" else -mean
            appearances = np.zeros(len(panel), dtype=int)
            for voltage, cap in zip(oriented, capacity_order):
                eligible = np.flatnonzero(np.isfinite(cap) & (cap > 0))
                order = eligible[np.lexsort((-cap[eligible], voltage[eligible]))]
                best = 0
                best_voltage = None
                for i in order:
                    if cap[i] > best or (cap[i] == best and voltage[i] == best_voltage):
                        appearances[i] += 1
                        best, best_voltage = cap[i], voltage[i]
            for gid, n in zip(panel.index, appearances):
                rows.append(dict(id=gid, pool=pool, scenario=name, trials=trials, seed=seed,
                                 appearances=n, fraction=n/trials))
    return pd.DataFrame(rows)


def structures(frame, folder):
    folder = folder / "figures"
    folder.mkdir(parents=True, exist_ok=True)
    for page, start in enumerate(range(0, len(frame), 12), 1):
        chunk = frame.iloc[start:start+12]
        mols = [Chem.MolFromSmiles(s) for s in chunk.smiles]
        labels = [f"{r.id}\n{r.mean_V:+.3f} V    {r.capacity_mAh_g:.1f} mAh/g" for r in chunk.itertuples()]
        for svg in (True, False):
            image = Draw.MolsToGridImage(mols, molsPerRow=3, subImgSize=(700, 540),
                                         legends=labels, useSVG=svg)
            if svg:
                (folder / f"structures_{page}.svg").write_text(image, encoding="utf-8")
            else:
                image.save(folder / f"structures_{page}.png", dpi=(300, 300))


def run(data, args):
    folder = args.output / "selection"
    fig, axes = panels(2)
    before, after, three = [], [], []
    for pool, ax in zip(POOLS, axes):
        old = front(data.initial, pool)
        new = front(data.refined, pool)
        before.append(old)
        after.append(new)
        three.append(front(data.refined, pool, third=True))
        group = data.refined[(data.refined.pool == pool) & (data.refined.electrons > 0)]
        missing = group[group.max_four_eV.isna()]
        ax.scatter(missing.mean_V, missing.capacity_mAh_g, color="gray", marker="x", label="Missing or flagged", s=18)
        points = ax.scatter(group.mean_V, group.capacity_mAh_g, c=group.max_four_eV,
                            cmap="viridis", s=18, alpha=.8)
        if group.max_four_eV.notna().any():
            fig.colorbar(points, ax=ax, label="Largest four-point cost (eV)")
        for frame, color, label in [(old, ORANGE, "Initial front"), (new, BLUE, "Refined front")]:
            ax.plot(frame.mean_V, frame.capacity_mAh_g, "o--", ms=5, lw=1.2, color=color,
                    markerfacecolor="none", label=label)
        ax.set(title=pool.capitalize(), xlabel="Mean usable potential (V vs Fc)", ylabel="Repeat capacity (mAh/g)")
        ax.legend(fontsize=8)
    save(fig, folder, "electrode_fronts")
    old, new = pd.concat(before), pd.concat(after)
    table(folder, "initial_matched_front", old)
    table(folder, "refined_front", new)
    table(folder, "three_objective_front", pd.concat(three))
    changes = old.merge(new, on=["id", "pool"], how="outer", suffixes=("_initial", "_refined"), indicator=True)
    changes["membership"] = changes.pop("_merge").map(
        {"left_only": "displaced", "both": "retained", "right_only": "promoted"})
    table(folder, "front_changes", changes)
    structures(new, folder)
    table(folder, "individual_voltage_sensitivity", individual_offsets(data, args.redox_report))
    scenarios = sensitivity(data)
    table(folder, "sensitivity", scenarios)
    frequency = (scenarios[scenarios.scenario == "offset"].groupby(["id", "pool"])
                 .size().reset_index(name="appearances").sort_values("appearances", ascending=False))
    frequency["fraction_of_seven_offsets"] = frequency.appearances / 7
    table(folder, "offset_stability", frequency)
    if len(frequency):
        top = frequency.head(20).iloc[::-1]
        fig, (ax,) = panels(height=max(4, len(top)*.31))
        ax.barh(range(len(top)), top.appearances, color=GREEN)
        ax.set_yticks(range(len(top)), top.id + " / " + top.pool)
        ax.set(title="Front membership under common voltage offsets", xlabel="Appearances in seven scenarios", xlim=(0, 7))
        save(fig, folder, "offset_stability")
    summary(folder, matched_initial_roles=len(old), refined_roles=len(new),
            retained=changes.membership.eq("retained").sum(), promoted=changes.membership.eq("promoted").sum(),
            refined_candidates=new.id.nunique(), three_objective_roles=len(pd.concat(three)))


if __name__ == "__main__":
    args = options()
    run(collect(args), args)
