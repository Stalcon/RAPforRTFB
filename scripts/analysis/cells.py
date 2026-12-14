"""Ideal charge-balanced active-material comparisons on a common Fc scale."""
import pandas as pd
from common import BLUE, ORANGE, POOLS, collect, options, panels, save, summary, table
from core.properties.potentials import proposed_cell


def pair_roles(frame, *, ranked=False):
    usable = frame[(frame.electrons > 0) & (frame.capacity_mAh_g > 0)]
    columns = ["id", "family", "mean_V", "capacity_mAh_g", "electrons"]
    if ranked:
        columns += ["rank", "pareto_layer", "max_combined_eV", "stage", "quality_flags"]
    else:
        columns += ["max_four_eV", "max_outer_eV", "review_shift", "status"]
    a, c = [usable[usable.pool == pool][columns].add_prefix(pool + "_") for pool in POOLS]
    pairs = a.merge(c, how="cross")
    # Both electrodes come from the same refined campaign and use mean usable waves.
    context = dict(method="xtb_alpb_geometry_dft_smd", reference="Fc", thermal_protocol="electronic",
                   operating_context="screening", potential_definition="mean_usable")
    pairs["voltage_V"] = [
        proposed_cell(dict(context, potential_V=x), dict(context, potential_V=y))["nominal_voltage_V"]
        for x, y in zip(pairs.anolyte_mean_V, pairs.catholyte_mean_V)]
    qa, qc = pairs.anolyte_capacity_mAh_g, pairs.catholyte_capacity_mAh_g
    pairs["anolyte_to_catholyte_mass_ratio"] = qc / qa
    pairs["balanced_mAh_g"] = qa * qc / (qa + qc)
    pairs["specific_Wh_kg"] = pairs.voltage_V * pairs.balanced_mAh_g
    pairs["same_candidate"] = pairs.anolyte_id == pairs.catholyte_id
    if ranked:
        return pairs.sort_values("specific_Wh_kg", ascending=False)
    pairs["review"] = (pairs.anolyte_review_shift | pairs.catholyte_review_shift |
                       pairs.anolyte_status.ne("complete") | pairs.catholyte_status.ne("complete") |
                       pairs[["anolyte_max_four_eV", "catholyte_max_four_eV",
                              "anolyte_max_outer_eV", "catholyte_max_outer_eV"]].isna().any(axis=1))
    return pairs.sort_values("specific_Wh_kg", ascending=False)


def plot_pareto_pairs(pairs, folder):
    fig, (ax,) = panels(height=5.2)
    fig.set_figwidth(8.5)
    for family, group in pairs.groupby("anolyte_family"):
        ax.scatter(group.voltage_V, group.specific_Wh_kg, s=16, alpha=.65,
                   linewidths=0, label=family.capitalize())
    for column, marker, label in [("specific_Wh_kg", "*", "Highest specific energy"),
                                  ("voltage_V", "D", "Highest voltage")]:
        best = pairs.loc[pairs[column].idxmax()]
        ax.scatter(best.voltage_V, best.specific_Wh_kg, marker=marker,
                   s=180 if marker == "*" else 65, color="#172538",
                   edgecolor="white", linewidth=1, zorder=5, label=label)
    ax.set(title=f"Pairings of Pareto-optimal electrodes (n = {len(pairs):,})",
           xlabel="Theoretical cell voltage (V)",
           ylabel="Theoretical specific energy (Wh/kg of active materials)")
    ax.margins(.06, .08)
    ax.legend(loc="upper center", bbox_to_anchor=(.5, -.13), ncol=3,
              frameon=False, fontsize=9)
    save(fig, folder, "pareto_pairs")


def ranked_pairings(directory, folder):
    ranking = pd.read_csv(directory / "mixed_version_ranking.csv")
    finalists = pd.read_csv(directory / "finalists.csv")
    if ranking.duplicated(["pool", "id"]).any() or not ranking.ranking_eligible.eq(True).all():
        raise ValueError("Expected unique eligible candidates within each electrode pool")
    finalist_ids = {}
    for pool in POOLS:
        ids = finalists.loc[finalists.pool == pool, "id"]
        selected = (ranking.pool == pool) & ranking.id.isin(ids)
        if ids.empty or selected.sum() != len(ids) or not ranking.loc[selected, "pareto_layer"].eq(1).all():
            raise ValueError(f"Check {pool} finalists against the first Pareto front")
        finalist_ids[pool] = ids
    pairs = pair_roles(ranking, ranked=True)
    front = pairs[(pairs.anolyte_pareto_layer == 1) & (pairs.catholyte_pareto_layer == 1)]
    final = front[front.anolyte_id.isin(finalist_ids["anolyte"]) &
                  front.catholyte_id.isin(finalist_ids["catholyte"])]
    stats = []
    for name, group in [("eligible", pairs), ("pareto", front), ("finalist", final)]:
        table(folder, name + "_pairs", group)
        stats.append(dict(group=name, anolytes=group.anolyte_id.nunique(),
                          catholytes=group.catholyte_id.nunique(), pairs=len(group),
                          min_V=group.voltage_V.min(), max_V=group.voltage_V.max(),
                          min_Wh_kg=group.specific_Wh_kg.min(), max_Wh_kg=group.specific_Wh_kg.max()))
    table(folder, "pairing_comparison", pd.DataFrame(stats))
    plot_pareto_pairs(front, folder)


def run(data, args):
    folder = args.output / "cells"
    verification = args.refined / "targeted-verification"
    if (verification / "mixed_version_ranking.csv").is_file():
        ranked_pairings(verification, folder)
    pairs = pair_roles(data.refined)
    ambi = pairs[pairs.same_candidate]
    positive = pairs[pairs.voltage_V > 0]
    table(folder, "all_pairs", pairs)
    table(folder, "ambipolar", ambi)
    table(folder, "highest_specific_energy", positive[~positive.review].head(25))
    if len(positive):
        fig, (ax, hist) = panels(2)
        cloud = ax.scatter(positive.voltage_V, positive.balanced_mAh_g, c=positive.specific_Wh_kg,
                           s=5, alpha=.5, cmap="viridis", rasterized=True)
        fig.colorbar(cloud, ax=ax, label="Ideal specific energy (Wh/kg)")
        ax.set(title="Positive-voltage combinations", xlabel="Nominal voltage (V)",
               ylabel="Balanced capacity (mAh/g)")
        hist.hist(positive.voltage_V, bins=45, color=BLUE)
        hist.set(title="Nominal voltage distribution", xlabel="Voltage (V)", ylabel="Combinations")
        save(fig, folder, "pairing")
        matrix = pairs.pivot(index="anolyte_id", columns="catholyte_id", values="voltage_V")
        matrix = matrix.loc[matrix.mean(axis=1).sort_values().index,
                            matrix.mean().sort_values().index]
        fig, (ax,) = panels()
        image = ax.imshow(matrix, aspect="auto", cmap="viridis", interpolation="nearest")
        fig.colorbar(image, ax=ax, label="Nominal voltage (V)")
        ax.grid(False)
        ax.set(title="All electrode combinations", xlabel="Catholyte index", ylabel="Anolyte index")
        table(folder, "voltage_matrix", matrix.reset_index())
        save(fig, folder, "voltage_matrix")
    if len(ambi):
        fig, (ax,) = panels(height=max(4, .32*len(ambi)))
        ax.hlines(range(len(ambi)), ambi.anolyte_mean_V, ambi.catholyte_mean_V, color="gray")
        for pool, color in zip(POOLS, (BLUE, ORANGE)):
            ax.scatter(ambi[f"{pool}_mean_V"], range(len(ambi)), color=color, label=pool)
        ax.set_yticks(range(len(ambi)), ambi.anolyte_id)
        ax.set(title="Candidates with two electrode roles", xlabel="Mean potential (V vs Fc)")
        ax.legend(loc="upper center", fontsize=8)
        save(fig, folder, "ambipolar")
    summary(folder, combinations=len(pairs), positive_voltage=len(positive),
            positive_unflagged=(~positive.review).sum(), ambipolar=len(ambi),
            ambipolar_min_V=ambi.voltage_V.min(), ambipolar_max_V=ambi.voltage_V.max())


if __name__ == "__main__":
    args = options()
    run(collect(args), args)
