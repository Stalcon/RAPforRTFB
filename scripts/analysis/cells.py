"""Ideal charge-balanced active-material comparisons on a common Fc scale."""
import pandas as pd
from common import BLUE, ORANGE, POOLS, collect, options, panels, save, summary, table
from core.properties.potentials import proposed_cell


def pair_roles(frame):
    usable = frame[(frame.electrons > 0) & (frame.capacity_mAh_g > 0)]
    columns = ["id", "family", "mean_V", "capacity_mAh_g", "electrons", "max_four_eV",
               "max_outer_eV", "review_shift", "status"]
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
    pairs["review"] = (pairs.anolyte_review_shift | pairs.catholyte_review_shift |
                       pairs.anolyte_status.ne("complete") | pairs.catholyte_status.ne("complete") |
                       pairs[["anolyte_max_four_eV", "catholyte_max_four_eV",
                              "anolyte_max_outer_eV", "catholyte_max_outer_eV"]].isna().any(axis=1))
    return pairs.sort_values("specific_Wh_kg", ascending=False)


def run(data, args):
    folder = args.output / "cells"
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
