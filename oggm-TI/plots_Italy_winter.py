# -*- coding: utf-8 -*-
"""
Created on Thu Dec  3 20:27:00 2026

@author: sbaig
"""

import os
import re
import sys
import glob
import configparser

import numpy as np
import pandas as pd
import xarray as xr
import yaml
import matplotlib

# Save figures without a display (e.g. on the cluster)
if not os.environ.get("DISPLAY"):
    matplotlib.use("Agg")

import matplotlib.pyplot as plt


# ----------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------
def parse_member(fname):
    """Get prcp_fac, temp_bias and tag from e.g. settings_pf0p80_tbm0p50.yml"""
    m = re.search(r"_pf(\d+p\d+)_tb([pm])(\d+p\d+)", fname)
    if m is None:
        return None, None, None
    pf = float(m.group(1).replace("p", "."))
    tb = float(m.group(3).replace("p", "."))
    tb = -tb if m.group(2) == "m" else tb
    return pf, tb, m.group(0)


def load_flowlines(fl_path, which):
    """Open the flowline groups of a member's fl_diagnostics file."""
    with xr.open_dataset(fl_path) as ds:
        fl_ids = np.atleast_1d(ds.flowlines.data)
    ids = [fl_ids[-1]] if which == "main" else fl_ids
    fls = []
    for fl_id in ids:
        with xr.open_dataset(fl_path, group=f"fl_{fl_id}") as ds:
            fls.append(ds[["bed_h", "thickness_m"]].load())
    return fls


def glacier_heights(fls, year):
    """Ice-covered surface elevations nearest to the given year."""
    h = []
    for fl in fls:
        thick = fl["thickness_m"].sel(time=year, method="nearest").values
        surf = fl["bed_h"].values + thick
        h.append(surf[thick > 0])
    return np.concatenate(h)


def winter_mb(heights, temp, prcp, p, ref_hgt):
    """Winter mass balance (m w.e.) per elevation: snowfall - melt."""
    t = temp[:, None] + p["temp_bias"] + p["grad"] * (heights[None, :] - ref_hgt)
    frac_solid = np.clip((p["t_liq"] - t) / (p["t_liq"] - p["t_solid"]), 0, 1)
    snow = (prcp[:, None] * p["prcp_fac"] * frac_solid).sum(axis=0)
    melt = (p["melt_f"] * np.clip(t - p["temp_melt"], 0, None)).sum(axis=0)
    return (snow - melt) / 1000.0


def read_params(settings_path):
    """Calibrated parameters from an OGGM settings_*.yml file."""
    with open(settings_path) as f:
        s = yaml.safe_load(f)
    g = s.get("mb_global_params", {})
    return {
        "melt_f": s["melt_f"],
        "prcp_fac": s["prcp_fac"],
        "temp_bias": s["temp_bias"],
        "temp_melt": s.get("temp_melt", g.get("temp_melt", 0.0)),
        "grad": g.get("temp_default_gradient", -0.0065),
        "t_solid": g.get("temp_all_solid", 0.0),
        "t_liq": g.get("temp_all_liq", 2.0),
    }


def load_obs(xlsx, sheet, mb_tpl, elev_tpl, factor, y0, y1):
    """Observed winter MB and elevation per band, for every available year."""
    df_obs = pd.read_excel(xlsx, sheet_name=sheet)
    rows = []
    for yr in range(y0, y1 + 1):
        mb_col, elev_col = mb_tpl.format(year=yr), elev_tpl.format(year=yr)
        if mb_col not in df_obs.columns or elev_col not in df_obs.columns:
            continue
        obs = df_obs[[mb_col, elev_col]].apply(pd.to_numeric, errors="coerce").dropna()
        rows.append(pd.DataFrame({"year": yr,
                                  "elev": obs[elev_col].values,
                                  "mb": obs[mb_col].values * factor}))
    if not rows:
        raise ValueError(
            f"No observations found in sheet '{sheet}'. "
            f"Check obs_mb_col / obs_elev_col against the Excel headers."
        )
    return pd.concat(rows, ignore_index=True)


def mean_profile(df, elev_bin):
    """Average over years: first per year and band, then across years."""
    df = df.copy()
    df["band"] = np.floor(df["elev"] / elev_bin) * elev_bin + elev_bin / 2
    per_year = df.groupby(["year", "band"])["mb"].mean().reset_index()
    prof = per_year.groupby("band")["mb"].agg(["mean", "std", "count"])
    return prof.reset_index()


# ----------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------
def main(config_file):
    cp = configparser.ConfigParser(interpolation=None)
    if not cp.read(config_file):
        raise FileNotFoundError(f"Config file not found: {config_file}")

    glacier_dir = cp["Paths"]["glacier_dir"]
    excel_file = cp["Paths"]["excel_file"]
    output_dir = cp["Paths"]["output_dir"]

    sheet_name = cp["Observations"]["sheet_name"]
    mb_tpl = cp["Observations"].get("obs_mb_col", "m.b. {year}")
    elev_tpl = cp["Observations"].get("obs_elev_col", "elev {year}")
    obs_factor = cp["Observations"].getfloat("obs_unit_factor", fallback=1.0)

    sim_name = cp["Model"].get("simulation_name", "_ARCIS_daily")
    which = cp["Model"].get("flowlines", "main").strip().lower()

    m0 = cp["Winter"].getint("winter_start_month", fallback=10)
    m1 = cp["Winter"].getint("winter_end_month", fallback=4)

    y0 = cp["Plot"].getint("year_start", fallback=2002)
    y1 = cp["Plot"].getint("year_end", fallback=2025)
    elev_bin = cp["Plot"].getfloat("elev_bin", fallback=50.0)
    match_obs = cp["Plot"].getboolean("match_obs_years", fallback=True)

    os.makedirs(output_dir, exist_ok=True)

    # --- Observations ---
    obs = load_obs(excel_file, sheet_name, mb_tpl, elev_tpl, obs_factor, y0, y1)
    obs_years = sorted(obs["year"].unique())
    obs_prof = mean_profile(obs, elev_bin)
    print(f"Observed winters: {obs_years}")

    # --- Climate (shared by all members) ---
    clim_path = os.path.join(glacier_dir, "climate_historical_daily.nc")
    clim = xr.open_dataset(clim_path).load()
    ref_hgt = float(clim.attrs["ref_hgt"])
    clim_start = pd.Timestamp(clim.time.values[0])

    winters = [yr for yr in range(y0, y1 + 1)
               if (not match_obs or yr in obs_years)
               and pd.Timestamp(f"{yr - 1}-{m0:02d}-01") >= clim_start]

    seasons = {}
    for yr in winters:
        c = clim.sel(time=slice(f"{yr - 1}-{m0:02d}", f"{yr}-{m1:02d}"))
        if c.sizes["time"] > 0:
            seasons[yr] = (c["temp"].values, c["prcp"].values)
    print(f"Modelled winters used: {sorted(seasons)}")

    # --- Ensemble members ---
    settings_files = sorted(glob.glob(os.path.join(glacier_dir, "settings_pf*_tb*.yml")))
    if not settings_files:
        raise FileNotFoundError(f"No settings_pf*_tb*.yml files in {glacier_dir}")

    members = {}
    for sf in settings_files:
        pf, tb, tag = parse_member(os.path.basename(sf))
        if pf is None:
            continue
        fl_path = os.path.join(glacier_dir, f"fl_diagnostics{sim_name}{tag}.nc")
        if not os.path.isfile(fl_path):
            print(f"Skipping {tag}: {os.path.basename(fl_path)} not found")
            continue

        p = read_params(sf)
        fls = load_flowlines(fl_path, which)

        rows = []
        for yr, (temp, prcp) in seasons.items():
            h = glacier_heights(fls, yr - 1)   # geometry at start of winter
            bw = winter_mb(h, temp, prcp, p, ref_hgt)
            rows.append(pd.DataFrame({"year": yr, "elev": h, "mb": bw}))

        prof = mean_profile(pd.concat(rows, ignore_index=True), elev_bin)
        merged = obs_prof.merge(prof, on="band", suffixes=("_obs", "_mod"))
        rmse = np.sqrt(np.mean((merged["mean_mod"] - merged["mean_obs"]) ** 2))
        bias = np.mean(merged["mean_mod"] - merged["mean_obs"])

        members[(pf, tb)] = {"prof": prof, "params": p,
                             "rmse": rmse, "bias": bias, "n_bands": len(merged)}

    print(f"Members found: {len(members)}")

    # --- Plot: rows = prcp_fac, columns = temp_bias ---
    pf_values = sorted({k[0] for k in members})
    tb_values = sorted({k[1] for k in members})
    nrows, ncols = len(pf_values), len(tb_values)

    fig, axes = plt.subplots(nrows, ncols, figsize=(4 * ncols, 4 * nrows),
                             sharex=True, sharey=True, squeeze=False)

    for i, pf in enumerate(pf_values):
        for j, tb in enumerate(tb_values):
            ax = axes[i, j]
            if (pf, tb) not in members:
                ax.set_axis_off()
                continue
            mbr = members[(pf, tb)]
            prof = mbr["prof"]

            # Observed mean ± 1 std
            ax.fill_betweenx(obs_prof["band"],
                             obs_prof["mean"] - obs_prof["std"].fillna(0),
                             obs_prof["mean"] + obs_prof["std"].fillna(0),
                             color="grey", alpha=0.3)
            ax.plot(obs_prof["mean"], obs_prof["band"], "ko-", lw=1.8, ms=3,
                    label="Observed")

            # Modelled mean ± 1 std
            ax.fill_betweenx(prof["band"],
                             prof["mean"] - prof["std"].fillna(0),
                             prof["mean"] + prof["std"].fillna(0),
                             color="tab:blue", alpha=0.2)
            ax.plot(prof["mean"], prof["band"], color="tab:blue", lw=1.8,
                    label="Model")

            ax.axvline(0, color="k", lw=0.6)
            ax.grid(alpha=0.3)
            ax.set_title(
                f"pf={pf:.2f}, tb={tb:+.2f}, melt_f={mbr['params']['melt_f']:.2f}\n"
                f"RMSE={mbr['rmse']:.2f}, bias={mbr['bias']:+.2f} m w.e.",
                fontsize=9,
            )

    for ax in axes[-1, :]:
        ax.set_xlabel("Winter MB (m w.e.)")
    for ax in axes[:, 0]:
        ax.set_ylabel("Elevation (m a.s.l.)")
    axes[0, 0].legend(fontsize=8, loc="lower right")

    fig.suptitle(
        f"{sheet_name}: mean winter mass-balance profiles "
        f"({min(seasons)}–{max(seasons)}, months {m0}–{m1})",
        fontsize=14,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.97])

    safe = re.sub(r"[^A-Za-z0-9]+", "_", sheet_name).strip("_")
    png = os.path.join(output_dir, f"winter_mb_profile_ensemble_{safe}.png")
    plt.savefig(png, dpi=300, bbox_inches="tight")
    print(f"Saved plot: {png}")

    # --- RMSE ranking ---
    table = pd.DataFrame([
        {"prcp_fac": pf, "temp_bias": tb, "melt_f": v["params"]["melt_f"],
         "rmse": v["rmse"], "bias": v["bias"], "n_bands": v["n_bands"]}
        for (pf, tb), v in members.items()
    ]).sort_values("rmse")

    csv = os.path.join(output_dir, f"winter_mb_profile_rmse_{safe}.csv")
    table.to_csv(csv, index=False)
    print("\nMembers ranked by RMSE against observed winter profile:")
    print(table.to_string(index=False))
    print(f"Saved table: {csv}")

    if os.environ.get("DISPLAY"):
        plt.show()


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("Usage: python plots_Italy_winter.py plot_wmb_profiles.ini")
        sys.exit(1)
    main(sys.argv[1])
