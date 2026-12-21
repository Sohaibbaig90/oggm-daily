# -*- coding: utf-8 -*-
"""
Created on Mon Nov 30 18:09:11 2026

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
import matplotlib

# Save figures without a display (e.g. on the cluster)
if not os.environ.get("DISPLAY"):
    matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib import cm, colors


# ----------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------
def parse_member(fname):
    """Get prcp_fac and temp_bias from e.g. ..._pf0p80_tbm0p50.nc"""
    m = re.search(r"_pf(\d+p\d+)_tb([pm])(\d+p\d+)", fname)
    if m is None:
        return None, None
    pf = float(m.group(1).replace("p", "."))
    tb = float(m.group(3).replace("p", "."))
    return pf, (-tb if m.group(2) == "m" else tb)


def load_model(path, which, y0, y1, factor):
    """Surface elevation and climatic MB for each year and flowline point."""
    with xr.open_dataset(path) as ds:
        fl_ids = np.atleast_1d(ds.flowlines.data)

    ids = [fl_ids[-1]] if which == "main" else fl_ids
    frames = []
    units = "unknown"

    for fl_id in ids:
        with xr.open_dataset(path, group=f"fl_{fl_id}") as ds:
            units = ds["climatic_mb"].attrs.get("units", "unknown")
            df = (ds[["bed_h", "thickness_m", "climatic_mb"]]
                  .load().to_dataframe().reset_index())
        frames.append(df)

    df = pd.concat(frames, ignore_index=True)
    df = df[(df["time"] >= y0) & (df["time"] <= y1)
            & (df["thickness_m"] > 0) & (df["climatic_mb"] != 0)]

    out = pd.DataFrame({
        "year": df["time"].astype(int),
        "elev": df["bed_h"] + df["thickness_m"],
        "mb": df["climatic_mb"] * factor,
    })
    return out, units


def load_obs(xlsx, sheet, y0, y1):
    """Observed MB and elevation per band, for every available year."""
    df_obs = pd.read_excel(xlsx, sheet_name=sheet)
    rows = []

    for yr in range(y0, y1 + 1):
        mb_col, elev_col = f"m.b. {yr}", f"elev {yr}"
        if mb_col not in df_obs.columns or elev_col not in df_obs.columns:
            continue
        obs = df_obs[[mb_col, elev_col]].apply(pd.to_numeric, errors="coerce")
        obs = obs.dropna()
        rows.append(pd.DataFrame({"year": yr,
                                  "elev": obs[elev_col].values,
                                  "mb": obs[mb_col].values}))

    if not rows:
        raise ValueError(f"No observations found in sheet '{sheet}'.")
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

    pattern = cp["Model"].get("file_pattern",
                              "fl_diagnostics_ARCIS_daily_pf*_tb*.nc")
    which = cp["Model"].get("flowlines", "main").strip().lower()
    factor = cp["Model"].getfloat("mb_unit_factor", fallback=1.0)

    y0 = cp["Plot"].getint("year_start", fallback=2001)
    y1 = cp["Plot"].getint("year_end", fallback=2024)
    elev_bin = cp["Plot"].getfloat("elev_bin", fallback=50.0)
    match_obs = cp["Plot"].getboolean("match_obs_years", fallback=True)

    os.makedirs(output_dir, exist_ok=True)

    # --- Observations ---
    obs = load_obs(excel_file, sheet_name, y0, y1)
    obs_years = sorted(obs["year"].unique())
    obs_prof = mean_profile(obs, elev_bin)
    print(f"Observed years: {obs_years}")

    # --- Ensemble members ---
    files = sorted(glob.glob(os.path.join(glacier_dir, pattern)))
    if not files:
        raise FileNotFoundError(f"No files matching {pattern} in {glacier_dir}")

    members = []
    units = "unknown"
    for f in files:
        pf, tb = parse_member(os.path.basename(f))
        if pf is None:
            print(f"Skipping (no pf/tb in name): {os.path.basename(f)}")
            continue
        mod, units = load_model(f, which, y0, y1, factor)
        if match_obs:
            mod = mod[mod["year"].isin(obs_years)]
        members.append((pf, tb, mean_profile(mod, elev_bin)))

    print(f"Members found: {len(members)}")
    print(f"Model climatic_mb units: {units} (factor applied: {factor})")

    # --- Plot ---
    pf_values = sorted({m[0] for m in members})
    tb_values = sorted({m[1] for m in members})
    norm = colors.Normalize(vmin=min(pf_values), vmax=max(pf_values))
    cmap = cm.viridis
    styles = ["-", "--", "-.", ":", (0, (5, 1)), (0, (1, 1))]
    tb_style = {tb: styles[i % len(styles)] for i, tb in enumerate(tb_values)}

    fig, ax = plt.subplots(figsize=(10, 9))
    rmse_rows = []

    for pf, tb, prof in members:
        ax.plot(prof["mean"], prof["band"], color=cmap(norm(pf)),
                ls=tb_style[tb], lw=1.3,
                label=f"pf={pf:.2f}, tb={tb:+.2f}")

        # RMSE against observations on shared elevation bands
        merged = obs_prof.merge(prof, on="band", suffixes=("_obs", "_mod"))
        rmse = np.sqrt(np.mean((merged["mean_mod"] - merged["mean_obs"]) ** 2))
        rmse_rows.append({"prcp_fac": pf, "temp_bias": tb,
                          "rmse": rmse, "n_bands": len(merged)})

    # Observed mean ± 1 std across years
    ax.fill_betweenx(obs_prof["band"],
                     obs_prof["mean"] - obs_prof["std"].fillna(0),
                     obs_prof["mean"] + obs_prof["std"].fillna(0),
                     color="grey", alpha=0.3, label="Observed ±1 std")
    ax.plot(obs_prof["mean"], obs_prof["band"], "ko-", lw=2.2, ms=4,
            label="Observed mean")

    ax.axvline(0, color="k", lw=0.8)
    ax.set_xlabel("Mean annual mass balance (m w.e. yr$^{-1}$)")
    ax.set_ylabel("Elevation (m a.s.l.)")
    years_txt = (f"{obs_years[0]}–{obs_years[-1]} (observed years)"
                 if match_obs else f"{y0}–{y1}")
    ax.set_title(f"{sheet_name}\nMean mass-balance profiles, {years_txt}")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7, loc="center left", bbox_to_anchor=(1.02, 0.5))

    safe = re.sub(r"[^A-Za-z0-9]+", "_", sheet_name).strip("_")
    png = os.path.join(output_dir, f"mean_mb_profile_ensemble_{safe}.png")
    plt.savefig(png, dpi=300, bbox_inches="tight")
    print(f"Saved plot: {png}")

    # --- RMSE ranking ---
    rmse_df = pd.DataFrame(rmse_rows).sort_values("rmse")
    csv = os.path.join(output_dir, f"mean_mb_profile_rmse_{safe}.csv")
    rmse_df.to_csv(csv, index=False)
    print("\nMembers ranked by RMSE against observed mean profile:")
    print(rmse_df.to_string(index=False))
    print(f"Saved table: {csv}")

    if os.environ.get("DISPLAY"):
        plt.show()


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("Usage: python plot_mb_profiles.py plot_mb_profiles.ini")
        sys.exit(1)
    main(sys.argv[1])
