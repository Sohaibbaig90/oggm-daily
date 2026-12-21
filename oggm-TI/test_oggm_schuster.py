

import os
import sys
import logging
import inspect
import itertools
import configparser
from functools import partial

import numpy as np
import pandas as pd
import xarray as xr
import yaml

from oggm import cfg, workflow, tasks
from oggm.core import massbalance

# Reuse existing functions (files must be in the same directory)
from test_oggm_rofental import run_with_hydro_daily
from test_oggm_rofental_po_daily import process_arcis_daily_data


log = logging.getLogger(__name__)


# ----------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------
def parse_floats(text):
    """'0.8, 1.0, 1.2' -> [0.8, 1.0, 1.2]"""
    return [float(v) for v in text.replace(" ", "").split(",") if v]


def member_tag(prcp_fac, temp_bias):
    """File-safe suffix, e.g. _pf1p00_tbm0p50 for pf=1.0, tb=-0.5."""
    tag = f"_pf{prcp_fac:.2f}_tb{temp_bias:+.2f}"
    return tag.replace(".", "p").replace("+", "p").replace("-", "m")


def accepts(func, name):
    """True if a (possibly wrapped) OGGM task accepts this keyword."""
    try:
        return name in inspect.signature(func).parameters
    except (TypeError, ValueError):
        return False


def read_settings(gdir, settings_filesuffix):
    """Read the calibrated settings_<suffix>.yml file."""
    path = os.path.join(gdir.dir, f"settings{settings_filesuffix}.yml")
    if not os.path.isfile(path):
        raise FileNotFoundError(f"Settings file not found: {path}")
    with open(path) as f:
        return yaml.safe_load(f)


def modelled_winter_mb(gdir, settings, start_month=10, end_month=4):
    """Area-weighted glacier-wide winter mass balance (m w.e.), mean over
    all complete winters, using the present-day glacier geometry and the
    daily temperature-index equations."""

    g = settings.get("mb_global_params", {})
    melt_f = settings["melt_f"]
    prcp_fac = settings["prcp_fac"]
    temp_bias = settings["temp_bias"]
    temp_melt = settings.get("temp_melt", g.get("temp_melt", 0.0))
    grad = g.get("temp_default_gradient", -0.0065)
    t_solid = g.get("temp_all_solid", 0.0)
    t_liq = g.get("temp_all_liq", 2.0)

    fls = gdir.read_pickle("model_flowlines")
    heights = np.concatenate([fl.surface_h for fl in fls])
    areas = np.concatenate([fl.widths_m * fl.dx_meter for fl in fls])
    valid = areas > 0
    heights, areas = heights[valid], areas[valid]

    clim_path = gdir.get_filepath("climate_historical", filesuffix="_daily")
    with xr.open_dataset(clim_path) as clim:
        ref_hgt = float(clim.attrs["ref_hgt"])
        years = np.unique(clim.time.dt.year.values)

        values = []
        for yr in years[1:]:  # first year has no preceding autumn
            c = clim.sel(time=slice(f"{yr - 1}-{start_month:02d}-01",
                                    f"{yr}-{end_month:02d}-30"))
            if c.sizes["time"] < 150:  # skip incomplete winters
                continue

            t = (c["temp"].values[:, None] + temp_bias
                 + grad * (heights[None, :] - ref_hgt))
            frac_solid = np.clip((t_liq - t) / (t_liq - t_solid), 0, 1)
            snow = (c["prcp"].values[:, None] * prcp_fac * frac_solid).sum(0)
            melt = (melt_f * np.clip(t - temp_melt, 0, None)).sum(0)

            bw = (snow - melt) / 1000.0  # kg m-2 -> m w.e.
            values.append(np.average(bw, weights=areas))

    return float(np.mean(values)) if values else np.nan


def summarise_run(gdir, output_filesuffix):
    """Final volume and mean annual runoff from model_diagnostics."""
    path = gdir.get_filepath("model_diagnostics", filesuffix=output_filesuffix)
    out = {"final_volume_m3": np.nan, "mean_annual_runoff_m3": np.nan}

    if not os.path.isfile(path):
        return out

    with xr.open_dataset(path) as ds:
        if "volume_m3" in ds:
            out["final_volume_m3"] = float(ds["volume_m3"].isel(time=-1))

        parts = ["melt_on_glacier_daily", "melt_off_glacier_daily",
                 "liq_prcp_on_glacier_daily", "liq_prcp_off_glacier_daily"]
        parts = [v for v in parts if v in ds]
        if parts:
            total_kg = sum(float(ds[v].sum(skipna=True)) for v in parts)
            n_years = max(ds.sizes.get("time", 1) - 1, 1)
            out["mean_annual_runoff_m3"] = total_kg / 1000.0 / n_years

    return out


# ----------------------------------------------------------------------
# Main workflow
# ----------------------------------------------------------------------
def main(config_file):

    # ------------------------------------------------------------
    # Configuration
    # ------------------------------------------------------------
    cp = configparser.ConfigParser()
    cp.read(config_file)

    general = cp["General"]
    oggm_config = cp["OGGM"]
    input_config = cp["InputData"]
    output_config = cp["Output"]
    ens = cp["Ensemble"]

    working_dir = general.get("working_dir")
    reset = general.getboolean("reset", fallback=True)

    glacier_rgi_id = input_config.get("glacier_rgi_id")
    arcis_file = input_config.get("arcis_climate_file")
    y0 = input_config.getint("y0", fallback=2001)
    y1 = input_config.getint("y1", fallback=2025)
    fixed_geometry_spinup_yr = input_config.getint(
        "fixed_geometry_spinup_yr", fallback=2017
    )

    simulation_name = output_config.get("simulation_name",
                                        fallback="_ARCIS_daily")

    prcp_fac_values = parse_floats(ens.get("prcp_fac_values"))
    temp_bias_values = parse_floats(ens.get("temp_bias_values"))
    melt_f_start = ens.getfloat("melt_f_start", fallback=5.0)
    melt_f_min = ens.getfloat("melt_f_min", fallback=1.0)
    melt_f_max = ens.getfloat("melt_f_max", fallback=20.0)

    ref_prcp_fac = ens.getfloat("reference_prcp_fac", fallback=1.0)
    ref_temp_bias = ens.getfloat("reference_temp_bias", fallback=0.0)

    obs_text = ens.get("obs_winter_mb", fallback="none").strip().lower()
    obs_winter_mb = None if obs_text in ("", "none") else float(obs_text)

    winter_start = ens.getint("winter_start_month", fallback=10)
    winter_end = ens.getint("winter_end_month", fallback=4)

    if not os.path.isfile(arcis_file):
        raise FileNotFoundError(f"ARCIS file not found:\n{arcis_file}")

    # ------------------------------------------------------------
    # OGGM initialisation
    # ------------------------------------------------------------
    cfg.initialize(logging_level="WARNING")
    cfg.PATHS["working_dir"] = working_dir
    os.makedirs(working_dir, exist_ok=True)

    cfg.PARAMS["use_multiprocessing"] = oggm_config.getboolean(
        "use_multiprocessing", fallback=False
    )
    cfg.PARAMS["mp_processes"] = oggm_config.getint("mp_processes", fallback=1)
    cfg.PARAMS["border"] = oggm_config.getint("border", fallback=80)
    cfg.PARAMS["continue_on_error"] = False
    cfg.PARAMS["use_compression"] = True
    cfg.PARAMS["store_model_geometry"] = True
    cfg.PARAMS["store_fl_diagnostics"] = True
    cfg.PARAMS["baseline_climate"] = "CUSTOM"

    DailyTI_nocheck = partial(massbalance.DailyTIModel,
                              check_calib_params=False)
    climate_filename = "climate_historical_daily"

    n_members = len(prcp_fac_values) * len(temp_bias_values)
    print(f"Glacier: {glacier_rgi_id}")
    print(f"prcp_fac values: {prcp_fac_values}")
    print(f"temp_bias values: {temp_bias_values}")
    print(f"Ensemble members: {n_members}")

    # ------------------------------------------------------------
    # Glacier directory and ARCIS daily climate
    # ------------------------------------------------------------
    base_url = (
        "https://cluster.klima.uni-bremen.de/~oggm/"
        "gdirs/oggm_v1.6/L3-L5_files/2025.6/"
        "elev_bands/W5E5/per_glacier"
    )

    gdirs = workflow.init_glacier_directories(
        [glacier_rgi_id],
        from_prepro_level=3,
        prepro_base_url=base_url,
        reset=reset,
        force=reset,
    )

    workflow.execute_entity_task(
        process_arcis_daily_data,
        gdirs,
        arcis_file=arcis_file,
        y0=y0,
        y1=y1,
        output_filesuffix="_daily",
    )

    calibration_y0 = 2001
    calibration_y1 = min(2020, y1)
    calibration_period = f"{calibration_y0}-01-01_{calibration_y1 + 1}-01-01"
    mb_years = np.arange(calibration_y0, calibration_y1 + 1)

    def calibrate(gdir, suffix, prcp_fac, temp_bias, fallback=None):
        ref = gdir.read_json("mb_calib")
        tasks.mb_calibration_from_scalar_mb(
            gdir,
            ref_mb=ref["reference_mb"],
            ref_mb_err=ref["reference_mb_err"],
            ref_mb_period=calibration_period,
            settings_filesuffix=suffix,
            observations_filesuffix=suffix,
            write_to_gdir=True,
            overwrite_gdir=True,
            overwrite_observations=True,
            melt_f=melt_f_start,
            prcp_fac=prcp_fac,
            temp_bias=temp_bias,
            calibrate_param1="melt_f",
            melt_f_min=melt_f_min,
            melt_f_max=melt_f_max,
            calibrate_param2=fallback,
            temp_bias_min=-5.0,
            temp_bias_max=5.0,
            calibrate_param3=None,
            mb_model_class=DailyTI_nocheck,
            filename=climate_filename,
        )
        return read_settings(gdir, suffix)

    # ------------------------------------------------------------
    # Reference member: defines one common initial glacier geometry
    # ------------------------------------------------------------
    print("\nReference calibration and inversion "
          f"(prcp_fac={ref_prcp_fac}, temp_bias={ref_temp_bias})")

    for gdir in gdirs:
        calibrate(gdir, "_daily", ref_prcp_fac, ref_temp_bias,
                  fallback="temp_bias")

    amb_kwargs = dict(mb_model_class=DailyTI_nocheck, mb_years=mb_years)
    if accepts(tasks.apparent_mb_from_any_mb, "settings_filesuffix"):
        amb_kwargs["settings_filesuffix"] = "_daily"

    workflow.execute_entity_task(tasks.apparent_mb_from_any_mb, gdirs,
                                 **amb_kwargs)
    workflow.calibrate_inversion_from_consensus(
        gdirs,
        apply_fs_on_mismatch=True,
        error_on_mismatch=True,
        filter_inversion_output=True,
    )
    workflow.execute_entity_task(tasks.init_present_time_glacier, gdirs)

    # ------------------------------------------------------------
    # Ensemble: fix prcp_fac and temp_bias, calibrate melt_f
    # ------------------------------------------------------------
    records = []

    for gdir in gdirs:
        for i, (pf, tb) in enumerate(
            itertools.product(prcp_fac_values, temp_bias_values), start=1
        ):
            tag = member_tag(pf, tb)
            print(f"\n[{i}/{n_members}] prcp_fac={pf}, temp_bias={tb}")

            record = {"rgi_id": gdir.rgi_id, "member": tag.strip("_"),
                      "prcp_fac": pf, "temp_bias": tb}

            # Calibrate melt_f; no fallback, so impossible combinations fail
            try:
                settings = calibrate(gdir, tag, pf, tb, fallback=None)
            except Exception as err:
                print(f"  Calibration failed: {err}")
                record.update(status="calibration_failed", melt_f=np.nan)
                records.append(record)
                continue

            record["melt_f"] = settings["melt_f"]
            record["winter_mb_mwe"] = modelled_winter_mb(
                gdir, settings, winter_start, winter_end
            )
            print(f"  melt_f={settings['melt_f']:.3f}, "
                  f"winter MB={record['winter_mb_mwe']:.3f} m w.e.")

            # Daily simulation for this member
            output_suffix = simulation_name + tag
            try:
                workflow.execute_entity_task(
                    run_with_hydro_daily,
                    [gdir],
                    settings_filesuffix=tag,
                    run_task=tasks.run_from_climate_data,
                    ys=y0,
                    ye=y1,
                    climate_filename=climate_filename,
                    climate_input_filesuffix="",
                    mb_model_class=DailyTI_nocheck,
                    output_filesuffix=output_suffix,
                    mb_elev_feedback="annual",
                    store_monthly_step=False,
                    store_annual=True,
                    fixed_geometry_spinup_yr=fixed_geometry_spinup_yr,
                )
                record["status"] = "ok"
                record.update(summarise_run(gdir, output_suffix))
            except Exception as err:
                print(f"  Simulation failed: {err}")
                record["status"] = "run_failed"

            records.append(record)

    # ------------------------------------------------------------
    # Summary table
    # ------------------------------------------------------------
    df = pd.DataFrame(records)

    if obs_winter_mb is not None and "winter_mb_mwe" in df:
        df["winter_mb_error"] = (df["winter_mb_mwe"] - obs_winter_mb).abs()
        df = df.sort_values("winter_mb_error")
        print(f"\nObserved winter MB: {obs_winter_mb} m w.e.")
        print("Best members by winter mass balance:")
        print(df.head(5).to_string(index=False))

    summary_csv = os.path.join(
        working_dir, f"ensemble_summary_{glacier_rgi_id}.csv"
    )
    df.to_csv(summary_csv, index=False)

    print("\nEnsemble summary:")
    print(df.to_string(index=False))
    print(f"\nSaved: {summary_csv}")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("Usage: python arcis_daily_ensemble.py <config.ini>")
        sys.exit(1)

    main(sys.argv[1])
