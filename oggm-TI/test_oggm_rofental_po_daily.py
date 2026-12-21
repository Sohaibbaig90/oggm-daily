import os
import sys
import logging
import configparser
from functools import partial

import numpy as np
import xarray as xr
import yaml

from oggm import cfg, workflow, tasks, entity_task
from oggm.core import massbalance

# Existing daily hydro task from the original script (same directory).
from test_oggm_rofental import run_with_hydro_daily


log = logging.getLogger(__name__)


@entity_task(log)
def process_arcis_daily_data(
    gdir,
    arcis_file,
    y0=None,
    y1=None,
    output_filesuffix="_daily",
):
    """Create an OGGM daily climate file from the ARCIS gridded dataset.

    ARCIS input requirements:
      temp(time, lat, lon): daily mean temperature [degC]
      prcp(time, lat, lon): daily precipitation [kg m-2]
      hgt(lat, lon): grid-cell elevation [m]

    Output: climate_historical_daily.nc in the glacier directory.
    The nearest ARCIS grid cell to the glacier centre is used.
    """

    required_vars = {"temp", "prcp", "hgt"}

    with xr.open_dataset(arcis_file) as ds:
        missing = required_vars - set(ds.variables)
        if missing:
            raise ValueError(
                "ARCIS file is missing required variables: "
                + ", ".join(sorted(missing))
            )

        # Restrict to the requested period
        start = f"{y0}-01-01" if y0 is not None else None
        end = f"{y1}-12-31" if y1 is not None else None
        ds = ds.sel(time=slice(start, end))

        if ds.sizes["time"] == 0:
            raise ValueError(f"No ARCIS data available for {y0}–{y1}.")

        # Nearest ARCIS grid cell to the glacier centre
        point = ds.sel(lon=gdir.cenlon, lat=gdir.cenlat, method="nearest")

        ref_lon = float(point["lon"].values)
        ref_lat = float(point["lat"].values)
        ref_hgt = float(point["hgt"].values)

        if not np.isfinite(ref_hgt):
            raise ValueError(
                f"ARCIS elevation is not valid near glacier {gdir.rgi_id}."
            )

        temp = point["temp"].astype("float32")
        prcp = point["prcp"].astype("float32")

        out = xr.Dataset(
            data_vars={
                "temp": ("time", temp.values),
                "prcp": ("time", prcp.values),
            },
            coords={"time": point["time"].values},
        )

        # Calendar belongs in encoding, not attrs
        out["time"].attrs["standard_name"] = "time"
        out["time"].encoding["units"] = "days since 1801-01-01 00:00:00"
        out["time"].encoding["calendar"] = "standard"

        out["temp"].attrs = {
            "long_name": "daily mean near-surface air temperature",
            "standard_name": "air_temperature",
            "units": "degC",
        }

        out["prcp"].attrs = {
            "long_name": "daily total precipitation",
            "standard_name": "precipitation_amount",
            "units": "kg m-2",
        }

        # Required by OGGM get_climate_info()
        climate_yr_0 = int(point["time"].dt.year.values[0])
        climate_yr_1 = int(point["time"].dt.year.values[-1])

        out.attrs = {
            "ref_hgt": ref_hgt,
            "ref_pix_lon": ref_lon,
            "ref_pix_lat": ref_lat,
            "climate_source": "ARCIS daily temperature and precipitation",
            "climate_file": os.path.basename(arcis_file),
            "climate_grid_elevation": ref_hgt,
            "yr_0": climate_yr_0,
            "yr_1": climate_yr_1,
        }

        output_path = gdir.get_filepath(
            "climate_historical",
            filesuffix=output_filesuffix,
        )

        out.to_netcdf(output_path, engine="netcdf4", format="NETCDF4")

    log.info(
        "%s: ARCIS daily climate from grid cell lon=%.5f, lat=%.5f, hgt=%.1f m",
        gdir.rgi_id, ref_lon, ref_lat, ref_hgt,
    )


def _param_or_none(value):
    """Convert 'none' or empty strings from the INI file to None."""
    value = value.strip()
    return None if value.lower() in ("none", "") else value


def main(config_file):
    """Run OGGM using custom daily ARCIS climate data."""

    # ------------------------------------------------------------
    # Read INI configuration
    # ------------------------------------------------------------
    cp = configparser.ConfigParser()
    cp.read(config_file)

    general = cp["General"]
    oggm_config = cp["OGGM"]
    input_config = cp["InputData"]
    output_config = cp["Output"]
    calib_config = cp["Calibration"] if cp.has_section("Calibration") else {}

    working_dir = general.get("working_dir")
    reset = general.getboolean("reset", fallback=False)

    y0 = input_config.getint("y0", fallback=2001)
    y1 = input_config.getint("y1", fallback=2025)

    glacier_rgi_id = input_config.get("glacier_rgi_id")
    if not glacier_rgi_id or glacier_rgi_id == "None":
        raise ValueError("Set glacier_rgi_id in the [InputData] section.")

    simulation_name = output_config.get(
        "simulation_name", fallback="_ARCIS_daily"
    )

    arcis_file = input_config.get(
        "arcis_climate_file",
        fallback=(
            "/exports/csce/datastore/geos/users/sbaig/tutorials/notebooks/"
            "ARCIS_PR_TAVG_2001-2025.nc"
        ),
    )
    if not os.path.isfile(arcis_file):
        raise FileNotFoundError(f"ARCIS climate file not found:\n{arcis_file}")

    fixed_geometry_spinup_yr = input_config.getint(
        "fixed_geometry_spinup_yr", fallback=2017
    )

    # ------------------------------------------------------------
    # Calibration settings (from [Calibration] in the INI file)
    # ------------------------------------------------------------
    def _getfloat(key, default):
        if hasattr(calib_config, "getfloat"):
            return calib_config.getfloat(key, fallback=default)
        return default

    def _getstr(key, default):
        if hasattr(calib_config, "get"):
            return calib_config.get(key, fallback=default)
        return default

    calibrate_param = _param_or_none(_getstr("calibrate_param", "melt_f"))
    fallback_param = _param_or_none(_getstr("fallback_param", "temp_bias"))

    param_values = {
        "melt_f": _getfloat("melt_f", 5.0),
        "prcp_fac": _getfloat("prcp_fac", 1.0),
        "temp_bias": _getfloat("temp_bias", 0.0),
    }

    param_bounds = {
        "melt_f_min": _getfloat("melt_f_min", 1.0),
        "melt_f_max": _getfloat("melt_f_max", 20.0),
        "prcp_fac_min": _getfloat("prcp_fac_min", 0.5),
        "prcp_fac_max": _getfloat("prcp_fac_max", 5.0),
        "temp_bias_min": _getfloat("temp_bias_min", -5.0),
        "temp_bias_max": _getfloat("temp_bias_max", 5.0),
    }

    valid_params = {"melt_f", "prcp_fac", "temp_bias", None}
    if calibrate_param not in valid_params or fallback_param not in valid_params:
        raise ValueError(
            "calibrate_param and fallback_param must be "
            "melt_f, prcp_fac, temp_bias, or none."
        )
    if calibrate_param is not None and calibrate_param == fallback_param:
        raise ValueError("calibrate_param and fallback_param must differ.")

    # ------------------------------------------------------------
    # Initialise OGGM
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

    # ------------------------------------------------------------
    # Daily mass-balance configuration
    # ------------------------------------------------------------
    DailyTI_nocheck = partial(
        massbalance.DailyTIModel,
        check_calib_params=False,
    )

    settings_filesuffix = "_daily"
    observations_filesuffix = "_daily"
    climate_filename = "climate_historical_daily"

    print(f"Working directory: {working_dir}")
    print(f"Selected glacier: {glacier_rgi_id}")
    print(f"ARCIS climate file: {arcis_file}")
    print(f"Simulation period: {y0}–{y1}")
    print(f"Fixed-geometry spin-up year: {fixed_geometry_spinup_yr}")
    print(f"Calibrated parameter: {calibrate_param}")
    print(f"Fallback parameter: {fallback_param}")
    print(f"Parameter values: {param_values}")

    # ------------------------------------------------------------
    # Initialise level-3 preprocessed glacier directory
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

    # ------------------------------------------------------------
    # Create the daily ARCIS climate file for each glacier
    # ------------------------------------------------------------
    workflow.execute_entity_task(
        process_arcis_daily_data,
        gdirs,
        arcis_file=arcis_file,
        y0=y0,
        y1=y1,
        output_filesuffix="_daily",
    )

    # ------------------------------------------------------------
    # Calibrate the DailyTIModel with ARCIS climate
    # ------------------------------------------------------------
    calibration_y0 = 2001
    calibration_y1 = min(2020, y1)

    if calibration_y1 < calibration_y0:
        raise ValueError("ARCIS period is too short for 2001–2020 calibration.")

    calibration_period = f"{calibration_y0}-01-01_{calibration_y1 + 1}-01-01"

    for gdir in gdirs:
        # Reference (geodetic) mass balance from the level-3 directory
        original_mb_calib = gdir.read_json("mb_calib")

        if calibrate_param is None:
            print(f"{gdir.rgi_id}: using fixed parameters, no calibration")
            for name, value in param_values.items():
                gdir.settings[name] = value
        else:
            print(
                f"Calibrating {gdir.rgi_id} ({calibrate_param}, "
                f"fallback: {fallback_param}) for {calibration_period}"
            )

            tasks.mb_calibration_from_scalar_mb(
                gdir,
                ref_mb=original_mb_calib["reference_mb"],
                ref_mb_err=original_mb_calib["reference_mb_err"],
                ref_mb_period=calibration_period,
                settings_filesuffix=settings_filesuffix,
                observations_filesuffix=observations_filesuffix,
                write_to_gdir=True,
                overwrite_gdir=True,
                overwrite_observations=True,
                calibrate_param1=calibrate_param,
                calibrate_param2=fallback_param,
                calibrate_param3=None,
                mb_model_class=DailyTI_nocheck,
                filename=climate_filename,
                **param_values,   # fixed values / starting values
                **param_bounds,   # calibration ranges
            )

        # Report the saved ARCIS calibration (settings_daily.yml)
        settings_path = os.path.join(
            gdir.dir, f"settings{settings_filesuffix}.yml"
        )
        if os.path.isfile(settings_path):
            with open(settings_path) as f:
                saved = yaml.safe_load(f)
            print(f"\nCalibration saved in: {settings_path}")
            for key in ("baseline_climate_source", "melt_f",
                        "prcp_fac", "temp_bias", "reference_mb"):
                print(f"  {key}: {saved.get(key)}")

            temp_bias = saved.get("temp_bias")
            if temp_bias is not None and abs(temp_bias) > 2:
                print(
                    f"  WARNING: temp_bias = {temp_bias:.2f} °C is large; "
                    "consider changing melt_f."
                )
        else:
            print(f"Calibration file not found: {settings_path}")

    # ------------------------------------------------------------
    # Apparent mass balance and inversion
    # ------------------------------------------------------------
    inversion_mb_years = np.arange(calibration_y0, calibration_y1 + 1)

    workflow.execute_entity_task(
        tasks.apparent_mb_from_any_mb,
        gdirs,
        mb_model_class=DailyTI_nocheck,
        mb_years=inversion_mb_years,
    )

    workflow.calibrate_inversion_from_consensus(
        gdirs,
        apply_fs_on_mismatch=True,
        error_on_mismatch=True,
        filter_inversion_output=True,
    )

    workflow.execute_entity_task(tasks.init_present_time_glacier, gdirs)

    # ------------------------------------------------------------
    # Daily glacier simulation and daily hydrological diagnostics
    # ------------------------------------------------------------
    workflow.execute_entity_task(
        run_with_hydro_daily,
        gdirs,
        settings_filesuffix=settings_filesuffix,
        run_task=tasks.run_from_climate_data,
        ys=y0,
        ye=y1,
        climate_filename=climate_filename,
        climate_input_filesuffix="",
        mb_model_class=DailyTI_nocheck,
        output_filesuffix=simulation_name,
        mb_elev_feedback="annual",
        store_monthly_step=False,
        store_annual=True,
        fixed_geometry_spinup_yr=fixed_geometry_spinup_yr,
    )

    print("\nARCIS daily OGGM workflow completed successfully.")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("Usage: python test_oggm_rofental_po_daily.py <config.ini>")
        sys.exit(1)

    main(sys.argv[1])
