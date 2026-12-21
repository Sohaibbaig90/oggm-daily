import os
import sys
import configparser
import numpy as np
import xarray as xr

from oggm import cfg, utils, workflow, tasks
from oggm.core import massbalance
from oggm.core.massbalance import mb_calibration_from_scalar_mb
from oggm.sandbox import distribute_2d


def prepare_arcis_monthly(arcis_daily_file, arcis_monthly_file):
    """Convert daily ARCIS data into monthly climate data for OGGM.

    Expected input variables:
      temp(time, lat, lon) : daily mean temperature [degC]
      prcp(time, lat, lon) : daily precipitation [kg m-2]
      hgt(lat, lon)        : surface elevation [m]
    """

    required_variables = {"temp", "prcp", "hgt"}

    print(f"Reading daily ARCIS file:\n{arcis_daily_file}")

    with xr.open_dataset(arcis_daily_file) as ds:

        missing = required_variables - set(ds.variables)
        if missing:
            raise ValueError(
                "ARCIS data are missing required variables: "
                + ", ".join(sorted(missing))
            )

        # Daily mean temperature -> monthly mean temperature
        temp_monthly = (
            ds["temp"]
            .resample(time="MS")
            .mean(skipna=True)
            .astype("float32")
        )

        # Daily precipitation -> monthly precipitation total
        prcp_monthly = (
            ds["prcp"]
            .resample(time="MS")
            .sum(skipna=True)
            .astype("float32")
        )

        monthly_ds = xr.Dataset(
            data_vars={
                "temp": temp_monthly,
                "prcp": prcp_monthly,
                "hgt": ds["hgt"].astype("float32"),
            },
            coords={
                "time": temp_monthly["time"],
                "lat": ds["lat"],
                "lon": ds["lon"],
            },
        )

        # Do not put calendar in attrs: xarray stores it in encoding.
        monthly_ds["time"].attrs = {
            "standard_name": "time",
        }

        monthly_ds["time"].encoding = {
            "units": "days since 1801-01-01 00:00:00",
            "calendar": "standard",
        }

        monthly_ds["lat"].attrs = {
            "long_name": "latitude",
            "standard_name": "latitude",
            "units": "degrees_north",
        }

        monthly_ds["lon"].attrs = {
            "long_name": "longitude",
            "standard_name": "longitude",
            "units": "degrees_east",
        }

        monthly_ds["temp"].attrs = {
            "long_name": "2m temperature",
            "standard_name": "air_temperature",
            "units": "degC",
            "cell_methods": "time: mean",
        }

        monthly_ds["prcp"].attrs = {
            "long_name": "total precipitation amount",
            "standard_name": "precipitation_amount",
            "units": "kg m-2",
            "cell_methods": "time: sum",
        }

        monthly_ds["hgt"].attrs = {
            "long_name": "surface height",
            "standard_name": "surface_altitude",
            "units": "m",
        }

        monthly_ds.attrs = {
            "title": "Monthly ARCIS climate data prepared for OGGM",
            "source": os.path.basename(arcis_daily_file),
            "comment": (
                "Daily temperature aggregated to monthly mean; "
                "daily precipitation aggregated to monthly total."
            ),
        }

        print(f"Writing monthly ARCIS file:\n{arcis_monthly_file}")

        monthly_ds.to_netcdf(
            arcis_monthly_file,
            engine="netcdf4",
        )

    print("Monthly ARCIS climate file created successfully.\n")


def main(config_file):
    """Run OGGM with custom monthly ARCIS climate data."""

    # --------------------------------------------------------------
    # Read configuration
    # --------------------------------------------------------------
    cp = configparser.ConfigParser()
    cp.read(config_file)

    general = cp["General"]
    oggm_config = cp["OGGM"]
    input_config = cp["InputData"]
    output_config = cp["Output"]

    working_dir = general.get("working_dir")
    reset = general.getboolean("reset", fallback=False)

    y0 = input_config.getint("y0", fallback=2001)
    y1 = input_config.getint("y1", fallback=2025)

    # A direct RGI60 ID avoids downloading the full RGI outline archive.
    glacier_rgi_id = input_config.get("glacier_rgi_id")

    if not glacier_rgi_id or glacier_rgi_id == "None":
        raise ValueError(
            "Set glacier_rgi_id in the [InputData] section of the INI file."
        )

    prcp_fac = input_config.getfloat("prcp_fac", fallback=2.0)

    simulation_name = output_config.get(
        "simulation_name",
        fallback="_ARCIS",
    )

    arcis_daily_file = input_config.get(
        "arcis_climate_file",
        fallback=(
            "/exports/csce/datastore/geos/users/sbaig/tutorials/notebooks/"
            "ARCIS_PR_TAVG_2001-2025.nc"
        ),
    )

    if not os.path.isfile(arcis_daily_file):
        raise FileNotFoundError(
            f"ARCIS file was not found:\n{arcis_daily_file}"
        )

    # --------------------------------------------------------------
    # Initialise OGGM
    # --------------------------------------------------------------
    cfg.initialize(logging_level="WARNING")

    cfg.PATHS["working_dir"] = working_dir
    os.makedirs(working_dir, exist_ok=True)

    cfg.PARAMS["use_multiprocessing"] = oggm_config.getboolean(
        "use_multiprocessing",
        fallback=False,
    )

    cfg.PARAMS["mp_processes"] = oggm_config.getint(
        "mp_processes",
        fallback=1,
    )

    cfg.PARAMS["border"] = oggm_config.getint(
        "border",
        fallback=80,
    )

    cfg.PARAMS["continue_on_error"] = False
    cfg.PARAMS["use_compression"] = True
    cfg.PARAMS["store_model_geometry"] = True
    cfg.PARAMS["store_fl_diagnostics"] = True

    # Tell OGGM that custom climate input will be used.
    cfg.PARAMS["baseline_climate"] = "CUSTOM"

    # --------------------------------------------------------------
    # Create monthly ARCIS climate file
    # --------------------------------------------------------------
    arcis_monthly_file = os.path.join(
        working_dir,
        "ARCIS_PR_TAVG_2001-2025_monthly.nc",
    )

    if reset or not os.path.isfile(arcis_monthly_file):
        prepare_arcis_monthly(
            arcis_daily_file,
            arcis_monthly_file,
        )

    cfg.PATHS["climate_file"] = arcis_monthly_file

    # ARCIS is converted to monthly input.
    mb_model_class = massbalance.MonthlyTIModel
    climate_filename = "climate_historical"

    print(f"Working directory: {working_dir}")
    print(f"Selected glacier: {glacier_rgi_id}")
    print(f"ARCIS daily file: {arcis_daily_file}")
    print(f"ARCIS monthly file: {arcis_monthly_file}")
    print(f"Simulation period: {y0}–{y1}")
    print(f"Precipitation factor: {prcp_fac}\n")

    # --------------------------------------------------------------
    # Initialise OGGM glacier directory from preprocessed Level 3
    # --------------------------------------------------------------
    base_url = (
        "https://cluster.klima.uni-bremen.de/~oggm/"
        "gdirs/oggm_v1.6/L3-L5_files/2025.6/"
        "elev_bands/W5E5/per_glacier"
    )

    rgi_ids = [glacier_rgi_id]

    gdirs = workflow.init_glacier_directories(
        rgi_ids,
        from_prepro_level=3,
        prepro_base_url=base_url,
        reset=reset,
        force=reset,
    )

    # --------------------------------------------------------------
    # Process custom ARCIS climate for the glacier
    # --------------------------------------------------------------
    workflow.execute_entity_task(
        tasks.process_custom_climate_data,
        gdirs,
        y0=y0,
        y1=y1,
    )

    # --------------------------------------------------------------
    # Prepare the inversion, as in script2.pdf
    # --------------------------------------------------------------
    workflow.execute_entity_task(
        tasks.prepare_for_inversion,
        gdirs,
    )

    # --------------------------------------------------------------
    # Mass-balance calibration using custom ARCIS climate
    # --------------------------------------------------------------
    geodetic_mb = utils.get_geodetic_mb_dataframe()

    # ARCIS starts in 2001. The standard reference rate is 2000–2020.
    geodetic_period = "2000-01-01_2020-01-01"
    calibration_period = "2001-01-01_2020-01-01"

    for gdir in gdirs:

        geodetic_row = geodetic_mb[
            (geodetic_mb.index == gdir.rgi_id)
            & (geodetic_mb.period == geodetic_period)
        ]

        if geodetic_row.empty:
            raise ValueError(
                f"No geodetic mass-balance reference was found for "
                f"{gdir.rgi_id}, {geodetic_period}."
            )

        ref_mb = geodetic_row.dmdtda.values[0]
        ref_mb_err = geodetic_row.err_dmdtda.values[0]

        print(
            f"Calibrating {gdir.rgi_id}: "
            f"reference mass balance = {ref_mb:.4f}"
        )

        mb_calibration_from_scalar_mb(
            gdir,
            ref_mb=ref_mb,
            ref_mb_err=ref_mb_err,
            ref_mb_period=calibration_period,
            prcp_fac=prcp_fac,
            calibrate_param1="melt_f",
            calibrate_param2="temp_bias",
            overwrite_gdir=True,
            mb_model_class=mb_model_class,
            filename=climate_filename,
        )

    # Use years available in the ARCIS climate file.
    inversion_mb_years = np.arange(2001, 2021)

    workflow.execute_entity_task(
        tasks.apparent_mb_from_any_mb,
        gdirs,
        mb_model_class=mb_model_class,
        mb_years=inversion_mb_years,
    )


    # --------------------------------------------------------------
    # Consensus ice-thickness inversion
    # --------------------------------------------------------------
    workflow.calibrate_inversion_from_consensus(
        gdirs,
        apply_fs_on_mismatch=True,
        error_on_mismatch=True,
        filter_inversion_output=True,
    )

    workflow.execute_entity_task(
        tasks.init_present_time_glacier,
        gdirs,
    )

    # --------------------------------------------------------------
    # Run simulation with ARCIS climate
    # --------------------------------------------------------------
    workflow.execute_entity_task(
        tasks.run_with_hydro,
        gdirs,
        run_task=tasks.run_from_climate_data,
        ys=y0,
        ye=y1,
        climate_filename=climate_filename,
        mb_model_class=mb_model_class,
        store_monthly_hydro=True,
        output_filesuffix=simulation_name,
    )

    # --------------------------------------------------------------
    # Distribute thickness over the glacier grid
    # --------------------------------------------------------------
#    workflow.execute_entity_task(
#        distribute_2d.add_smoothed_glacier_topo,
#       gdirs,
#    )

#    workflow.execute_entity_task(
#        distribute_2d.assign_points_to_band,
#        gdirs,
#    )

#    workflow.execute_entity_task(
#        distribute_2d.distribute_thickness_from_simulation,
#        gdirs,
#        input_filesuffix=simulation_name,
#    )

#    print("\nARCIS OGGM workflow completed successfully.")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("Usage:")
        print("python test_oggm_rofental_po.py <config.ini>")
        sys.exit(1)

    main(sys.argv[1])
