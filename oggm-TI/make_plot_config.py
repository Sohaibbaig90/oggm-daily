# -*- coding: utf-8 -*-
"""
Created on Thu Dec  3 17:32:47 2026

@author: sbaig
"""

import os

# ------------------------------------------------------------
# Edit these values
# ------------------------------------------------------------
config_dir = "/exports/geos.ed.ac.uk/iceocean/sbaig/rofental_oggm_fsm/scripts/rofental_workflow_Daily_TIModel"
config_file = os.path.join(config_dir, "plot_mb_profiles.ini")

os.makedirs(config_dir, exist_ok=True)

base_dir = "/exports/geos.ed.ac.uk/iceocean/sbaig/result_daily_ARCIS_ensemble"
glacier_dir = os.path.join(
    base_dir, "per_glacier/RGI60-11/RGI60-11.01/RGI60-11.01863"
)
excel_file = os.path.join(base_dir, "IT_mass_balance_bands.xlsx")
output_dir = base_dir

sheet_name = "LA MARE (SOUTHERN BRANCH)"

file_pattern = "fl_diagnostics_ARCIS_daily_pf*_tb*.nc"
flowlines = "main"        # main or all
mb_unit_factor = 1.0      # e.g. 0.9 if model MB is m ice yr-1

year_start = 2001
year_end = 2024
elev_bin = 50
match_obs_years = True

# ------------------------------------------------------------
# Write the config file (plain text keeps the comments)
# ------------------------------------------------------------
text = f"""[Paths]
glacier_dir = {glacier_dir}
excel_file = {excel_file}
output_dir = {output_dir}

[Observations]
sheet_name = {sheet_name}

[Model]
# Ensemble flowline files
file_pattern = {file_pattern}
# main = last (main) flowline only; all = all flowlines
flowlines = {flowlines}
# Multiply model climatic_mb by this (e.g. 0.9 if model is m ice yr-1)
mb_unit_factor = {mb_unit_factor}

[Plot]
year_start = {year_start}
year_end = {year_end}
# Elevation band width (m) used to average profiles
elev_bin = {elev_bin}
# True = average the model only over years that have observations
match_obs_years = {match_obs_years}
"""

with open(config_file, "w") as f:
    f.write(text)

print(f"Created: {os.path.abspath(config_file)}")
print(text)
