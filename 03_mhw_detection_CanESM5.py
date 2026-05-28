# -*- coding: utf-8 -*-
"""
Created on Mon Nov 10 11:28:43 2025

@author: Roseline
"""

# Charger les packages nécessaires
import pandas as pd
import xarray as xr
import bipolarMhwToolBox as mhw

# =============================================================================
# Détection des canicules marines
# =============================================================================
# Charger les données
path_tos = 'Input/CanESM5/phys/tos_Oday_CanESM5_historical_r1i1p2f1_gn_*.nc'
ds = xr.open_mfdataset(path_tos, combine='by_coords')
print(ds)

# Calculer la climatologie et le threshold
clim = mhw.smoothedClima_mhw(ds.tos)
thresh = mhw.smoothedThresh_mhw(ds.tos).compute()
print(clim)
print(thresh)

# Sauvegarder clim et thresh
clim.to_netcdf("Output/IPSL/MHWtoolbox_clim_output_IPSL_1979-2014.nc")
thresh.to_netcdf("Output/IPSL/MHWtoolbox_thresh_output_IPSL_1979-2014.nc")

# Charger clim et thresh
clim = xr.open_dataset("Output/IPSL/MHWtoolbox_clim_output_IPSL_1979-2014.nc")
thresh = xr.open_dataset("Output/IPSL/MHWtoolbox_thresh_output_IPSL_1979-2014.nc")

# Préparer les inputs
ds_inputs = xr.merge([ds.tos,clim.rename({'tos' : 'Seas'}), thresh.rename({'tos' :'Thresh'})]).chunk(dict(time=-1))
print(ds_inputs.time.dtype)
# time is an object => should be datetime64[ns] or dtype('<M8[ns]')
new_time = pd.to_datetime([t.strftime("%Y-%m-%d %H:%M:%S") for t in ds_inputs.time.values])
ds_inputs = ds_inputs.assign_coords(time=new_time)
print(ds_inputs.time.dtype)

# Calcul
mhw_metrics = mhw.calculate_MHWs_metrics(ds_inputs.chunk(dict(time=-1)))
mhw_metrics = mhw_metrics.compute()

# Sauvegarder mhw_metrics
mhw_metrics.to_netcdf("Output/IPSL/MHWtoolbox_mhw_metrics_output_IPSL_1979-2014.nc")
