# -*- coding: utf-8 -*-
"""
Created on Sun Oct 12 12:06:31 2025

@author: Roseline
"""

# Charger les packages nécessaires
import xarray as xr
import PyCO2SYS as pyco2
import numpy as np
import gsw

# =============================================================================
# Calcul du pH, pCO2 et saturation_aragonite avec pyCO2sys
# =============================================================================
# Importation des données
path_dissic = 'Input/CanESM5/bgc/dissic_Omon_CanESM5_historical_r1i1p2f1_gn_2011-2014_50N_zip.nc'
dissic = xr.open_dataset(path_dissic)
print(dissic)

path_talk = 'Input/CanESM5/bgc/talk_Omon_CanESM5_historical_r1i1p2f1_gn_2011-2014_50N_zip.nc'
talk = xr.open_dataset(path_talk)
print(talk)

path_so = 'Input/CanESM5/phys/so_Omon_CanESM5_historical_r1i1p2f1_gn_2011-2014_50N_zip.nc'
so = xr.open_dataset(path_so)
print(so)

path_thetao = 'Input/CanESM5/phys/thetao_Omon_CanESM5_historical_r1i1p2f1_gn_2011-2014_50N_zip.nc'
thetao = xr.open_dataset(path_thetao)
print(thetao)

# Conversion de dissic et talk de mol/m3 en micromol/kg
rho = 1025  # densité moyenne de l’eau de mer (kg/m³)
talk_umolkg = talk["talk"] * (1e6 / rho)
dissic_umolkg = dissic["dissic"] * (1e6 / rho)
print(talk_umolkg)
talk_umolkg.dims
talk_umolkg.coords

# Conversion profondeur (m) en pression (dbar)
pressure = gsw.p_from_z(-talk["lev"], talk["latitude"].mean().values)

# Création d'une liste vide pour stocker les résultats
output_list = []

# Boucle de calcul
for t in range(len(talk_umolkg.time)):
    pressure_3d = np.broadcast_to(pressure.values[:, np.newaxis, np.newaxis],
                                  talk_umolkg.isel(time=t).values.shape)
    
    print(f"Calcul pour le pas de temps {t+1}/{len(talk_umolkg.time)}")

    res = pyco2.sys(
        par1=talk_umolkg.isel(time=t).values,
        par2=dissic_umolkg.isel(time=t).values,
        par1_type=1,
        par2_type=2,
        salinity=so["so"].isel(time=t).values,
        temperature=thetao["thetao"].isel(time=t).values,
        pressure=pressure_3d,
    )

    tmp = xr.Dataset(
        {
            "pH_total": (("lev", "j", "i"), res["pH_total"]),
            "pCO2": (("lev", "j", "i"), res["pCO2"]),
            "saturation_calcite": (("lev", "j", "i"), res["saturation_calcite"]),
            "saturation_aragonite": (("lev", "j", "i"), res["saturation_aragonite"]),
        },
        coords={
            "time": talk_umolkg["time"].isel(time=t),
            "lev": talk_umolkg["lev"],
            "latitude": talk_umolkg["latitude"],
            "longitude": talk_umolkg["longitude"],
        },
    )

    output_list.append(tmp)

# Stockage et enregistrement des données dans un dossier output
bgc_out = xr.concat(output_list, dim="time")
bgc_out.to_netcdf("Output/CanESM5/pyco2sys_output_CanESM5_2011-2014.nc")