# -*- coding: utf-8 -*-
"""
Created on Thu Apr 23 15:24:55 2026

@author: Roseline
"""

# Charger les packages nécessaires
import numpy as np
import xarray as xr
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import datetime as dt

# Importation des données
path_dissic = 'Input/CanESM5/bgc/dissic_Omon_CanESM5_historical_r1i1p2f1_gn_*.nc'
dissic = xr.open_mfdataset(path_dissic, combine='by_coords')

path_talk = 'Input/CanESM5/bgc/talk_Omon_CanESM5_historical_r1i1p2f1_gn_*.nc'
talk = xr.open_mfdataset(path_talk, combine='by_coords')

path_so = 'Input/CanESM5/phys/so_Omon_CanESM5_historical_r1i1p2f1_gn_*.nc'
so = xr.open_mfdataset(path_so, combine='by_coords')

path_thetao = 'Input/CanESM5/phys/thetao_Omon_CanESM5_historical_r1i1p2f1_gn_*.nc'
thetao = xr.open_mfdataset(path_thetao, combine='by_coords')

path_tos = 'Input/CanESM5/phys/tos_Oday_CanESM5_historical_r1i1p2f1_gn_*.nc'
tos = xr.open_mfdataset(path_tos, combine='by_coords')

path_pyco2 = 'Output/CanESM5/pyco2sys_output_CanESM5_*.nc'
pyco2 = xr.open_mfdataset(path_pyco2, combine='by_coords')

pH = pyco2['pH_total']
pCO2 = pyco2['pCO2']
SA = pyco2['saturation_aragonite']

clim = xr.open_dataset('Output/CanESM5/MHWtoolbox_clim_output_CanESM5_1979-2014.nc')

thresh = xr.open_dataset('Output/CanESM5/MHWtoolbox_thresh_output_CanESM5_1979-2014.nc')

stats_temp = xr.open_mfdataset("Output/CanESM5/stats_temp_vs_arag_monthly.nc")

# Conversion de dissic et talk de mol/m3 en micromol/kg
rho = 1025  # densité moyenne de l’eau de mer (kg/m³)
talk = talk["talk"] * (1e6 / rho)
dissic = dissic["dissic"] * (1e6 / rho)

# =============================================================================
# Sélection du carré + moyenne spatiale
# =============================================================================

def compute_square_mean(ds_ref, datasets_dict, lat_point, lon_point, N=2):
    """
    Sélectionne un carré NxN autour du point le plus proche
    et calcule la moyenne spatiale des variables demandées.

    Parameters
    ----------
    ds_ref : xarray.Dataset
        Dataset de référence pour les coordonnées (ex: tos)
    datasets_dict : dict
        Dictionnaire : datasets_dict = {
            "tos": (tos, "tos"),
            "thetao": (thetao, "thetao"),
            ...
            }
    lat_point : float
    lon_point : float
    N : int
        Demi-taille du carré (ex : 1 → 3x3, 2 → 5x5)

    Returns
    -------
    results : dict
        Contient les moyennes spatiales + infos géométriques
    """

    # Trouver le pixel central le plus proche
    dist = np.sqrt(
        (ds_ref.latitude - lat_point)**2 +
        (ds_ref.longitude - lon_point)**2
    )

    j_center, i_center = np.unravel_index(dist.argmin(), dist.shape)

    # Définir les bornes du carré
    j_min = max(j_center - N, 0)
    j_max = min(j_center + N + 1, ds_ref.dims['j'])

    i_min = max(i_center - N, 0)
    i_max = min(i_center + N + 1, ds_ref.dims['i'])

    results = {}
    
    # Calculer la moyenne au sein de ce carré pour toutes les variables
    for name, ds in datasets_dict.items():

        square = ds.isel(
            j=slice(j_min, j_max),
            i=slice(i_min, i_max)
        )

        # Vérifier que j et i existent
        dims_to_mean = [d for d in ['j','i'] if d in square.dims]

        if len(dims_to_mean) == 0:
            print(f"⚠ {name} ignoré (pas de dims j/i)")
            continue

        results[name] = square.mean(
            dim=dims_to_mean,
            skipna=True
        )

    results["indices"] = (j_min, j_max, i_min, i_max)
    results["center_coords"] = (
        float(ds_ref.latitude[j_center, i_center].values),
        float(ds_ref.longitude[j_center, i_center].values)
    )

    return results

# =============================================================================
# Figure combinée :
# SST + climatologie + seuil
# ET
# Ωarag multi-profondeurs
# =============================================================================

def prepare_mhw_series(squares_mhw):
    """
    Prépare les séries SST, climatologie et seuil
    avec gestion des années bissextiles.
    """

    sst = squares_mhw["tos"]
    clim_series = squares_mhw["clim"]
    thresh_series = squares_mhw["thresh"]

    # Série temporelle quotidienne sans leap day
    start = dt.date(1979, 1, 1)
    end   = dt.date(2014, 12, 31)

    dates = [
        start + dt.timedelta(days=i)
        for i in range((end - start).days + 1)
    ]

    dates_no_leap = [
        d for d in dates
        if not (d.month == 2 and d.day == 29)
    ]

    def doy_365(d):
        doy = d.timetuple().tm_yday

        if (
            d.month > 2
            and d.year % 4 == 0
            and (d.year % 100 != 0 or d.year % 400 == 0)
        ):
            doy -= 1

        return doy

    dayofyear_365 = np.array([
        doy_365(d)
        for d in dates_no_leap
    ])

    clim_series = clim_series.sel(dayofyear=dayofyear_365)
    thresh_series = thresh_series.sel(dayofyear=dayofyear_365)

    return (
        dates_no_leap,
        sst.values,
        clim_series.values,
        thresh_series.values
    )


def plot_sst_arag_figure(
    squares,
    squares_mhw,
    place_name,
    model_name,
    depths_to_plot=[0, 10, 20, 50, 100, 200, 500],
    savepath=None
):

    fig, axes = plt.subplots(
        2, 1,
        figsize=(12, 10),
        sharex=True
    )

    letters = ['a.', 'b.']

    # =========================================================
    # (a) SST + climatologie + seuil
    # =========================================================

    (dates_no_leap, sst, clim_series, thresh_series) = prepare_mhw_series(squares_mhw)

    ax = axes[0]

    ax.plot(
        dates_no_leap,
        clim_series,
        color='blue',
        label='Climatologie'
    )

    ax.plot(
        dates_no_leap,
        thresh_series,
        color='green',
        label='Seuil'
    )

    ax.plot(
        dates_no_leap,
        sst,
        color='black',
        label='SST'
    )

    ax.set_ylabel("Température (°C)", fontsize=12)

    ax.xaxis.set_major_formatter(
        mdates.DateFormatter('%Y')
    )

    ax.grid(True, alpha=0.3)

    ax.legend(
        loc='upper center',
        ncol=3,
        frameon=True,
        fontsize=10
    )

    ax.text(
        0.03,
        0.95,
        letters[0],
        transform=ax.transAxes,
        fontsize=14,
        fontweight='bold',
        va='top',
        ha='left'
    )

    # =========================================================
    # (b) Ωarag multi-profondeurs
    # =========================================================

    ax = axes[1]

    SA = squares["Ω"]

    SA_sel = SA.sel(
        lev=depths_to_plot,
        method="nearest"
    )

    for target_depth, actual_depth in zip(
        depths_to_plot,
        SA_sel["lev"].values
    ):

        series = SA_sel.sel(lev=actual_depth)
        
        time = series["time"]
        time = mdates.date2num(time)

        ax.plot(
            time,
            series.values,
            label=f"{target_depth} m"
        )

    ax.set_ylabel("Ω", fontsize=12)
    ax.set_xlabel("Temps", fontsize=12)

    ax.xaxis.set_major_formatter(
        mdates.DateFormatter('%Y')
    )

    ax.grid(True, alpha=0.3)

    ax.legend(
        ncol=4,
        frameon=True,
        fontsize=10
    )

    ax.text(
        0.03,
        0.95,
        letters[1],
        transform=ax.transAxes,
        fontsize=14,
        fontweight='bold',
        va='top',
        ha='left'
    )

    plt.tight_layout()

    if savepath is not None:
        filename = (f"{savepath}/{place_name}_SST_OmegaArag_{model_name}_HD.png")
        plt.savefig(filename, dpi=400, bbox_inches='tight')

    plt.show()
    
# =============================================================================
# Figure multi-sous-plots :
# DIC, TA, S, pH, pCO2
# =============================================================================

def plot_carbonate_system_figure(
    squares,
    place_name,
    model_name,
    depths_to_plot=[0, 10, 20, 50, 100, 200, 500],
    savepath=None
):

    variables = [
        "DIC (μmol/kg)",
        "Alcalinité (μmol/kg)",
        "Salinité (psu)",
        "pH",
        "pCO2 (μatm)"
    ]

    letters = ['a.', 'b.', 'c.', 'd.', 'e.']

    fig, axes = plt.subplots(
        len(variables),
        1,
        figsize=(12, 16),
        sharex=True
    )

    for ax, var, letter in zip(axes, variables, letters):

        ds = squares[var]

        ds_sel = ds.sel(
            lev=depths_to_plot,
            method="nearest"
        )

        for target_depth, actual_depth in zip(
            depths_to_plot,
            ds_sel["lev"].values
        ):

            series = ds_sel.sel(lev=actual_depth)
            
            time = series["time"]
            time = mdates.date2num(time)

            ax.plot(
                time,
                series.values,
                label=f"{target_depth} m"
            )

        ax.set_ylabel(var, fontsize=12)

        ax.grid(True, alpha=0.3)

        ax.text(
            0.03,
            0.95,
            letter,
            transform=ax.transAxes,
            fontsize=14,
            fontweight='bold',
            va='top',
            ha='left'
        )

        ax.xaxis.set_major_formatter(
            mdates.DateFormatter('%Y')
        )

    axes[-1].set_xlabel("Temps", fontsize=12)

    # Légende unique
    handles, labels = axes[0].get_legend_handles_labels()

    fig.legend(
        handles,
        labels,
        loc='lower center',
        ncol=len(depths_to_plot),
        frameon=True,
        fontsize=10,
        bbox_to_anchor=(0.5, -0.01)
    )

    plt.tight_layout()

    if savepath is not None:
        filename = (f"{savepath}/{place_name}_CarbonateSystem_{model_name}.png")
        plt.savefig(filename, dpi=400, bbox_inches='tight')

    plt.show()
    
# =============================================================================
# Utilisation des fonctions
# =============================================================================

datasets = {
    "Température de surface (°C)": tos["tos"],
    "DIC (μmol/kg)": dissic,
    "Température (°C)": thetao["thetao"],
    "Alcalinité (μmol/kg)" : talk,
    "Salinité (psu)" : so["so"],
    "pH" : pH,
    "pCO2 (μatm)" : pCO2,
    "Ω" : SA
}


'''
Coordonnées cibles :
    Pour Fram Strait :
        lat_point = 79
        lon_point = 349
    Pour la Mer de Laptev :
        lat_point = 78
        lon_point = 125
    Pour la Mer de Barents :
        lat_point = 72
        lon_point = 42
'''

###################
### Fram Strait ###
###################

squares = compute_square_mean(
    tos,
    datasets,
    lat_point=79,
    lon_point=349,
    N=2
)
print(squares)

data_mhw = {
    "tos": tos["tos"],
    "clim": clim["tos"],
    "thresh": thresh["tos"],
}

squares_mhw = compute_square_mean(
    tos,
    data_mhw,
    lat_point=79,
    lon_point=349,
    N=2
)

plot_sst_arag_figure(
    squares=squares,
    squares_mhw=squares_mhw,
    place_name="FramStrait",
    model_name="CanESM5",
    depths_to_plot=[0,10,20,50,100,200,500],
    savepath="Output/CanESM5/Figures"
)

plot_carbonate_system_figure(
    squares=squares,
    place_name="FramStrait",
    model_name="CanESM5",
    depths_to_plot=[0,10,20,50,100,200,500],
    savepath="Output/CanESM5/Figures"
)

#####################
### Mer de Laptev ###
#####################

squares = compute_square_mean(
    tos,
    datasets,
    lat_point=78,
    lon_point=125,
    N=2
)
print(squares)

data_mhw = {
    "tos": tos["tos"],
    "clim": clim["tos"],
    "thresh": thresh["tos"],
}

squares_mhw = compute_square_mean(
    tos,
    data_mhw,
    lat_point=78,
    lon_point=125,
    N=2
)

plot_sst_arag_figure(
    squares=squares,
    squares_mhw=squares_mhw,
    place_name="LaptevSea",
    model_name="CanESM5",
    depths_to_plot=[0,10,20,50,100,200,500],
    savepath="Output/CanESM5/Figures"
)

plot_carbonate_system_figure(
    squares=squares,
    place_name="LaptevSea",
    model_name="CanESM5",
    depths_to_plot=[0,10,20,50,100,200,500],
    savepath="Output/CanESM5/Figures"
)

# Quantifier le décalage temporel entre les niveaux de profondeur
import numpy as np
import pandas as pd
import xarray as xr

temp = squares["Température (°C)"]

# Maximum par profondeur
temp_max = temp.max(dim="time", skipna=True)

# Remplace temporairement les NaN par -inf pour permettre argmax
temp_filled = temp.fillna(-np.inf)

# Indice du maximum
idx_max = temp_filled.argmax(dim="time")

# Détection des profondeurs entièrement NaN
all_nan = temp.isnull().all(dim="time")

# Met NaN sur les indices invalides
idx_max = idx_max.where(~all_nan)

# Dates correspondantes
dates_max = xr.full_like(idx_max, fill_value=np.datetime64("NaT"), dtype="datetime64[ns]")

valid = ~all_nan

dates_max = dates_max.where(
    ~valid,
    temp["time"].isel(time=idx_max.where(valid, 0).astype(int))
)

# Tableau final
df = pd.DataFrame({
    "Profondeur (m)": temp["lev"].values,
    "Température max (°C)": temp_max.values,
    "Indice temps": idx_max.values,
    "Date du max": dates_max.values
})

print(df)

######################
### Mer de Barents ###
######################

squares = compute_square_mean(
    tos,
    datasets,
    lat_point=72,
    lon_point=42,
    N=2
)
print(squares)

data_mhw = {
    "tos": tos["tos"],
    "clim": clim["tos"],
    "thresh": thresh["tos"],
}

squares_mhw = compute_square_mean(
    tos,
    data_mhw,
    lat_point=72,
    lon_point=42,
    N=2
)

plot_sst_arag_figure(
    squares=squares,
    squares_mhw=squares_mhw,
    place_name="BarentsSea",
    model_name="CanESM5",
    depths_to_plot=[0,10,20,50,100,200,500],
    savepath="Output/CanESM5/Figures"
)

plot_carbonate_system_figure(
    squares=squares,
    place_name="BarentsSea",
    model_name="CanESM5",
    depths_to_plot=[0,10,20,50,100,200,500],
    savepath="Output/CanESM5/Figures"
)


