# -*- coding: utf-8 -*-
"""
Created on Thu Apr 23 11:39:48 2026

@author: Roseline
"""

import xarray as xr 
import numpy as np 
import PyCO2SYS as pyco2 
import gsw 
import matplotlib.pyplot as plt 
import matplotlib.dates as mdates 

# ============================================================================= 
# Charger les données 
# ============================================================================= 

path_dissic = 'Input/CanESM5/bgc/dissic_Omon_CanESM5_historical_r1i1p2f1_gn_*.nc' 
dissic = xr.open_mfdataset(path_dissic, combine='by_coords') 

path_talk = 'Input/CanESM5/bgc/talk_Omon_CanESM5_historical_r1i1p2f1_gn_*.nc' 
talk = xr.open_mfdataset(path_talk, combine='by_coords') 

path_so = 'Input/CanESM5/phys/so_Omon_CanESM5_historical_r1i1p2f1_gn_*.nc' 
so = xr.open_mfdataset(path_so, combine='by_coords') 

path_thetao = 'Input/CanESM5/phys/thetao_Omon_CanESM5_historical_r1i1p2f1_gn_*.nc' 
thetao = xr.open_mfdataset(path_thetao, combine='by_coords') 

path_pyco2sys = 'Output/CanESM5/pyco2sys_output_CanESM5_*.nc' 
pyco2sys = xr.open_mfdataset(path_pyco2sys, combine='by_coords') 

# ============================================================================= 
# Conversion de dissic et talk de mol/m3 en micromol/kg
# ============================================================================= 
 
rho = 1025 # densité moyenne de l’eau de mer (kg/m³) 
talk = talk["talk"] * (1e6 / rho)
dissic = dissic["dissic"] * (1e6 / rho)

# ============================================================================= 
# Fonction pour sélection du carré et moyenne spatiale 
# ============================================================================= 

def compute_square_mean(ds_ref, datasets_dict, lat_point, lon_point, N=2, lev_indices=None):
    """
    Sélectionne un carré NxN autour du point le plus proche
    et calcule la moyenne spatiale des variables demandées, 
    avec possibilité de filtrer certains niveaux verticaux.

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
        Demi-taille du carré (ex : 1 → 3x3 ou 2 → 5x5)
    lev_indices : list ou None
        Liste des indices verticaux à conserver (ex: [0, 10, 20, 50, 100, 200, 500])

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
        
        # Sélection des niveaux verticaux si demandé
        if lev_indices is not None:
            for lev_dim in ['lev', 'depth', 'deptht', 'olevel']:
                if lev_dim in square.dims:
                    square = square.sel({lev_dim: lev_indices}, method="nearest")
                    break  # on s'arrête dès qu'on trouve la dimension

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
# Fonction pour calculer Omega 
# ============================================================================= 

def omega_from_state(DIC, Alk, T, S, pressure): 
    
	# Calcul de Omega avec pyCO2sys 
    out = pyco2.sys( 
		par1=DIC, 
		par2=Alk, 
		par1_type=2, # DIC 
		par2_type=1, # TA 
		salinity=S, 
		temperature=T, 
		pressure=pressure, 
	) 

    return out['saturation_aragonite']

# ============================================================================= 
# Fonction pour tracer les séries temporelles multi-profondeurs 
# ============================================================================= 
import math

def plot_multivar_timeseries_by_depth(
    ds,
    variables,
    place_name,
    model_name,
    depths_to_plot=None,
    ncols=2,
    savepath=None,
):

    # --- Normalize input to Dataset ---
    if isinstance(ds, xr.DataArray):
        if ds.name is None:
            raise ValueError("DataArray must have a name to be converted to Dataset")
        ds = ds.to_dataset()

    # --- Validate variables ---
    available_vars = list(ds.data_vars)
    valid_vars = [v for v in variables if v in available_vars]

    if not valid_vars:
        raise ValueError(f"No valid variables found. Available: {available_vars}")

    missing = [v for v in variables if v not in available_vars]
    if missing:
        print(f"[Warning] Ignored missing variables: {missing}")

    # --- Ensure required coords ---
    if "lev" not in ds.coords or "time" not in ds.coords:
        raise ValueError("Dataset must contain 'lev' and 'time' coordinates")

    # --- Select depths ---
    if depths_to_plot is not None:
        ds_sel = ds.sel(lev=depths_to_plot, method="nearest")
    else:
        ds_sel = ds

    ds_sel = ds_sel.sortby("lev")
    depths = ds_sel["lev"].values
    n_depths = len(depths)

    # --- Subplot grid ---
    nrows = math.ceil(n_depths / ncols)
    
    fig, axes = plt.subplots(
        nrows=nrows,
        ncols=ncols,
        figsize=(5 * ncols, 3 * nrows),
        sharex=True,
        sharey=True,
    )

    axes = axes.flatten() if n_depths > 1 else [axes]
    last_two = set(range(max(0, n_depths - 2), n_depths))
    
    # --- Handling time dimension ---
    time = ds["time"]
    time = mdates.date2num(time)
    # convertir le temps en numpy datetime64 (automatiquement accpeté par xarray)

    # --- Plot loop ---
    for i, lev_value in enumerate(depths):
        ax = axes[i]
            
        for var in valid_vars:
            da = ds_sel[var]

            if "time" not in da.dims or "lev" not in da.dims:
                print(f"[Skip dims] {var}: {da.dims}")
                continue

            try:
                # Ensure consistent order
                da = da.transpose("time", "lev")

                series = da.sel(lev=lev_value, method="nearest")

            except Exception as e:
                print(f"[Skip sel] {var}: {e}")
                continue

            ax.plot(time, series.values, label=var)

        if depths_to_plot is not None:
            ax.set_title(f"{depths_to_plot[i]:.0f} m", fontsize=12)
        else:
            ax.set_title(f"{float(lev_value):.0f} m", fontsize=12)
        
        letters = [f"{chr(97+i)}." for i in range(len(depths))]
        ax.text(
            0.03,
            0.95,
            letters[i],
            transform=ax.transAxes,
            fontsize=14,
            fontweight='bold',
            va='top',
            ha='left'
        )
        
        ax.grid(True, alpha=0.3)

        # X label uniquement sur dernier row
        if i >= n_depths - ncols:
            ax.set_xlabel("Temps", fontsize=12)
        else:
            ax.set_xlabel("")
            
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))

        if i not in last_two:
            ax.tick_params(axis="x", labelbottom=False)
        else:
            ax.tick_params(axis="x", labelbottom=True)
            
    # supprimer axes vides
    for j in range(i + 1, len(axes)): 
        fig.delaxes(axes[j])
    
    # Légende
    handles, labels = axes[0].get_legend_handles_labels()
    
    if handles:
        fig.legend(handles, labels, loc="lower center", ncol=len(valid_vars), frameon=True, fontsize=12)
        
    fig.tight_layout(rect=[0, 0.05, 1, 1])

    # --- Save ---
    if savepath is not None:
        filename = f"{savepath}_HD.png"
        plt.savefig(filename, dpi=400, bbox_inches="tight")

    plt.show()
    
# ============================================================================= 
# Utilisation des fonctions 
# ============================================================================= 

# Conversion de la profondeur (m) en pression (dbar)
pressure = gsw.p_from_z(-thetao['lev'],
                        thetao['latitude'].mean().values
                        )
pressure = pressure.broadcast_like(thetao)

(pressure.isel(bnds=0) == pressure.isel(bnds=1)).all()
(pressure.isel(vertices=0) == pressure.isel(vertices=1)).all()

(pressure.isel(bnds=0) - pressure.isel(bnds=1)).max()
(pressure.isel(vertices=0) - pressure.isel(vertices=1)).max()

pressure = pressure.isel(bnds=0, vertices=0)
pressure = pressure.transpose("time", "lev", "j", "i")


# Définition d'un dataset avec les variables nécessaires pour calculer les moyennes spatiales
datasets = {
    "dissic": dissic,
    "thetao": thetao["thetao"],
    "talk" : talk,
    "so" : so["so"],
    "omega" : pyco2sys['saturation_aragonite'],
    "pressure" : pressure
}

#####################
### Mer de Laptev ###
#####################

# Calcul de la moyenne spatiale sur le carré
squares = compute_square_mean( 
    thetao, datasets, 
    lat_point=78, 
    lon_point=125, 
    N=2,
    lev_indices=[0,20,50,100,200]
    ) 

# Stocker les différentes variables dans des objets différents
dissic_gc = squares['dissic']
talk_gc = squares['talk']
thetao_gc = squares['thetao']
so_gc = squares['so']
pressure = squares['pressure']

# Calculer Omega
omega_pyco2sys = omega_from_state(dissic_gc, talk_gc, thetao_gc, so_gc, pressure)
omega_pyco2sys = xr.DataArray(omega_pyco2sys, dims=('time', 'lev'), coords={'time':('time', thetao_gc.time.data), 'lev' :('lev', thetao_gc.lev.data)})

# Calculer les valeurs moyennes
T0, S0, DIC0, Alk0 = thetao_gc.mean().values, so_gc.mean().values, dissic_gc.mean().values, talk_gc.mean().values
Omega0 = omega_from_state(DIC0, Alk0, T0, S0, pressure)

# Calculer des pseudo constantes de dissociation en utilisant ces valeurs moyennes
# For the dDIC (etc), just using some educated guess. A proper way to do it would be to calculate an average dDIC (etc) over the time series
dO_dDIC = (omega_from_state(DIC0+1, Alk0, T0, S0, pressure)-Omega0) / 1 # +1 seems reasonable, I could also use +10
dO_dTAlk = (omega_from_state(DIC0, Alk0+1, T0, S0, pressure)-Omega0) / 1
dO_dT = (omega_from_state(DIC0, Alk0, T0+1, S0, pressure)-Omega0) / 1
dO_dS = (omega_from_state(DIC0, Alk0, T0, S0+1, pressure)-Omega0) / 1

# Calcul des valeurs Delta sur la période mensuelle (différence entre pas de temps successifs)
# DeltaDIC = dissic_gc.diff(dim='time').compute()
# DeltaTAlk = talk_gc.diff(dim='time').compute()
# DeltaT = thetao_gc.diff(dim='time').compute()
# DeltaS = so_gc.diff(dim='time').compute()

# Test avec l'anomalie par rapport à la climatologie
DICclim = dissic_gc.groupby('time.month').mean('time').groupby('lev').mean().sel(month=dissic_gc['time.month'])
Alkclim = talk_gc.groupby('time.month').mean('time').groupby('lev').mean().sel(month=talk_gc['time.month'])
Tclim = thetao_gc.groupby('time.month').mean('time').groupby('lev').mean().sel(month=thetao_gc['time.month'])
Sclim = so_gc.groupby('time.month').mean('time').groupby('lev').mean().sel(month=so_gc['time.month'])

DeltaDIC = dissic_gc - DICclim
DeltaTAlk = talk_gc - Alkclim
DeltaT = thetao_gc - Tclim
DeltaS = so_gc - Sclim

# Aligner les dérivées sur les mêmes temps que les valeurs Delta
dO_dDIC = xr.DataArray(dO_dDIC, dims=('time', 'lev'), coords={'time':('time', thetao_gc.time.data), 'lev' :('lev', thetao_gc.lev.data)})
dO_dTAlk = xr.DataArray(dO_dTAlk, dims=('time', 'lev'), coords={'time':('time', thetao_gc.time.data), 'lev' :('lev', thetao_gc.lev.data)})
dO_dT = xr.DataArray(dO_dT, dims=('time', 'lev'), coords={'time':('time', thetao_gc.time.data), 'lev' :('lev', thetao_gc.lev.data)})
dO_dS = xr.DataArray(dO_dS, dims=('time', 'lev'), coords={'time':('time', thetao_gc.time.data), 'lev' :('lev', thetao_gc.lev.data)})

# Calcul des différentes contributions à DeltaOmega
dO_dDIC_DeltaDIC = dO_dDIC * DeltaDIC
dO_dTAlk_DeltaTAlk = dO_dTAlk * DeltaTAlk
dO_dT_DeltaT = dO_dT * DeltaT
dO_dS_DeltaS = dO_dS * DeltaS

# Faire la somme de tout puis estimer les résidus
DeltaOmega = dO_dDIC_DeltaDIC + dO_dTAlk_DeltaTAlk + dO_dT_DeltaT + dO_dS_DeltaS
# residuals_Omega = omega_pyco2sys.diff(dim='time') - DeltaOmega

Oclim = omega_pyco2sys.groupby('time.month').mean('time').groupby('lev').mean().sel(month=so_gc['time.month'])
Omega_true = omega_pyco2sys - Oclim
residuals_Omega = Omega_true - DeltaOmega

# Mettre tout ces résultats dans un xarray.Dataset
ds_plot = xr.Dataset({
    "dO_dDIC_DeltaDIC": dO_dDIC_DeltaDIC,
    "dO_dTAlk_DeltaTAlk": dO_dTAlk_DeltaTAlk,
    "dO_dT_DeltaT": dO_dT_DeltaT,
    "dO_dS_DeltaS": dO_dS_DeltaS,
    "DeltaOmega": DeltaOmega,
    "residuals_Omega": residuals_Omega
})

# Tracer les séries temporelles    
plot_multivar_timeseries_by_depth(
    ds_plot,
    variables=["DeltaOmega", "residuals_Omega"],
    place_name="Mer de Laptev",
    model_name="CanESM5",
    depths_to_plot=[0,20,50,100,200],
    savepath = "Output/CanESM5/Figures/Decomposition_res_LaptevSea_CanESM5"
)

plot_multivar_timeseries_by_depth(
    ds_plot,
    variables=["dO_dDIC_DeltaDIC", "dO_dTAlk_DeltaTAlk", "dO_dT_DeltaT", "dO_dS_DeltaS"],
    place_name="Mer de Laptev",
    model_name="CanESM5",
    depths_to_plot=[0,20,50,100,200],
    savepath = "Output/CanESM5/Figures/Decomposition_var_LaptevSea_CanESM5"
)

######################
### Mer de Barents ###
######################

# Calcul de la moyenne spatiale sur le carré
squares = compute_square_mean( 
    thetao, datasets, 
    lat_point=72, 
    lon_point=42, 
    N=2,
    lev_indices=[0,20,50,100,200]
    ) 

# Stocker les différentes variables dans des objets différents
dissic_gc = squares['dissic']
talk_gc = squares['talk']
thetao_gc = squares['thetao']
so_gc = squares['so']
pressure = squares['pressure']

# Calculer Omega
omega_pyco2sys = omega_from_state(dissic_gc, talk_gc, thetao_gc, so_gc, pressure)
omega_pyco2sys = xr.DataArray(omega_pyco2sys, dims=('time', 'lev'), coords={'time':('time', thetao_gc.time.data), 'lev' :('lev', thetao_gc.lev.data)})

# Calculer les valeurs moyennes
T0, S0, DIC0, Alk0 = thetao_gc.mean().values, so_gc.mean().values, dissic_gc.mean().values, talk_gc.mean().values
Omega0 = omega_from_state(DIC0, Alk0, T0, S0, pressure)

# Calculer des pseudo constantes de dissociation en utilisant ces valeurs moyennes
# For the dDIC (etc), just using some educated guess. A proper way to do it would be to calculate an average dDIC (etc) over the time series
dO_dDIC = (omega_from_state(DIC0+1, Alk0, T0, S0, pressure)-Omega0) / 1 # +1 seems reasonable, I could also use +10
dO_dTAlk = (omega_from_state(DIC0, Alk0+1, T0, S0, pressure)-Omega0) / 1
dO_dT = (omega_from_state(DIC0, Alk0, T0+1, S0, pressure)-Omega0) / 1
dO_dS = (omega_from_state(DIC0, Alk0, T0, S0+1, pressure)-Omega0) / 1

# Calcul des valeurs Delta sur la période mensuelle (différence entre pas de temps successifs)
# DeltaDIC = dissic_gc.diff(dim='time').compute()
# DeltaTAlk = talk_gc.diff(dim='time').compute()
# DeltaT = thetao_gc.diff(dim='time').compute()
# DeltaS = so_gc.diff(dim='time').compute()

# Test avec l'anomalie par rapport à la climatologie
DICclim = dissic_gc.groupby('time.month').mean('time').groupby('lev').mean().sel(month=dissic_gc['time.month'])
Alkclim = talk_gc.groupby('time.month').mean('time').groupby('lev').mean().sel(month=talk_gc['time.month'])
Tclim = thetao_gc.groupby('time.month').mean('time').groupby('lev').mean().sel(month=thetao_gc['time.month'])
Sclim = so_gc.groupby('time.month').mean('time').groupby('lev').mean().sel(month=so_gc['time.month'])

DeltaDIC = dissic_gc - DICclim
DeltaTAlk = talk_gc - Alkclim
DeltaT = thetao_gc - Tclim
DeltaS = so_gc - Sclim

# Aligner les dérivées sur les mêmes temps que les valeurs Delta
dO_dDIC = xr.DataArray(dO_dDIC, dims=('time', 'lev'), coords={'time':('time', thetao_gc.time.data), 'lev' :('lev', thetao_gc.lev.data)})
dO_dTAlk = xr.DataArray(dO_dTAlk, dims=('time', 'lev'), coords={'time':('time', thetao_gc.time.data), 'lev' :('lev', thetao_gc.lev.data)})
dO_dT = xr.DataArray(dO_dT, dims=('time', 'lev'), coords={'time':('time', thetao_gc.time.data), 'lev' :('lev', thetao_gc.lev.data)})
dO_dS = xr.DataArray(dO_dS, dims=('time', 'lev'), coords={'time':('time', thetao_gc.time.data), 'lev' :('lev', thetao_gc.lev.data)})

# Calcul des différentes contributions à DeltaOmega
dO_dDIC_DeltaDIC = dO_dDIC * DeltaDIC
dO_dTAlk_DeltaTAlk = dO_dTAlk * DeltaTAlk
dO_dT_DeltaT = dO_dT * DeltaT
dO_dS_DeltaS = dO_dS * DeltaS

# Faire la somme de tout puis estimer les résidus
DeltaOmega = dO_dDIC_DeltaDIC + dO_dTAlk_DeltaTAlk + dO_dT_DeltaT + dO_dS_DeltaS
# residuals_Omega = omega_pyco2sys.diff(dim='time') - DeltaOmega

Oclim = omega_pyco2sys.groupby('time.month').mean('time').groupby('lev').mean().sel(month=so_gc['time.month'])
Omega_true = omega_pyco2sys - Oclim
residuals_Omega = Omega_true - DeltaOmega

# Mettre tout ces résultats dans un xarray.Dataset
ds_plot = xr.Dataset({
    "dO_dDIC_DeltaDIC": dO_dDIC_DeltaDIC,
    "dO_dTAlk_DeltaTAlk": dO_dTAlk_DeltaTAlk,
    "dO_dT_DeltaT": dO_dT_DeltaT,
    "dO_dS_DeltaS": dO_dS_DeltaS,
    "DeltaOmega": DeltaOmega,
    "residuals_Omega": residuals_Omega
})

# Tracer les séries temporelles    
plot_multivar_timeseries_by_depth(
    ds_plot,
    variables=["DeltaOmega", "residuals_Omega"],
    place_name="Mer de Barents",
    model_name="CanESM5",
    depths_to_plot=[0,20,50,100,200],
    savepath = "Output/CanESM5/Figures/Decomposition_res_BarentsSea_CanESM5"
)

plot_multivar_timeseries_by_depth(
    ds_plot,
    variables=["dO_dDIC_DeltaDIC", "dO_dTAlk_DeltaTAlk", "dO_dT_DeltaT", "dO_dS_DeltaS"],
    place_name="Mer de Barents",
    model_name="CanESM5",
    depths_to_plot=[0,20,50,100,200],
    savepath = "Output/CanESM5/Figures/Decomposition_var_BarentsSea_CanESM5"
)

#######################
### Détroit de Fram ###
#######################

# Calcul de la moyenne spatiale sur le carré
squares = compute_square_mean( 
    thetao, datasets, 
    lat_point=79, 
    lon_point=349, 
    N=2,
    lev_indices=[0,20,50,100,200]
    ) 

# Stocker les différentes variables dans des objets différents
dissic_gc = squares['dissic']
talk_gc = squares['talk']
thetao_gc = squares['thetao']
so_gc = squares['so']
pressure = squares['pressure']

# Calculer Omega
omega_pyco2sys = omega_from_state(dissic_gc, talk_gc, thetao_gc, so_gc, pressure)
omega_pyco2sys = xr.DataArray(omega_pyco2sys, dims=('time', 'lev'), coords={'time':('time', thetao_gc.time.data), 'lev' :('lev', thetao_gc.lev.data)})

# Calculer les valeurs moyennes
T0, S0, DIC0, Alk0 = thetao_gc.mean().values, so_gc.mean().values, dissic_gc.mean().values, talk_gc.mean().values
Omega0 = omega_from_state(DIC0, Alk0, T0, S0, pressure)

# Calculer des pseudo constantes de dissociation en utilisant ces valeurs moyennes
# For the dDIC (etc), just using some educated guess. A proper way to do it would be to calculate an average dDIC (etc) over the time series
dO_dDIC = (omega_from_state(DIC0+1, Alk0, T0, S0, pressure)-Omega0) / 1 # +1 seems reasonable, I could also use +10
dO_dTAlk = (omega_from_state(DIC0, Alk0+1, T0, S0, pressure)-Omega0) / 1
dO_dT = (omega_from_state(DIC0, Alk0, T0+1, S0, pressure)-Omega0) / 1
dO_dS = (omega_from_state(DIC0, Alk0, T0, S0+1, pressure)-Omega0) / 1

# Calcul des valeurs Delta sur la période mensuelle (différence entre pas de temps successifs)
# DeltaDIC = dissic_gc.diff(dim='time').compute()
# DeltaTAlk = talk_gc.diff(dim='time').compute()
# DeltaT = thetao_gc.diff(dim='time').compute()
# DeltaS = so_gc.diff(dim='time').compute()

# Test avec l'anomalie par rapport à la climatologie
DICclim = dissic_gc.groupby('time.month').mean('time').groupby('lev').mean().sel(month=dissic_gc['time.month'])
Alkclim = talk_gc.groupby('time.month').mean('time').groupby('lev').mean().sel(month=talk_gc['time.month'])
Tclim = thetao_gc.groupby('time.month').mean('time').groupby('lev').mean().sel(month=thetao_gc['time.month'])
Sclim = so_gc.groupby('time.month').mean('time').groupby('lev').mean().sel(month=so_gc['time.month'])

DeltaDIC = dissic_gc - DICclim
DeltaTAlk = talk_gc - Alkclim
DeltaT = thetao_gc - Tclim
DeltaS = so_gc - Sclim

# Aligner les dérivées sur les mêmes temps que les valeurs Delta
dO_dDIC = xr.DataArray(dO_dDIC, dims=('time', 'lev'), coords={'time':('time', thetao_gc.time.data), 'lev' :('lev', thetao_gc.lev.data)})
dO_dTAlk = xr.DataArray(dO_dTAlk, dims=('time', 'lev'), coords={'time':('time', thetao_gc.time.data), 'lev' :('lev', thetao_gc.lev.data)})
dO_dT = xr.DataArray(dO_dT, dims=('time', 'lev'), coords={'time':('time', thetao_gc.time.data), 'lev' :('lev', thetao_gc.lev.data)})
dO_dS = xr.DataArray(dO_dS, dims=('time', 'lev'), coords={'time':('time', thetao_gc.time.data), 'lev' :('lev', thetao_gc.lev.data)})

# Calcul des différentes contributions à DeltaOmega
dO_dDIC_DeltaDIC = dO_dDIC * DeltaDIC
dO_dTAlk_DeltaTAlk = dO_dTAlk * DeltaTAlk
dO_dT_DeltaT = dO_dT * DeltaT
dO_dS_DeltaS = dO_dS * DeltaS

# Faire la somme de tout puis estimer les résidus
DeltaOmega = dO_dDIC_DeltaDIC + dO_dTAlk_DeltaTAlk + dO_dT_DeltaT + dO_dS_DeltaS
# residuals_Omega = omega_pyco2sys.diff(dim='time') - DeltaOmega

Oclim = omega_pyco2sys.groupby('time.month').mean('time').groupby('lev').mean().sel(month=so_gc['time.month'])
Omega_true = omega_pyco2sys - Oclim
residuals_Omega = Omega_true - DeltaOmega

# Mettre tout ces résultats dans un xarray.Dataset
ds_plot = xr.Dataset({
    "dO_dDIC_DeltaDIC": dO_dDIC_DeltaDIC,
    "dO_dTAlk_DeltaTAlk": dO_dTAlk_DeltaTAlk,
    "dO_dT_DeltaT": dO_dT_DeltaT,
    "dO_dS_DeltaS": dO_dS_DeltaS,
    "DeltaOmega": DeltaOmega,
    "residuals_Omega": residuals_Omega
})

# Tracer les séries temporelles    
plot_multivar_timeseries_by_depth(
    ds_plot,
    variables=["DeltaOmega", "residuals_Omega"],
    place_name="Détroit de Fram",
    model_name="CanESM5",
    depths_to_plot=[0,20,50,100,200],
    savepath = "Output/CanESM5/Figures/Decomposition_res_FramStrait_CanESM5"
)

plot_multivar_timeseries_by_depth(
    ds_plot,
    variables=["dO_dDIC_DeltaDIC", "dO_dTAlk_DeltaTAlk", "dO_dT_DeltaT", "dO_dS_DeltaS"],
    place_name="Détroit de Fram",
    model_name="CanESM5",
    depths_to_plot=[0,20,50,100,200],
    savepath = "Output/CanESM5/Figures/Decomposition_var_FramStrait_CanESM5"
)