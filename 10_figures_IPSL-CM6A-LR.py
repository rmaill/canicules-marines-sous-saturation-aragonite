# -*- coding: utf-8 -*-
"""
Created on Mon Apr 20 15:14:14 2026

@author: Roseline
"""
# ============================================================================= 
# Charger les packages
# =============================================================================
import xarray as xr
import numpy as np
import matplotlib.pyplot as plt
import cartopy.crs as ccrs
import cartopy.feature as cfeature
import matplotlib.colors as mcolors
import matplotlib.path as pa

# ============================================================================= 
# Fonction pour tracer les cartes
# =============================================================================
def plot_polar_map(ax, data, lon, lat, title, cmap, vmin=None, vmax=None):
    
    # Projection et extent
    ax.set_extent([-180, 180, 65, 90], crs=ccrs.PlateCarree())

    # Cercle polaire
    theta = np.linspace(0, 2*np.pi, 100)
    center, radius = [0.5, 0.5], 0.5
    verts = np.vstack([np.sin(theta), np.cos(theta)]).T
    circle = pa.Path(verts * radius + center)
    ax.set_boundary(circle, transform=ax.transAxes)

    # Features
    ax.add_feature(cfeature.LAND, zorder=10, facecolor='lightgrey')
    ax.add_feature(cfeature.COASTLINE, zorder=10, linewidth=0.5)
    ax.add_feature(cfeature.BORDERS, zorder=10, linewidth=0.5)

    # Plot
    pcm = ax.pcolormesh(
        lon, lat, data[:-1,:-1],
        transform=ccrs.PlateCarree(),
        cmap=cmap,
        shading='auto',
        vmin=vmin,
        vmax=vmax
    )

    ax.set_title(title)

    return pcm

# ============================================================================= 
# Climatologies
# =============================================================================
# --- Charger les données ---
dissic = xr.open_mfdataset("Input/IPSL_CM6A_LR/bgc/dissic_Omon_IPSL-CM6A-LR_historical_r1i1p1f1_gn_1979-2015_50N_zip.nc")

talk = xr.open_mfdataset("Input/IPSL_CM6A_LR/bgc/talk_Omon_IPSL-CM6A-LR_historical_r1i1p1f1_gn_1979-2015_50N_zip.nc")

# --- Conversion de dissic et talk de mol/m3 en micromol/kg ---
rho = 1025  # densité moyenne de l’eau de mer (kg/m³)
talk = talk["talk"] * (1e6 / rho)
dissic = dissic["dissic"] * (1e6 / rho)

so = xr.open_mfdataset("Input/IPSL_CM6A_LR/phys/so_Omon_IPSL-CM6A-LR_historical_r1i1p1f1_gn_197901-201412_50N_zip.nc")

thetao = xr.open_mfdataset("Input/IPSL_CM6A_LR/phys/thetao_Omon_IPSL-CM6A-LR_historical_r1i1p1f1_gn_1979-2015_50N_zip.nc")

pyco2 = xr.open_mfdataset("Output/IPSL/pyco2sys_output_IPSL_1979-2014.nc")

# Cas classique IPSL : y/x + j/i -> on garde j/i
rename_dict = {}
    
if "y" in pyco2.dims and "j" not in pyco2.dims:
    rename_dict["y"] = "j"
if "x" in pyco2.dims and "i" not in pyco2.dims:
    rename_dict["x"] = "i"
    
pyco2 = pyco2.rename(rename_dict)
    
# Si y/x ET j/i coexistent → supprimer y/x
for dim in ["y", "x"]:
    if dim in pyco2.dims and dim not in ["j", "i"]:
        pyco2 = pyco2.drop_dims(dim)

pH = pyco2['pH_total']
pH = pH.rename({"lev": "olevel","j": "y","i": "x"})
pCO2 = pyco2['pCO2']
pCO2 = pCO2.rename({"lev": "olevel","j": "y","i": "x"})
SA = pyco2['saturation_aragonite']
SA = SA.rename({"lev": "olevel","j": "y","i": "x"})

ice = xr.open_mfdataset("Input/IPSL_CM6A_LR/phys/siconc_SImon_IPSL-CM6A-LR_historical_r1i1p1f1_gn_197901-201412.nc")

# Masque à 65°N
lon = dissic['nav_lon']
lat = dissic['nav_lat']
mask = lat >= 65

dissic = dissic.where(mask)
talk = talk.where(mask)
so = so.where(mask)
thetao = thetao.where(mask)
pH = pH.where(mask)
pCO2 = pCO2.where(mask)
SA = SA.where(mask)
ice = ice.where(mask)

# --- Calcul du Sea Ice Extent (sie) ---
# Binary mask for ice concentration >= 15%
ice_mask = xr.where(ice.siconc >= 15, 1, 0)

# Multiply by cell area and sum
sie = (ice_mask * ice.area).sum(dim=['y','x']) / 1e12  # millions de km²

# --- CLIMATOLOGIE TROIS PERIODES ---

import string

# Dictionnaire des variables
variables = {
    "thetao": thetao["thetao"],
    "so": so["so"],
    "sie": sie,
    "dissic": dissic,
    "talk": talk,
    "Omega": SA,
    "pH": pH,
    "pCO2": pCO2
}

# Labels pour les axes Y
ylabels = {
    "thetao": "Température (°C)",
    "so": "Salinité (psu)",
    "sie": "SIE (millions de km²)",
    "dissic": "DIC (μmol/kg)",
    "talk": "Alcalinité (μmol/kg)",
    "Omega": "Ω",
    "pH": "pH",
    "pCO2": "pCO2 (μatm)"
}

# Mois
months = np.arange(1, 13)

month_labels = ["Jan", "Feb", "Mar", "Apr", "May", "Jun",
                "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]

# PÉRIODES À COMPARER
periods = {
    "1979-2014": ("1979-01-01", "2014-12-31"),
    "1979-1983": ("1979-01-01", "1983-12-31"),
    "2010-2014": ("2010-01-01", "2014-12-31")
}

colors = {
    "1979-2014": "red",
    "1979-1983": "forestgreen",
    "2010-2014": "dodgerblue"
}

# Épaisseur des lignes
linewidths = {
    "1979-2014": 3,   # plus épaisse
    "1979-1983": 2,
    "2010-2014": 2
}

# Choix des profondeurs
depths_to_plot = [0, 10, 20]

# FIGURE
fig, axes = plt.subplots(4, 2, figsize=(14, 14))
axes = axes.flatten()

stats = {}

# Lettres pour les sous-figures
letters = list(string.ascii_lowercase)

for i, (var_name, data) in enumerate(variables.items()):
    
    ax = axes[i]
    
    for label, (start, end) in periods.items():
        
        data_sel = data.sel(time=slice(start, end))
        
        if isinstance(data_sel, xr.Dataset):
            data_sel = data_sel[var_name]
        
        if "olevel" in data_sel.dims:
            data_depth = data_sel.sel(olevel=depths_to_plot, method="nearest").mean(dim="olevel")
            data_mean = data_depth.mean(dim=[d for d in data_depth.dims if d != "time"])
        else:
            data_mean = data_sel.mean(dim=[d for d in data_sel.dims if d != "time"])
        
        clim = data_mean.groupby("time.month").mean()
        
        # Valeurs min et max des climatologies
        clim_min = float(clim.min())
        clim_max = float(clim.max())
        
        stats[(var_name, label)] = {
            "min": clim_min,
            "max": clim_max
        }
        
        # TRACE DES COURBES (sans points)
        ax.plot(
            months,
            clim,
            linewidth=linewidths[label],
            label=label,
            color=colors[label]
        )

    # ---- FORMATAGE ----

    # Labels Y
    ax.set_ylabel(ylabels[var_name], fontsize=14)

    # Grille
    ax.grid(True)

    # Ajouter lettre du sous-plot
    ax.text(
        0.02, 0.93,
        f"{letters[i]}.",
        transform=ax.transAxes,
        fontsize=14,
        fontweight="bold"
    )

    # Afficher les mois uniquement pour les 2 derniers sous-plots
    if i < len(axes) - 2:
        ax.set_xticklabels([])
    else:
        ax.set_xticks(months)
        ax.set_xticklabels(month_labels,
                           rotation=45,
                           fontsize=12)

# LÉGENDE GLOBALE
handles, labels = axes[0].get_legend_handles_labels()

fig.legend(
    handles,
    labels,
    loc="upper right",
    fontsize=13,
    ncol=3,
    frameon=False
)

# Ajustement layout
plt.tight_layout(rect=[0, 0, 1, 0.95])

# SAUVEGARDE HAUTE QUALITÉ
plt.savefig(
    "Output/IPSL/Figures/Clim_comparaison_IPSL_HD.png",
    dpi=400,
    bbox_inches="tight"
)

plt.show()

# --- Tableau propre ---
import pandas as pd
for (var, period), values in stats.items():
    print(f"{var} | {period} → min = {values['min']:.2f}, max = {values['max']:.2f}")

df_stats = pd.DataFrame.from_dict(stats, orient="index")
df_stats.index = pd.MultiIndex.from_tuples(df_stats.index, names=["Variable", "Période"])

# ============================================================================= 
# Canicules marines 
# =============================================================================
# --- Charger les données ---
mhw_metrics = xr.open_mfdataset("Output/IPSL/MHWtoolbox_mhw_metrics_output_IPSL_1979-2014.nc")
mhw_metrics = mhw_metrics.rename({"y":"j", "x":"i"})

# --- Compte du nombre d'occurrence ---
ev = mhw_metrics['date_peak']
occ_mask = ev.notnull()
occ_count = occ_mask.sum(dim='event').astype(int)

# --- Moyennes ---
int_mean = mhw_metrics['intensity_mean'].mean(dim='event')
int_max  = mhw_metrics['intensity_max'].mean(dim='event')
dur_mean = mhw_metrics['duration'].mean(dim='event')

# --- Coordonnées ---
lon = occ_count['lon']
lat = occ_count['lat']

# --- Masque Arctique ---
mask = lat >= 65

occ_count = occ_count.where(mask)
int_mean = int_mean.where(mask)
int_max = int_max.where(mask)
dur_mean = dur_mean.where(mask)

# --- Figure 2x2 ---
fig, axes = plt.subplots(
    2, 2,
    figsize=(8, 8),
    subplot_kw={'projection': ccrs.NorthPolarStereo()},
    constrained_layout=True
)

# --- a ---
pcm1 = plot_polar_map(axes[0, 0], occ_count, lon, lat, "", 'cividis')

# --- b ---
pcm2 = plot_polar_map(axes[0, 1], dur_mean, lon, lat, "", 'cividis')

# --- c ---
pcm3 = plot_polar_map(axes[1, 0], int_mean, lon, lat, "", 'hot_r')

# --- d ---
pcm4 = plot_polar_map(axes[1, 1], int_max, lon, lat, "", 'hot_r')

# --- Lettres des sous-figures ---
letters = ['a.', 'b.', 'c.', 'd.']

for ax, letter in zip(axes.flat, letters):

    ax.text(
        0.03, 0.95,
        letter,
        transform=ax.transAxes,
        fontsize=14,
        fontweight='bold',
        va='top',
        ha='left'
    )

# --- Colorbar ---
cbar1 = fig.colorbar(pcm1, ax=axes[0, 0], orientation='vertical', shrink=0.8)
cbar1.set_label("Nombre d'occurrence", fontsize=12)
cbar1.ax.tick_params(labelsize=10)

cbar2 = fig.colorbar(pcm2, ax=axes[0, 1], orientation='vertical', shrink=0.8)
cbar2.set_label('Nombre de jours', fontsize=12)
cbar2.ax.tick_params(labelsize=10)

cbar3 = fig.colorbar(pcm3, ax=axes[1, 0], orientation='vertical', shrink=0.8)
cbar3.set_label('Anomalie de température (°C)', fontsize=12)
cbar3.ax.tick_params(labelsize=10)

cbar4 = fig.colorbar(pcm3, ax=axes[1, 1], orientation='vertical', shrink=0.8)
cbar4.set_label('Anomalie de température (°C)', fontsize=12)
cbar4.ax.tick_params(labelsize=10)

# --- Sauvegarde ---
plt.savefig("Output/IPSL/Figures/MHW_2x2_HD_other_colors.png", dpi=400, bbox_inches="tight")
plt.show()

# # Diagnostic
# ds = {
#     "duration": mhw_metrics["duration"].where(mask),
#     "intensity_cumul": mhw_metrics["intensity_cumul"].where(mask),
#     "intensity_mean": mhw_metrics["intensity_mean"].where(mask),
#     "intensity_max": mhw_metrics["intensity_max"].where(mask),
#     "occ_count": occ_count.where(mask)
# }

# for var, data in ds.items():
#     data = data.values  # extract numpy array

#     print(f"\nVariable : {var}")
#     print("NaN :", np.isnan(data).sum())
#     print("Min :", np.nanmin(data))
#     print("Max :", np.nanmax(data))
#     print("Mean :", np.nanmean(data))

# ============================================================================= 
# Co-occurence
# =============================================================================

# --- Charger les données ---
stats_mhw_int = xr.open_mfdataset("Output/IPSL/stats_mhw_int_vs_arag.nc")
stats_mhw_dur = xr.open_mfdataset("Output/IPSL/stats_mhw_dur_vs_arag.nc")
stats_temp = xr.open_mfdataset("Output/IPSL/stats_temp_vs_arag_monthly.nc")

# --- Variables ---
mhw_int_r = stats_mhw_int.mhw_int_vs_arag_r
mhw_int_pcorr = stats_mhw_int.mhw_int_vs_arag_p_corr
mhw_int_slope = stats_mhw_int.mhw_int_vs_arag_slope
mhw_int_preg = stats_mhw_int.mhw_int_vs_arag_p_reg

mhw_dur_r = stats_mhw_dur.mhw_dur_vs_arag_r
mhw_dur_pcorr = stats_mhw_dur.mhw_dur_vs_arag_p_corr
mhw_dur_slope = stats_mhw_dur.mhw_dur_vs_arag_slope
mhw_dur_preg = stats_mhw_dur.mhw_dur_vs_arag_p_reg

temp_r = stats_temp.temp_vs_arag_monthly_r.isel(lev=0)
temp_pcorr = stats_temp.temp_vs_arag_monthly_p_corr.isel(lev=0)
temp_slope = stats_temp.temp_vs_arag_monthly_slope.isel(lev=0)
temp_preg = stats_temp.temp_vs_arag_monthly_p_reg.isel(lev=0)

# --- Coordonnées ---
lat = mhw_int_r['lat']
lon = mhw_int_r['lon']

# --- Masque Arctique ---
mask = lat >= 65

mhw_int_r = mhw_int_r.where(mask)
mhw_int_pcorr = mhw_int_pcorr.where(mask)
mhw_int_slope = mhw_int_slope.where(mask)
mhw_int_preg = mhw_int_preg.where(mask)

mhw_dur_r = mhw_dur_r.where(mask)
mhw_dur_pcorr = mhw_dur_pcorr.where(mask)
mhw_dur_slope = mhw_dur_slope.where(mask)
mhw_dur_preg = mhw_dur_preg.where(mask)

temp_r = temp_r.where(mask)
temp_pcorr = temp_pcorr.where(mask)
temp_slope = temp_slope.where(mask)
temp_preg = temp_preg.where(mask)

# --- Figure 2x3 ---
fig, axes = plt.subplots(
    2, 3,
    figsize=(12, 8),
    subplot_kw={'projection': ccrs.NorthPolarStereo()},
    constrained_layout=True
)

# LIGNE 1 : CORRELATIONS

pcm1 = plot_polar_map(
    axes[0, 0], mhw_int_r, lon, lat,
    "",
    'coolwarm', vmin=-1, vmax=1
)
# masque significatif
sig = (mhw_int_pcorr < 0.05).values
# coordonnées
lon_vals = mhw_int_pcorr['lon'].values
lat_vals = mhw_int_pcorr['lat'].values
lon2d, lat2d = lon_vals, lat_vals
# scatter uniquement points significatifs
axes[0, 0].scatter(lon2d[sig], lat2d[sig], transform=ccrs.PlateCarree(), s=0.1, c='black')

pcm2 = plot_polar_map(
    axes[0, 1], mhw_dur_r, lon, lat,
    "",
    'coolwarm', vmin=-1, vmax=1
)
# masque significatif
sig = (mhw_dur_pcorr < 0.05).values
# coordonnées
lon_vals = mhw_dur_pcorr['lon'].values
lat_vals = mhw_dur_pcorr['lat'].values
lon2d, lat2d = lon_vals, lat_vals
# scatter uniquement points significatifs
axes[0, 1].scatter(lon2d[sig], lat2d[sig], transform=ccrs.PlateCarree(), s=0.1, c='black')

pcm3 = plot_polar_map(
    axes[0, 2], temp_r, lon, lat,
    "",
    'coolwarm', vmin=-1, vmax=1
)
# masque significatif
sig = (temp_pcorr < 0.05).values
# coordonnées
lon_vals = temp_pcorr['lon'].values
lat_vals = temp_pcorr['lat'].values
lon2d, lat2d = lon_vals, lat_vals
# scatter uniquement points significatifs
axes[0, 2].scatter(lon2d[sig], lat2d[sig], transform=ccrs.PlateCarree(), s=0.1, c='black')

# LIGNE 2 : REGRESSIONS

pcm4 = plot_polar_map(
    axes[1, 0], mhw_int_slope, lon, lat,
    "",
    'coolwarm', vmin=-0.5, vmax=0.5
)
# masque significatif
sig = (mhw_int_preg < 0.05).values
# coordonnées
lon_vals = mhw_int_preg['lon'].values
lat_vals = mhw_int_preg['lat'].values
lon2d, lat2d = lon_vals, lat_vals
# scatter uniquement points significatifs
axes[1, 0].scatter(lon2d[sig], lat2d[sig], transform=ccrs.PlateCarree(), s=0.1, c='black')

pcm5 = plot_polar_map(
    axes[1, 1], mhw_dur_slope, lon, lat,
    "",
    'coolwarm', vmin=-0.5, vmax=0.5
)
# masque significatif
sig = (mhw_dur_preg < 0.05).values
# coordonnées
lon_vals = mhw_dur_preg['lon'].values
lat_vals = mhw_dur_preg['lat'].values
lon2d, lat2d = lon_vals, lat_vals
# scatter uniquement points significatifs
axes[1, 1].scatter(lon2d[sig], lat2d[sig], transform=ccrs.PlateCarree(), s=0.1, c='black')

pcm6 = plot_polar_map(
    axes[1, 2], temp_slope, lon, lat,
    "",
    'coolwarm', vmin=-0.5, vmax=0.5
)
# masque significatif
sig = (temp_preg < 0.05).values
# coordonnées
lon_vals = temp_preg['lon'].values
lat_vals = temp_preg['lat'].values
lon2d, lat2d = lon_vals, lat_vals
# scatter uniquement points significatifs
axes[1, 2].scatter(lon2d[sig], lat2d[sig], transform=ccrs.PlateCarree(), s=0.1, c='black')

# --- Lettres des sous-figures ---
letters = ['a.', 'b.', 'c.', 'd.', 'e.', 'f.']

for ax, letter in zip(axes.flat, letters):

    ax.text(
        0.03, 0.95,
        letter,
        transform=ax.transAxes,
        fontsize=14,
        fontweight='bold',
        va='top',
        ha='left'
    )
    
# =========================
# COLORBARS (une par ligne)
# =========================
cbar1 = fig.colorbar(pcm1, ax=axes[0, :], orientation='vertical', shrink=0.8)
cbar1.set_label('Coefficient de corrélation', fontsize=12)
cbar1.ax.tick_params(labelsize=10)

cbar2 = fig.colorbar(pcm4, ax=axes[1, :], orientation='vertical', shrink=0.8)
cbar2.set_label('Pente de la régression', fontsize=12)
cbar2.ax.tick_params(labelsize=10)

# --- Sauvegarde ---
plt.savefig("Output/IPSL/Figures/Stats_2x3_HD.png", dpi=400, bbox_inches="tight")
plt.show()

# # Diagnostic
# ds = stats_mhw_dur

# for var in ds.data_vars:
#     data = ds[var].values

#     print(f"\nVariable : {var}")
#     print("NaN :", np.isnan(data).sum())
#     print("Min :", np.nanmin(data))
#     print("Max :", np.nanmax(data))
#     print("Mean :", np.nanmean(data))

# ============================================================================= 
# Glace de mer
# =============================================================================

periods = {
    "1979-2014": ("1979-01-01", "2014-12-31"),
    "1979-1983": ("1979-01-01", "1983-12-31"),
    "2010-2014": ("2010-01-01", "2014-12-31")
}

# Calcul des climatologies UNE SEULE FOIS
sic_clim = {}

for label, (start, end) in periods.items():

    sic_clim[label] = (
        ice.siconc
        .sel(time=slice(start, end))
        .groupby("time.month")
        .mean("time")
    )

# Contours
def contour_pole(ax, da, lon_name="nav_lon", lat_name="nav_lat",
                 transform=ccrs.PlateCarree(), **kwarg_cont):
    
    lon = da[lon_name].values % 360
    lat = da[lat_name].values
    
    cc = ax.contour(lon, lat, da.values, transform=transform, **kwarg_cont)
    
    # On récupère les LineCollections ajoutées par ce contour
    n_levels = len(cc.levels)
    line_collections = ax.collections[-n_levels:]
    
    for collection in line_collections:
        new_paths = []
        for path in collection.get_paths():
            verts = path.vertices
            
            diffs = np.sqrt(np.diff(verts[:, 0])**2 + np.diff(verts[:, 1])**2)
            threshold = np.percentile(diffs, 95) * 5
            
            breaks = np.where(diffs > threshold)[0] + 1
            
            if len(breaks) == 0:
                new_paths.append(path)
            else:
                segments = np.split(verts, breaks)
                for seg in segments:
                    if len(seg) > 1:
                        new_paths.append(pa.Path(seg))
        
        collection.set_paths(new_paths)
    
    return cc

# Paramètres
months = [3, 9]
month_names = ["March", "September"]

colors = {
    "1979-2014": "red",
    "1979-1983": "lawngreen",
    "2010-2014": "cyan"
}

linestyles = {
    "1979-2014": "-",
    "1979-1983": "--",
    "2010-2014": "--"
}

lon = ice["nav_lon"]
lat = ice["nav_lat"]

# FIGURE
fig, axes = plt.subplots(
    1, 2,
    figsize=(12, 6),
    subplot_kw={"projection": ccrs.NorthPolarStereo()},
    constrained_layout=True
)

# Boucle sur les mois
for ax, month, month_name, letter in zip(
    axes,
    months,
    month_names,
    ["a.", "b."]
):

    # Projection
    ax.set_extent([-180, 180, 65, 90], crs=ccrs.PlateCarree())

    theta = np.linspace(0, 2*np.pi, 200)

    circle = pa.Path(
        np.vstack([
            np.sin(theta),
            np.cos(theta)
        ]).T * 0.5 + 0.5
    )

    ax.set_boundary(circle, transform=ax.transAxes)

    # Features
    ax.add_feature(cfeature.LAND, facecolor="lightgrey", zorder=10)
    ax.coastlines(linewidth=0.5)

    # SIC climatologie 1979-2014
    sic_ref = sic_clim["1979-2014"].sel(month=month)

    pcm = ax.pcolormesh(
        lon,
        lat,
        sic_ref,
        transform=ccrs.PlateCarree(),
        cmap="Blues_r",
        shading="auto",
        vmin=0,
        vmax=100,
        rasterized=True
    )

    # Contours SIE
    for label in periods.keys():

        contour_pole(
            ax,
            sic_clim[label].sel(month=month),
            levels=[15],
            colors=colors[label],
            linestyles=linestyles[label],
            linewidths=1.5
        )

    # Lettre sous-figure
    ax.text(
        0.03,
        0.97,
        letter,
        transform=ax.transAxes,
        fontsize=14,
        fontweight="bold",
        va='top',
        ha='left'
    )

cbar = fig.colorbar(pcm, ax=axes, shrink=0.8, orientation="vertical", pad=0.05)
cbar.set_label("SIC (%)", fontsize=12)
cbar.ax.tick_params(labelsize=10)

from matplotlib.lines import Line2D

legend_lines = [
    Line2D([0], [0], color="red", lw=2, linestyle="-", label="1979–2014"),

    Line2D([0], [0], color="lawngreen", lw=2, linestyle="--", label="1979–1983"),

    Line2D([0], [0], color="cyan", lw=2, linestyle="--", label="2010–2014")
]

fig.legend(handles=legend_lines, loc="lower center", ncol=3, frameon=False, fontsize=12, bbox_to_anchor=(0.5, -0.02))

plt.savefig("Output/IPSL/Figures/SeaIce_Mar_Sep_IPSL_HD.png", dpi=400, bbox_inches="tight")
plt.show()

# ============================================================================= 
# Saturation en aragonite 
# =============================================================================
# --- Charger les données
path_pyco2 = 'Output/IPSL/pyco2sys_output_IPSL_1979-2014.nc'
pyco2 = xr.open_mfdataset(path_pyco2, combine='by_coords')

SA = pyco2['saturation_aragonite']

# --- Nouvelle fonction pour tracer la carte ---
def plot_polar_map(ax, data, lon, lat, title, cmap, norm=None):
    
    # Projection et extent
    ax.set_extent([-180, 180, 65, 90], crs=ccrs.PlateCarree())

    # Cercle polaire
    theta = np.linspace(0, 2*np.pi, 100)
    center, radius = [0.5, 0.5], 0.5
    verts = np.vstack([np.sin(theta), np.cos(theta)]).T
    circle = pa.Path(verts * radius + center)
    ax.set_boundary(circle, transform=ax.transAxes)

    # Features
    ax.add_feature(cfeature.LAND, zorder=10, facecolor='lightgrey')
    ax.add_feature(cfeature.COASTLINE, zorder=10, linewidth=0.5)
    ax.add_feature(cfeature.BORDERS, zorder=10, linewidth=0.5)

    # Plot
    pcm = ax.pcolormesh(
        lon, lat, data,
        transform=ccrs.PlateCarree(),
        cmap=cmap,
        shading='auto',
        norm=norm
    )

    ax.set_title(title)

    return pcm

# --- Carte de la saturation en aragonite (moyenne temps) sur plusieurs profondeurs ---
# Profondeurs à tracer
depths_to_plot = [0, 10, 20, 50, 100, 200]

# Coordonnées
lon = pyco2["longitude"]
lat = pyco2["latitude"]

# --- Moyenne temporelle (1979-2014) ---
SA_mean = SA.mean(dim='time')

# Bornes communes
vmin = float(SA_mean.min())
vmax = float(SA_mean.max())

# Création de la figure
fig, axes = plt.subplots(
    2, 3,
    figsize=(12, 8),
    subplot_kw={'projection': ccrs.NorthPolarStereo()},
    constrained_layout=True
)
axes = axes.flatten()

# Boucle sur la profondeur
for i, depth in enumerate(depths_to_plot):
    ax = axes[i]

    data = SA_mean.sel(lev=depth, method='nearest')
    
    norm = mcolors.TwoSlopeNorm(
        vmin=0,
        vcenter=1,
        vmax=2.25
    )

    pcm = plot_polar_map(
        ax,
        data,
        lon,
        lat,
        title=f"{depth} m",
        cmap="RdGy",
        norm=norm
    )
    
# Colorbar commune
cbar = fig.colorbar(
    pcm,
    ax=axes[:len(depths_to_plot)],
    orientation='horizontal',
    fraction=0.05,
    pad=0.05, 
    shrink=0.8
)
cbar.ax.tick_params(labelsize=10)
cbar.set_label("Ω", fontsize=12)

# Titre et export
fig.suptitle("Saturation en aragonite (moyenne 1979–2014) (IPSL-CM6A-LR)", fontsize=16)
plt.savefig("Output/IPSL/Figures/SA_profondeurs_HD.png", dpi=400, bbox_inches="tight")
plt.show()