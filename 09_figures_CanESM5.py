# -*- coding: utf-8 -*-
"""
Created on Thu Apr  9 10:28:16 2026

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
import matplotlib.dates as mdates
import matplotlib.colors as mcolors
import matplotlib.path as pa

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

path_tos = 'Input/CanESM5/phys/tos_Oday_CanESM5_historical_r1i1p2f1_gn_*.nc'
tos = xr.open_mfdataset(path_tos, combine='by_coords')

path_pyco2 = 'Output/CanESM5/pyco2sys_output_CanESM5_*.nc'
pyco2 = xr.open_mfdataset(path_pyco2, combine='by_coords')

pH = pyco2['pH_total']
pCO2 = pyco2['pCO2']
SA = pyco2['saturation_aragonite']

path = "Input/CanESM5/phys/siconc_SImon_CanESM5_historical_r1i1p1f1_gn_197901-201412.nc"
ice = xr.open_mfdataset(path, combine='by_coords')

clim = xr.open_dataset('Output/CanESM5/MHWtoolbox_clim_output_CanESM5_1979-2014.nc')

thresh = xr.open_dataset('Output/CanESM5/MHWtoolbox_thresh_output_CanESM5_1979-2014.nc')

mhw_metrics = xr.open_dataset('Output/CanESM5/MHWtoolbox_mhw_metrics_output_CanESM5_1979-2014.nc')

stats_mhw_int = xr.open_mfdataset("Output/CanESM5/stats_mhw_int_vs_arag.nc")
stats_mhw_dur = xr.open_mfdataset("Output/CanESM5/stats_mhw_dur_vs_arag.nc")
stats_temp = xr.open_mfdataset("Output/CanESM5/stats_temp_vs_arag_monthly.nc")
stats_temp_march = xr.open_mfdataset("Output/CanESM5/stats_temp_vs_arag_march.nc")
stats_temp_september = xr.open_mfdataset("Output/CanESM5/stats_temp_vs_arag_september.nc")


# Conversion de dissic et talk de mol/m3 en micromol/kg
rho = 1025  # densité moyenne de l’eau de mer (kg/m³)
talk = talk["talk"] * (1e6 / rho)
dissic = dissic["dissic"] * (1e6 / rho)

# Masque à 65°N
lon = dissic['longitude']
lat = dissic['latitude']
mask = lat >= 65

dissic = dissic.where(mask)
talk = talk.where(mask)
so = so.where(mask)
thetao = thetao.where(mask)
tos = tos.where(mask)
pyco2 = pyco2.where(mask)
pH = pH.where(mask)
pCO2 = pCO2.where(mask)
SA = SA.where(mask)
ice = ice.where(mask)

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
        lon, lat, data,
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
# --- Calcul du Sea Ice Extent (sie)
# Calcul de l'aire des cellules 
# Donne le nombre de m² par cellule de grille, compatible avec nos dimensions (j,i)

# Earth's radius
R = 6371e3  # meters

# Convert latitude to radians
lat_rad = np.deg2rad(ice.latitude)

# Approximate dx, dy for curvilinear grid
# Assuming uniform spacing in lat/lon:
dlat = np.abs(np.gradient(np.deg2rad(ice.latitude), axis=0))  # j-axis
dlon = np.abs(np.gradient(np.deg2rad(ice.longitude), axis=1))  # i-axis

# Compute area per grid cell: A = R^2 * cos(lat) * dlat * dlon
cell_area = (R**2) * np.cos(lat_rad) * dlat * dlon  # (j,i)

# ------ Calcul de l'étendue de glace de mer ------
# Donne l'étendue totale de la glace de mer en km² pour chaque intervalle de temps

# Binary mask for ice concentration >= 15%
ice_mask = xr.where(ice.siconc >= 0.15, 1, 0)

# Multiply by cell area and sum
sie = (ice_mask * cell_area).sum(dim=['j','i']) / 1e12  # millions de km²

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

        if "lev" in data_sel.dims:
            data_depth = data_sel.sel(
                lev=depths_to_plot,
                method="nearest"
            ).mean(dim="lev")

            data_mean = data_depth.mean(
                dim=[d for d in data_depth.dims if d != "time"]
            )

        else:
            data_mean = data_sel.mean(
                dim=[d for d in data_sel.dims if d != "time"]
            )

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
    "Output/CanESM5/Figures/Clim_comparaison_CanESM5_HD.png",
    dpi=400,
    bbox_inches="tight"
)

plt.show()

# Tableau propre
import pandas as pd
for (var, period), values in stats.items():
    print(f"{var} | {period} → min = {values['min']:.2f}, max = {values['max']:.2f}")

df_stats = pd.DataFrame.from_dict(stats, orient="index")
df_stats.index = pd.MultiIndex.from_tuples(df_stats.index, names=["Variable", "Période"])

# --- Série temporelle de l'étendue de la glace de mer ---
# Temps
time = sie['time']
time = mdates.date2num(time)

# Plot
plt.figure(figsize=(10, 5))
plt.plot(time, sie/1e6, color="steelblue")
plt.xlabel("Temps")
# format sur l’axe des X : années
plt.gca().xaxis_date()
plt.gca().xaxis.set_major_formatter(mdates.DateFormatter('%Y'))
plt.ylabel("SIE (millions de km²)", fontsize=14)
plt.title("Évolution temporelle de l’étendue de la glace de mer (CanESM5)")
plt.grid(True)
plt.tight_layout()
plt.savefig("Output/CanESM5/Figures/SIE_time_serie_CanESM5_HD.png", 
            dpi=400, 
            bbox_inches="tight")
plt.show()

# ============================================================================= 
# Canicules marines 
# =============================================================================
# --- Charger les données ---
mhw_metrics = xr.open_mfdataset("Output/CanESM5/MHWtoolbox_mhw_metrics_output_CanESM5_1979-2014.nc")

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

# --- Colorbars ---
cbar1 = fig.colorbar(
    pcm1,
    ax=axes[0, 0],
    orientation='vertical',
    shrink=0.8)

cbar1.set_label(
    "Nombre d'occurrence",
    fontsize=12)

cbar1.ax.tick_params(labelsize=10)

# -----------------------------

cbar2 = fig.colorbar(
    pcm2,
    ax=axes[0, 1],
    orientation='vertical',
    shrink=0.8)

cbar2.set_label(
    'Nombre de jours',
    fontsize=12)

cbar2.ax.tick_params(labelsize=10)

# -----------------------------

cbar3 = fig.colorbar(
    pcm3,
    ax=axes[1, 0],
    orientation='vertical',
    shrink=0.8)

cbar3.set_label(
    'Anomalie de température (°C)',
    fontsize=12)

cbar3.ax.tick_params(labelsize=10)

# -----------------------------

cbar4 = fig.colorbar(
    pcm3,
    ax=axes[1, 1],
    orientation='vertical',
    shrink=0.8)

cbar4.set_label(
    'Anomalie de température (°C)',
    fontsize=12)

cbar4.ax.tick_params(labelsize=10)

# --- Sauvegarde ---
plt.savefig(
    "Output/CanESM5/Figures/MHW_2x2_HD_other_colors.png",
    dpi=400,
    bbox_inches="tight")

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
stats_mhw_int = xr.open_mfdataset("Output/CanESM5/stats_mhw_int_vs_arag.nc")
stats_mhw_dur = xr.open_mfdataset("Output/CanESM5/stats_mhw_dur_vs_arag.nc")
stats_temp = xr.open_mfdataset("Output/CanESM5/stats_temp_vs_arag_monthly.nc")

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
lat = mhw_int_r['latitude']
lon = mhw_int_r['longitude']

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
lon_vals = mhw_int_pcorr['longitude'].values
lat_vals = mhw_int_pcorr['latitude'].values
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
lon_vals = mhw_dur_pcorr['longitude'].values
lat_vals = mhw_dur_pcorr['latitude'].values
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
lon_vals = temp_pcorr['longitude'].values
lat_vals = temp_pcorr['latitude'].values
lon2d, lat2d = lon_vals, lat_vals
# scatter uniquement points significatifs
axes[0, 2].scatter(lon2d[sig], lat2d[sig], transform=ccrs.PlateCarree(), s=0.1, c='black')

from shapely.geometry import Polygon
from matplotlib.lines import Line2D

# --- Régions carrées ---
squares = [
    (46, 51, 266, 271),  # Fram
    (49, 54, 297, 302),  # Barents
    (50, 55, 76, 81)     # Laptev
]

# Offsets texte
offsets = [
    (5, -3),
    (5, 3),
    (5, 3)
]

# --- Tracé des carrés ---
for idx, square_indices in enumerate(squares):

    j_min, j_max, i_min, i_max = square_indices

    j0, j1 = j_min, j_max - 1
    i0, i1 = i_min, i_max - 1

    # Coins du carré
    lon_poly = [
        stats_temp.longitude.isel(j=j0, i=i0).values,
        stats_temp.longitude.isel(j=j0, i=i1).values,
        stats_temp.longitude.isel(j=j1, i=i1).values,
        stats_temp.longitude.isel(j=j1, i=i0).values,
        stats_temp.longitude.isel(j=j0, i=i0).values
    ]

    lat_poly = [
        stats_temp.latitude.isel(j=j0, i=i0).values,
        stats_temp.latitude.isel(j=j0, i=i1).values,
        stats_temp.latitude.isel(j=j1, i=i1).values,
        stats_temp.latitude.isel(j=j1, i=i0).values,
        stats_temp.latitude.isel(j=j0, i=i0).values
    ]

    # Conversion longitude
    lon_poly = [((lo + 180) % 360) - 180 for lo in lon_poly]

    # Polygone
    square_poly = Polygon(zip(lon_poly, lat_poly))

    axes[0, 2].add_geometries(
        [square_poly],
        crs=ccrs.PlateCarree(),
        facecolor='none',
        edgecolor='black',
        linewidth=1.5,
        zorder=20
    )

    # Centre du carré
    lon_center = np.mean(lon_poly[:-1])
    lat_center = np.mean(lat_poly[:-1])

    # Offset
    dlon, dlat = offsets[idx]

    # Numéro
    axes[0, 2].text(
        lon_center + dlon,
        lat_center + dlat,
        str(idx + 1),
        transform=ccrs.PlateCarree(),
        fontsize=10,
        fontweight='bold',
        ha='center',
        va='center',
        color='black',
        zorder=30,
        bbox=dict(
            facecolor='white',
            edgecolor='none',
            alpha=0.6,   # transparence
            boxstyle='round,pad=0.2'
        )
    )

# LIGNE 2 : REGRESSIONS

pcm4 = plot_polar_map(
    axes[1, 0], mhw_int_slope, lon, lat,
    "",
    'coolwarm', vmin=-0.5, vmax=0.5
)
# masque significatif
sig = (mhw_int_preg < 0.05).values
# coordonnées
lon_vals = mhw_int_preg['longitude'].values
lat_vals = mhw_int_preg['latitude'].values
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
lon_vals = mhw_dur_preg['longitude'].values
lat_vals = mhw_dur_preg['latitude'].values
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
lon_vals = temp_preg['longitude'].values
lat_vals = temp_preg['latitude'].values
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
plt.savefig("Output/CanESM5/Figures/Stats_2x3_HD.png", dpi=400, bbox_inches="tight")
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

# Carte corrélation température vs arag en mars et septembre
temp_r_march = stats_temp_march.temp_vs_arag_march_r
temp_pcorr_march = stats_temp_march.temp_vs_arag_march_p_corr
temp_slope_march = stats_temp_march.temp_vs_arag_march_slope
temp_preg_march = stats_temp_march.temp_vs_arag_march_p_reg

temp_r_september = stats_temp_september.temp_vs_arag_september_r
temp_pcorr_september = stats_temp_september.temp_vs_arag_september_p_corr
temp_slope_september = stats_temp_september.temp_vs_arag_september_slope
temp_preg_september = stats_temp_september.temp_vs_arag_september_p_reg

# --- Coordonnées ---
lat = temp_r_march['latitude']
lon = temp_r_march['longitude']

# --- Masque Arctique ---
mask = lat >= 65

temp_r_march = temp_r_march.where(mask)
temp_pcorr_march = temp_pcorr_march.where(mask)
temp_slope_march = temp_slope_march.where(mask)
temp_preg_march = temp_preg_march.where(mask)

temp_r_september = temp_r_september.where(mask)
temp_pcorr_september = temp_pcorr_september.where(mask)
temp_slope_september = temp_slope_september.where(mask)
temp_preg_september = temp_preg_september.where(mask)

# --- Figure 2x2 ---
fig, axes = plt.subplots(
    2, 2,
    figsize=(10, 8),
    subplot_kw={'projection': ccrs.NorthPolarStereo()},
    constrained_layout=True
)

# LIGNE 1 : CORRELATIONS

pcm1 = plot_polar_map(
    axes[0, 0], temp_r_march, lon, lat,
    "",
    'coolwarm', vmin=-1, vmax=1
)
# masque significatif
sig = (temp_pcorr_march < 0.05).values
# coordonnées
lon_vals = temp_pcorr_march['longitude'].values
lat_vals = temp_pcorr_march['latitude'].values
lon2d, lat2d = lon_vals, lat_vals
# scatter uniquement points significatifs
axes[0, 0].scatter(lon2d[sig], lat2d[sig], transform=ccrs.PlateCarree(), s=0.1, c='black')

pcm2 = plot_polar_map(
    axes[0, 1], temp_r_september, lon, lat,
    "",
    'coolwarm', vmin=-1, vmax=1
)
# masque significatif
sig = (temp_pcorr_september < 0.05).values
# coordonnées
lon_vals = temp_pcorr_september['longitude'].values
lat_vals = temp_pcorr_september['latitude'].values
lon2d, lat2d = lon_vals, lat_vals
# scatter uniquement points significatifs
axes[0, 1].scatter(lon2d[sig], lat2d[sig], transform=ccrs.PlateCarree(), s=0.1, c='black')

# LIGNE 2 : REGRESSIONS

pcm4 = plot_polar_map(
    axes[1, 0], temp_slope_march, lon, lat,
    "",
    'coolwarm', vmin=-0.5, vmax=0.5
)
# masque significatif
sig = (temp_preg_march < 0.05).values
# coordonnées
lon_vals = temp_preg_march['longitude'].values
lat_vals = temp_preg_march['latitude'].values
lon2d, lat2d = lon_vals, lat_vals
# scatter uniquement points significatifs
axes[1, 0].scatter(lon2d[sig], lat2d[sig], transform=ccrs.PlateCarree(), s=0.1, c='black')

pcm5 = plot_polar_map(
    axes[1, 1], temp_slope_september, lon, lat,
    "",
    'coolwarm', vmin=-0.5, vmax=0.5
)
# masque significatif
sig = (temp_preg_september < 0.05).values
# coordonnées
lon_vals = temp_preg_september['longitude'].values
lat_vals = temp_preg_september['latitude'].values
lon2d, lat2d = lon_vals, lat_vals
# scatter uniquement points significatifs
axes[1, 1].scatter(lon2d[sig], lat2d[sig], transform=ccrs.PlateCarree(), s=0.1, c='black')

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
plt.savefig("Output/CanESM5/Figures/Stats_march_september_HD.png", dpi=400, bbox_inches="tight")
plt.show()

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
def contour_pole(ax, da, lon_name=None,lat_name=None, transform=ccrs.PlateCarree(), lon_w=180, **kwarg_cont):
    if lon_name is None:
        lon_name = [str for str in list(da.coords) if str.startswith('lon')]
        if len(lon_name)!=1:
            print('Please specify the coordinates')
            return
        else:
            lon_name = lon_name[0]
    if lat_name is None:
        lat_name = [str for str in list(da.coords) if str.startswith('lat')]
        if len(lat_name)!=1:
            print('Please specify the coordinates')
            return
        else:
            lat_name = lat_name[0]
    lon = da[lon_name]
    lat = da[lat_name]

    lat_m = lat.where(lon<lon_w+1)
    lat_p = lat.where(lon>=lon_w-1)
    lon_m = lon.where(lon<lon_w+1)
    lon_p = lon.where(lon>=lon_w-1)
    da_m = da.where(lon<lon_w+1)
    da_p = da.where(lon>=lon_w-1)
    cc0 = ax.contour(lon_m, lat_m, da_m, transform=transform,**kwarg_cont)
    cc1 = ax.contour(lon_p, lat_p, da_p, transform=transform,**kwarg_cont)
    # cc0.collections.append(cc1.collections[0])
    return [cc0, cc1]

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
        ice.longitude,
        ice.latitude,
        sic_ref,
        transform=ccrs.PlateCarree(),
        cmap="Blues_r",
        shading="auto",
        vmin=0,
        vmax=100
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

plt.savefig("Output/CanESM5/Figures/SeaIce_Mar_Sep_CanESM5_HD.png", dpi=400, bbox_inches="tight")
plt.show()

# ============================================================================= 
# Saturation en aragonite 
# =============================================================================
# --- Charger les packages nécessaires ---
import cmocean
import matplotlib.colors as mcolors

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
lon = SA["longitude"]
lat = SA["latitude"]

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
        vmin=vmin,
        vcenter=1,
        vmax=vmax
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
fig.suptitle("Saturation en aragonite (moyenne 1979–2014) (CanESM5)", fontsize=16)
plt.savefig("Output/CanESM5/Figures/SA_profondeurs_HD.png", dpi=400, bbox_inches="tight")
plt.show()