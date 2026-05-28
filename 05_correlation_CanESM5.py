# -*- coding: utf-8 -*-
"""
Created on Thu Apr  9 14:21:47 2026

@author: Roseline
"""

import xarray as xr
import numpy as np
from scipy.stats import pearsonr, linregress
import pandas as pd
from scipy.stats import chi2_contingency

# =============================================================================
# Paramètres
# =============================================================================
YEAR_START = 1979
YEAR_END = 2014
years_ref = np.arange(YEAR_START, YEAR_END + 1)

PATH_MHW = "Output/CanESM5/MHWtoolbox_mhw_metrics_output_CanESM5_1979-2014.nc"
PATH_PYCO2 = "Output/CanESM5/pyco2sys_output_CanESM5_*.nc"
PATH_THETAO = "Input/CanESM5/phys/thetao_Omon_CanESM5_*.nc"

OUTDIR = "Output/CanESM5/"

# =============================================================================
# Chargement des données
# =============================================================================
def load_data():
    mhw = xr.open_dataset(PATH_MHW)
    pyco2 = xr.open_mfdataset(PATH_PYCO2, combine='by_coords')
    thetao = xr.open_mfdataset(PATH_THETAO, combine='by_coords')
    return mhw, pyco2, thetao

# =============================================================================
# Conversion MHW events → série annuelle
# =============================================================================
def events_to_yearly(intens_event, years_event, years_ref):
    """
    intens_event: 1D array of shape (n_event,)
    years_event:  1D array of same shape (n_event,)
    returns: 1D array shape (n_years,) with mean intensities per year_ref or nan
    """
    # Protect for masked / NaNs
    out = np.full(len(years_ref), np.nan)

    # Convert to numpy and handle NaNs
    inten = np.asarray(intens_event)
    yrs = np.asarray(years_event)

    # If all NaN or years invalid, return NaNs
    if len(inten) == 0:
        return out

    for i, y in enumerate(years_ref):
        mask = (yrs == y) & (~np.isnan(inten))
        if np.any(mask):
            out[i] = np.nanmean(inten[mask])

    return out

def compute_mhw_yearly(mhw, var):
    intens = mhw[var]
    years = mhw["date_peak"].dt.year.astype("int32")

    mhw_yearly = xr.apply_ufunc(
        events_to_yearly,
        intens,
        years,
        input_core_dims=[["event"], ["event"]],
        output_core_dims=[["year"]],
        vectorize=True,
        kwargs={"years_ref": years_ref},
        output_dtypes=[float]
    )

    mhw_yearly = (
        mhw_yearly
        .assign_coords(year=("year", years_ref))
        .transpose("year", "j", "i")
        .rename("mhw_intensity")
    )

    return mhw_yearly

# =============================================================================
# Variables annuelles (Ω_aragonite)
# =============================================================================
def compute_yearly_mean(ds, var):
    da = ds[var]

    if "lev" in da.dims:
        da = da.isel(lev=0)

    years = da["time"].dt.year.astype("int32")

    da_yearly = da.groupby(years).mean("time")

    da_yearly = da_yearly.rename({"group": "year"}) if "group" in da_yearly.dims else da_yearly
    da_yearly = da_yearly.reindex(year=years_ref)

    return da_yearly

# =============================================================================
# Extraction d'un mois spécifique (mars, septembre, etc.)
# =============================================================================
def select_month(ds, var, month):
    da = ds[var]

    # Surface uniquement si dimension lev présente
    if "lev" in da.dims:
        da = da.isel(lev=0)

    # Sélection du mois
    da_month = da.where(da["time"].dt.month == month, drop=True)

    return da_month

# =============================================================================
# Calcul stat
# =============================================================================
def compute_stats(x, y):
    if np.all(np.isnan(x)) or np.all(np.isnan(y)):
        return np.nan, np.nan, np.nan, np.nan

    mask = (~np.isnan(x)) & (~np.isnan(y))

    if mask.sum() < 2:
        return np.nan, np.nan, np.nan, np.nan

    # Corrélation
    r, p_corr = pearsonr(x[mask], y[mask])

    # Régression
    slope, intercept, r_val, p_reg, stderr = linregress(x[mask], y[mask])

    return r, p_corr, slope, p_reg

def apply_stats_time(x, y, dim_name, name):
    x = x.chunk({dim_name: -1})
    y = y.chunk({dim_name: -1})

    r, p_corr, slope, p_reg = xr.apply_ufunc(
        compute_stats,
        x, y,
        input_core_dims=[[dim_name], [dim_name]],
        output_core_dims=[[], [], [], []],
        vectorize=True,
        dask="parallelized",
        output_dtypes=[float, float, float, float]
    )

    return xr.Dataset({
        f"{name}_r": r,
        f"{name}_p_corr": p_corr,
        f"{name}_slope": slope,
        f"{name}_p_reg": p_reg
    })

# =============================================================================
# Calcul stat
# =============================================================================
def main():
    mhw, pyco2, thetao = load_data()

    # =============================
    # MHW intensité (inchangé → annuel)
    # =============================
    mhw_int_y = compute_mhw_yearly(mhw, "intensity_max")
    arag_y = compute_yearly_mean(pyco2, "saturation_aragonite")

    mhw_int_y, arag_y = xr.align(mhw_int_y, arag_y, join="inner")
    
    stats_mhw_int = apply_stats_time(
        mhw_int_y, 
        arag_y, 
        dim_name="year", 
        name="mhw_int_vs_arag"
    )
    
    # =============================
    # MHW durée (inchangé → annuel)
    # =============================
    mhw_dur_y = compute_mhw_yearly(mhw, "duration")
    arag_y = compute_yearly_mean(pyco2, "saturation_aragonite")

    mhw_dur_y, arag_y = xr.align(mhw_dur_y, arag_y, join="inner")
    
    stats_mhw_dur = apply_stats_time(
        mhw_dur_y, 
        arag_y, 
        dim_name="year", 
        name="mhw_dur_vs_arag"
    )

    # =============================
    # TEMP vs ARAG → MENSUEL
    # =============================
    temp_m = thetao["thetao"]
    arag_m = pyco2["saturation_aragonite"]

    # Alignement temporel strict
    temp_m, arag_m = xr.align(temp_m, arag_m, join="inner")

    stats_temp = apply_stats_time(
        temp_m,
        arag_m,
        dim_name="time",
        name="temp_vs_arag_monthly"
    )
    
    # =============================
    # TEMP vs ARAG → MARS
    # =============================
    temp_march = select_month(thetao, "thetao", 3)
    arag_march = select_month(pyco2, "saturation_aragonite", 3)
    
    # Alignement temporel
    temp_march, arag_march = xr.align(
        temp_march,
        arag_march,
        join="inner"
    )
    
    stats_temp_march = apply_stats_time(
        temp_march,
        arag_march,
        dim_name="time",
        name="temp_vs_arag_march"
    )
    
    # =============================
    # TEMP vs ARAG → SEPTEMBRE
    # =============================
    temp_sept = select_month(thetao, "thetao", 9)
    arag_sept = select_month(pyco2, "saturation_aragonite", 9)

    # Alignement temporel
    temp_sept, arag_sept = xr.align(
        temp_sept,
        arag_sept,
        join="inner"
    )

    stats_temp_sept = apply_stats_time(
        temp_sept,
        arag_sept,
        dim_name="time",
        name="temp_vs_arag_september"
    )

    # =============================
    # SAUVEGARDE
    # =============================
    stats_mhw_int.to_netcdf(OUTDIR + "stats_mhw_int_vs_arag.nc")
    stats_mhw_dur.to_netcdf(OUTDIR + "stats_mhw_dur_vs_arag.nc")
    stats_temp.to_netcdf(OUTDIR + "stats_temp_vs_arag_monthly.nc")
    stats_temp_march.to_netcdf(OUTDIR + "stats_temp_vs_arag_march.nc")
    stats_temp_sept.to_netcdf(OUTDIR + "stats_temp_vs_arag_september.nc")

    print("✔ Calcul terminé")
    
if __name__ == "__main__":
    main()
    
# =============================================================================
# Table de contingence (co-occurrence à l'échelle mensuelle)
# =============================================================================
# --- Charger les données ---
mhw = xr.open_dataset('Output/CanESM5/MHWtoolbox_mhw_metrics_output_CanESM5_1979-2014.nc')

path_pyco2 = 'Output/CanESM5/pyco2sys_output_CanESM5_*.nc'
pyco2 = xr.open_mfdataset(path_pyco2, combine='by_coords')

# Masque sur la latitude >65°N
lat = pyco2['latitude']
mask = lat >= 65
pyco2 = pyco2.where(mask)

lat = mhw['lat']
mask = lat >= 65
mhw = mhw.where(mask)

# Extraction de la saturation en aragonite en surface
omega = pyco2['saturation_aragonite'].isel(lev=0)

# Conversion de l’index temporel en datetime standard 
omega['time'] = omega.indexes['time'].to_datetimeindex()

# --- Création d’un masque booléen pour les événements MHW ---
# Initialisation d’un tableau booléen (False partout au départ) avec la même forme que Omega
mhw_mask = xr.zeros_like(omega, dtype=bool)

# Extraction des dates de début et fin des événements MHW
t_start = mhw['date_start']
t_end   = mhw['date_end']

# Boucle sur tous les événements MHW détectés
for e in range(mhw.dims['event']):
    start_e = t_start.isel(event=e)
    end_e   = t_end.isel(event=e)

    # Condition temporelle : True si omega.time est dans l'intervalle de l'événement
    cond = (omega.time >= start_e) & (omega.time <= end_e)

    # Accumulation des événements dans le masque global
    # (union logique : on garde tous les pas de temps affectés par au moins un MHW)
    mhw_mask = mhw_mask | cond

# --- Classification des variables en catégories ---
# Catégorisation de Ω aragonite :
# - Omega < 1 : sous-saturation (conditions corrosives pour carbonates)
# - Omega >= 1 : saturation ou sursaturation
omega_cat = xr.where(omega < 1, "Omega<1", "Omega>=1")

# Catégorisation des conditions MHW :
# - True -> pendant un événement MHW
# - False -> hors MHW
mhw_cat   = xr.where(mhw_mask, "MHW", "No_MHW")

# --- Construction d’un dataset combiné pour analyse statistique ---
df = xr.Dataset({
    "omega": omega_cat,
    "mhw": mhw_cat
}).to_dataframe().dropna()

# --- Tableau de contingence (MHW × état de saturation) ---
# Compte les occurrences dans chaque combinaison de classes
table_contingence = pd.crosstab(df["mhw"], df["omega"])
print(table_contingence)

# --- Test du chi² d’indépendance ---
# Test statistique : vérifie si MHW et saturation en aragonite sont indépendants
chi2, p, dof, expected = chi2_contingency(table_contingence.values)

print(f"Chi² = {chi2}")
print(f"p-value = {p}")
print(f"dof = {dof}")
print("\nEffectifs attendus :")
print(expected)

# --- Taille d’effet : V de Cramér ---
# Mesure normalisée de l’intensité de l’association (0 = aucune, 1 = forte)
n = table_contingence.values.sum()
r, c = table_contingence.shape

cramers_v = np.sqrt(chi2 / (n * (min(r - 1, c - 1))))
print(f"Cramér's V = {cramers_v}")

# --- Odds Ratio (rapport de cotes) ---
# Extraction des 4 cases du tableau de contingence
a = table_contingence.loc["MHW", "Omega<1"]
b = table_contingence.loc["MHW", "Omega>=1"]
c = table_contingence.loc["No_MHW", "Omega<1"]
d = table_contingence.loc["No_MHW", "Omega>=1"]

# Odds ratio : mesure d’association directionnelle
# >1 : Omega<1 plus fréquent pendant MHW
# <1 : inverse
odds_undersat_mhw = a / b
odds_undersat_nonmhw = c / d
odds_ratio = (a * d) / (b * c)
print(f"Odds of Omega<1 when MHW = {odds_undersat_mhw}")
print(f"Odds of Omega<1 when no MHW = {odds_undersat_nonmhw}")
print(f"Odds ratio = {odds_ratio}")
