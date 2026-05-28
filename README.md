# canicules-marines-sous-saturation-aragonite
Ce répertoire contient les scripts python utilisés pour mener l'analyse de co-occurrence des canicules marines et des événements de sous-saturation d'aragonite dans l'océan Arctique entre 1979 et 2014. 

## Description des fichiers
|Fichier                            |Description|
|-----------------------------------|-----------|
|01_pyco2sys_CanESM5.py             |Résolution du système d'équilibre carboné sur base du DIC, de l'alcalinité, de la température et de la salinité (CanESM5)|
|02_pyco2sys_IPSL-CM6A-LR.py        |Résolution du système d'équilibre carboné sur base du DIC, de l'alcalinité, de la température et de la salinité (IPSL-CM6A-LR)|
|03_mhw_detection_CanESM5.py        |Détection des canicules marines sur base de la température de surface (CanESM5)|
|04_mhw_detection_IPSL-CM6A-LR.py   |Détection des canicules marines sur base de la température de surface (IPSL-CM6A-LR)|
|05_correlation_CanESM5.py          |Analyse statistique pour étudier la co-occurrence entre canicules marines et sous-saturation d'aragonite (CanESM5)|
|06_correlation_IPSL-CM6A-LR.py     |Analyse statistique pour étudier la co-occurrence entre canicules marines et sous-saturation d'aragonite (IPSL-CM6A-LR)|
|07_analyse_locale.py               |Analyse locale des variables physiques et biogéochimiques et des événements de canicule marine à trois endroits : détroit de Fram, mer de Barents et mer de Laptev (CanESM5)|
|08_decomposition_omega.py          |Décomposition des variations de l'état de saturation en aragonite (CanESM5)|
|09_figures_CanESM5.py              |Création des figures et cartes inclues dans le mémoire (CanESM5)|
|10_figures_IPSL-CM6A-LR.py         |Création des figures et cartes inclues dans le mémoire (IPSL-CM6A-LR)|
|README.md                          |Ce fichier|

Remarque : Les scripts ci-dessus sont liés à la configuration d'un environnement de travail spécifique (chemins, dépendances, versions, etc.). Ils ne sont pas immédiatement réutilisables sans adaptation.

## À propos
L'ensemble des scripts a été écrit dans le cadre d'un mémoire de fin d'étude sur la co-occurrence de canicules marines et de sous-saturation d'aragonite dans l'océan Arctique, réalisé par Roseline Maillard et encadré par les professeurs Thierry Fichefet et François Massonnet (Université catholique de Louvain, Louvain-la-Neuve, Belgique).
