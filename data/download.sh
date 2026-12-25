#!/usr/bin/env bash
# Téléchargement du jeu Moroccan Zellige (Kaggle) en local.
# Prérequis : pip install kaggle  +  ~/.kaggle/kaggle.json (Kaggle -> Settings -> API -> Create New Token)
# Sur Colab, utiliser plutôt le notebook 01_donnees.ipynb (kagglehub).
set -e
mkdir -p data/raw
kaggle datasets download -d anassiguedmi/moroccan-zellige -p data/raw --unzip
echo "Données dans data/raw. Lancer ensuite notebooks/01_donnees.ipynb pour la préparation."
