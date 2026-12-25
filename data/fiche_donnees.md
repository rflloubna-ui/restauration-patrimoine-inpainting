# Fiche des données

| Élément | Valeur |
|---|---|
| Jeu principal | Moroccan Zellige (Kaggle) – https://www.kaggle.com/datasets/anassiguedmi/moroccan-zellige |
| Auteur | anassiguedmi |
| Licence | **À vérifier sur la page Kaggle** (onglet *Data → License*) et à reporter ici |
| Images trouvées | 1 035 (photos 256 × 256) |
| Images gardées | 1 025 |
| Supprimées | 10 doublons ou quasi-doublons ; 0 illisible ; 0 trop petite |
| Résolution | 128 × 128, recadrage carré au centre, rééchantillonnage Lanczos |
| Découpage | 718 train / 154 validation / 153 test (70 / 15 / 15 %), graine 42 |
| Masques | carré aléatoire, central, irrégulier ; 10 %, 20 %, 40 % de la surface |
| Masques de test | fixes (graine 2024), sauvegardés dans `data/processed/masks_test.npz` |

## Traçabilité
- `data/licences.csv` : une ligne par image (fichier, source d'origine, auteur, URL, licence).
- `data/processed/index.csv` : correspondance nouveau nom → fichier source.

## Compléments éventuels (Wikimedia Commons)
Pour chaque image ajoutée : ajouter une ligne dans `licences.csv` avec l'auteur, l'URL de la page
Commons et la licence (CC BY, CC BY-SA, CC0, domaine public). Ne pas utiliser d'images sans licence claire.
