# Restauration du patrimoine par inpainting

> **Projet 1 – IA générative visuelle.** Le modèle reçoit une image de zellige abîmée et propose
> **plusieurs façons cohérentes** de compléter la zone manquante.

On compare trois méthodes sur le jeu *Moroccan Zellige* (Kaggle) :

| Méthode | Principe | Apprentissage |
|---|---|---|
| **OpenCV (Telea / Navier-Stokes)** | propage les pixels du bord vers l'intérieur du trou | aucun |
| **GAN** (U-Net + PatchGAN) | un générateur complète le trou, un discriminateur juge le réalisme | oui |
| **VQ-VAE + PixelCNN** | l'image devient une grille de codes visuels ; le PixelCNN tire au hasard les codes manquants | oui (2 étapes) |

On étudie aussi l'**effet de la taille de la zone manquante** (10 %, 20 %, 40 %) et du **type de masque**
(carré, central, irrégulier).

---

## Installation et lancement (Google Colab)

1. **Copier le projet dans Google Drive** : le dossier doit s'appeler
   `MyDrive/restauration-patrimoine-inpainting`
   (glisser-déposer le dossier sur drive.google.com, ou `git clone` depuis Colab, voir plus bas).
2. Ouvrir les notebooks **dans l'ordre** (double-clic dans Drive → *Ouvrir avec Google Colaboratory*).
3. Activer le GPU : *Exécution → Modifier le type d'exécution → GPU T4*.
4. Exécuter la 1re cellule de chaque notebook (montage du Drive + installation).

| Notebook | Rôle | GPU | Durée indicative (T4) |
|---|---|---|---|
| `01_donnees.ipynb` | téléchargement, nettoyage, découpage, masques | non | ~5 min |
| `02_baseline_opencv.ipynb` | méthode simple + mesures | non | ~5 min |
| `03_gan.ipynb` | entraînement du GAN | oui | ~30-45 min |
| `04_vqvae_pixelcnn.ipynb` | entraînement VQ-VAE puis PixelCNN | oui | ~40-60 min |
| `05_evaluation.ipynb` | comparaison chiffrée et visuelle | oui | ~30 min |
| `06_demo.ipynb` | démo Gradio (lien public) | oui | – |

Les entraînements **reprennent automatiquement** après une déconnexion de Colab
(points de sauvegarde dans `checkpoints/` sur le Drive).

### Variante : cloner depuis GitHub dans Colab
```python
from google.colab import drive; drive.mount('/content/drive')
%cd /content/drive/MyDrive
!git clone https://github.com/<utilisateur>/restauration-patrimoine-inpainting.git
```

---

## Structure du dépôt

```
README.md
notebooks/   01 → 06, numérotés dans l'ordre d'exécution
src/         code réutilisable
  data.py          préparation des données + Dataset PyTorch
  masks.py         masques carrés, centraux, irréguliers
  baseline.py      inpainting OpenCV
  models_gan.py    U-Net + PatchGAN
  models_vqvae.py  VQ-VAE (EMA) + Gated PixelCNN + échantillonnage d'inpainting
  train.py         boucles d'entraînement avec reprise
  inference.py     interface commune des 3 méthodes
  metrics.py       PSNR, SSIM, LPIPS, diversité
  evaluate.py      évaluation comparative
  demo_app.py      interface Gradio
configs/     hyperparamètres (YAML)
data/        script de téléchargement, fiche des données, licences (sans images)
results/     figures et tableaux générés
demo/        application et vidéo
report/      rapport final
docs/        licences, fiche du modèle, réflexion éthique
```

---

## Résultats principaux

Évaluation sur 50 images de test × 9 conditions (3 types × 3 tailles de masque), 4 propositions par image
(détail : `results/tableaux/05_resultats_complets.csv`, analyse : `report/rapport.pdf`).

| Méthode | PSNR trou ↑ | SSIM ↑ | LPIPS ↓ | Diversité ↑ | Temps / proposition |
|---|---|---|---|---|---|
| OpenCV (Telea) | 11,81 | **0,784** | 0,252 | 0 | 6 ms (CPU) |
| GAN (U-Net + PatchGAN) | **11,98** | 0,781 | 0,217 | 0,008 | **2 ms** (GPU) |
| VQ-VAE + PixelCNN | 9,50 | 0,748 | **0,162** | **0,095** | 0,84 s (GPU) |

**Effet de la taille du trou (LPIPS ↓)**

| Méthode | 10 % | 20 % | 40 % |
|---|---|---|---|
| OpenCV | 0,114 | 0,225 | 0,416 |
| GAN | 0,089 | 0,190 | 0,372 |
| VQ-VAE + PixelCNN | **0,073** | **0,143** | **0,270** |

- Le **VQ-VAE + PixelCNN** donne les complétions les plus proches perceptuellement et est le seul à proposer
  des complétions réellement différentes ; son PSNR plus bas reflète le compromis perception / distorsion
  (texture nette mais pas identique pixel par pixel).
- Le **GAN** est rapide et cohérent en couleur, mais flou et sans diversité (il ignore le bruit z).
- **OpenCV** suffit pour les petits trous ; l'écart avec les modèles appris grandit avec la taille du trou.
- Masque le plus difficile : **central** ; le plus facile : **irrégulier**. Pour 40 %, aucune méthode ne
  reconstruit vraiment le motif géométrique.

![Effet de la taille du trou](results/figures/05_LPIPS_vs_taille.png)
![Comparaison visuelle](results/figures/05_comparaison_square_40_2.png)

---

## Équipe et organisation

| Membre | Rôle principal |
|---|---|
| _Nom 1_ | données, masques, baseline, évaluation |
| _Nom 2_ | GAN |
| _Nom 3_ | VQ-VAE + PixelCNN, démo |

Les tâches sont suivies dans les **Issues** GitHub. Commits réguliers avec des messages précis.

## Données et éthique
- Données : voir [`data/fiche_donnees.md`](data/fiche_donnees.md) et [`docs/licences.md`](docs/licences.md).
- Les restaurations générées sont des **propositions**, pas une vérité historique :
  voir [`docs/ethique.md`](docs/ethique.md) et [`docs/model_card.md`](docs/model_card.md).
