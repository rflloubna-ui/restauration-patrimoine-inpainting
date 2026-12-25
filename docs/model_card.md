# Fiche du modèle

## Description
Trois systèmes d'inpainting pour images de zelliges 128 × 128 :
- **OpenCV Telea** (sans apprentissage) ;
- **GAN** : générateur U-Net (entrée : image abîmée + masque + bruit), discriminateur PatchGAN ;
- **VQ-VAE + Gated PixelCNN** : grille 32 × 32 de codes (dictionnaire de 512 codes), complétion autorégressive.

## Usage prévu
- pédagogie et exploration de pistes de restauration de **motifs décoratifs** ;
- génération de **plusieurs propositions** pour une zone manquante.

## Usages non prévus
- restauration officielle d'œuvres ou de documents sans validation d'un expert ;
- présentation d'images complétées comme authentiques ;
- images de personnes, documents d'identité, preuves.

## Données d'entraînement
Moroccan Zellige (Kaggle), 1 025 images après nettoyage (718 pour l'entraînement) (voir `data/fiche_donnees.md`).
Masques artificiels : carré, central, irrégulier, 10 à 40 % de la surface.

## Performances
Moyennes sur 50 images de test × 9 conditions, 4 propositions par image :

| Méthode | PSNR trou | SSIM | LPIPS | Diversité | Temps / proposition | VRAM (inférence) |
|---|---|---|---|---|---|---|
| OpenCV | 11,81 | 0,784 | 0,252 | 0 | 6 ms | – |
| GAN | 11,98 | 0,781 | 0,217 | 0,008 | 2 ms | < 150 Mo |
| VQ-VAE + PixelCNN | 9,50 | 0,748 | 0,162 | 0,095 | 0,84 s | < 150 Mo |

LPIPS selon la taille du trou (10 / 20 / 40 %) : OpenCV 0,114 / 0,225 / 0,416 ; GAN 0,089 / 0,190 / 0,372 ;
VQ-VAE + PixelCNN 0,073 / 0,143 / 0,270.

Entraînement (GPU T4) : GAN 60 époques (~12 min), VQ-VAE 80 époques (~6 min, ~430 codes utilisés sur 512),
PixelCNN 40 époques (~40 min).

## Limites connues
- résolution faible (128 × 128) ;
- qualité qui chute pour les grands trous (40 %) ;
- GAN : propositions peu variées ;
- PixelCNN : ne voit que le contexte au-dessus et à gauche → raccords possibles en bas à droite ;
- styles absents du jeu d'entraînement mal complétés.

## Matériel
Google Colab, GPU NVIDIA T4 (16 Go, < 12 Go utilisés).
