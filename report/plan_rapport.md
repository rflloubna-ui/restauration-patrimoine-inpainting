# Plan du rapport (6 à 8 pages) et de la soutenance (10 min)

## Rapport
1. **Introduction** (½ p.) – restauration du patrimoine, inpainting, objectif : plusieurs propositions cohérentes.
2. **Données** (1 p.) – Moroccan Zellige, nettoyage, doublons, 128 × 128, découpage 70/15/15,
   masques (figure `01_types_de_masques.png`), licences.
3. **Méthodes** (2 p.)
   - OpenCV Telea / Navier-Stokes ;
   - GAN : schéma U-Net + PatchGAN, pertes (L1 trou, L1 zone connue, adversariale) ;
   - VQ-VAE + PixelCNN : schéma en 2 étapes, quantification, codes inconnus, échantillonnage.
4. **Protocole d'évaluation** (½ p.) – mêmes images et mêmes masques pour tous ; PSNR, PSNR trou,
   SSIM, LPIPS, diversité, temps, VRAM ; 4 propositions par image.
5. **Résultats** (2 p.) – tableau `05_resume.csv`, courbes `05_LPIPS_vs_taille.png`,
   comparaisons visuelles, diversité, catalogue d'échecs.
6. **Éthique et limites** (½ p.) – voir `docs/ethique.md`.
7. **Conclusion et améliorations** (½ p.) – résolution 256, attention / transformer à la place du PixelCNN,
   perte perceptuelle, plus de données (Wikimedia Commons), manuscrits.

## Soutenance (10 min)
| Durée | Contenu |
|---|---|
| 1 min | problème et objectif |
| 1 min | données et masques |
| 3 min | les 3 méthodes (un schéma chacune) |
| 3 min | résultats : tableau, courbe taille du trou, exemples, échecs |
| 1 min 30 | démo en direct (prévoir la vidéo en secours) |
| 30 s | conclusion |
