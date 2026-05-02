# Human Pose & Hand Tracking (Heatmaps + MediaPipe)

Ce projet détecte la posture du haut du corps via un modèle custom (ResNet-50 + Heatmaps + Spatial Softmax) et zoome sur les mains pour détecter les doigts avec précision grâce à MediaPipe Tasks API.

## Installation

```bash
# 1. Installer les dépendances
pip install -r requirements.txt
```

## Utilisation

### Sur une vidéo (avec ajustement de l'orientation et optimisation)
```bash
python heatnoks/inference_video.py --ckpt "heatnoks/checkpoints_pretrain/best.pt" --source "chemin/vers/video.mp4" --rotate 180 --skip 3
```
* `--rotate` : 90, 180 ou 270 (utile pour redresser les vidéos smartphones)
* `--skip` : Permet de ne calculer l'IA qu'une frame sur N pour accélérer la fluidité sur CPU.

### Sur une Webcam (Temps réel)
```bash
python heatnoks/inference_video.py --ckpt "heatnoks/checkpoints_pretrain/best.pt" --source 0
```
"# HmH" 
