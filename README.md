# Animals-10 : CNN from scratch vs transfer learning

Devoir partie 7 - Master IA, cohorte de mars.

Vidéo de présentation : https://drive.google.com/file/d/1NfEHop-NeMnhGk17CR2GTUggln9msqQq/view?usp=sharing

Classification des 10 classes d'Animals-10 avec un CNN entraîné de zéro et un ConvNeXt-Tiny pré-entraîné sur ImageNet. Chaque modèle est entraîné avec SGD et avec AdamW (4 expériences).

## Résultats

| Exp | Modèle | Optimiseur | Meilleure époque | F1 macro val | Durée |
|---|---|---|---|---|---|
| A1 | CNN | SGD | 60 | 0,9473 | 31 min |
| A2 | CNN | AdamW | 53 | 0,9413 | 31 min |
| B1 | ConvNeXt-Tiny | SGD | 34 | 0,9905 | 83 min |
| B2 | ConvNeXt-Tiny | AdamW | 17 | 0,9869 | 49 min |

Test (A1 et B1, choisis sur la validation) :

| Modèle | Accuracy | F1 macro |
|---|---|---|
| A1 | 95,11 % | 0,9471 |
| B1 | 98,85 % | 0,9880 |

Les courbes, matrices de confusion, erreurs et l'analyse sont dans notebook.ipynb.

## Environnement

GPU RTX A2000 Laptop 8 Go, Python 3.12, PyTorch 2.15, torchvision 0.29 (voir requirements.txt).

```bash
python -m venv .venv
.venv/bin/pip install -r requirements.txt
```

## Données

Animals-10 sur Kaggle (alessiocorrado99/animals10), version 2, téléchargée le 16/12/2026 avec kagglehub :

```bash
python -c "import kagglehub; print(kagglehub.dataset_download('alessiocorrado99/animals10/versions/2'))"
```

Par défaut le code cherche le dossier raw-img dans le cache de kagglehub. Sinon utiliser `--data-root` pour les scripts ou la variable `ANIMALS10_ROOT` pour le notebook. Les données et les checkpoints ne sont pas sur GitHub.

## Protocole

- split stratifié 70/15/15 avec seed 42 (artifacts/split.csv, artifacts/class_to_idx.json)
- images 224x224, augmentations seulement sur le train
- 60 époques max, early stopping de patience 10 sur le F1 macro de validation
- batch 64, label smoothing 0.1, warmup + cosine, AMP
- lr choisi en testant 3 valeurs par expérience (4 époques sur 25 % du train)
- métriques à chaque époque : loss, accuracy, précision, rappel et F1 macro

## Lancer

```bash
python make_split.py
python train.py --phase lrsearch
python train.py --phase final
```

Les historiques et tableaux vont dans results/ et les meilleurs checkpoints dans checkpoints/. Ensuite exécuter notebook.ipynb dans l'ordre : il recharge A1 et B1 et fait le test final.

Pour tester sur une image : `python predict.py checkpoints/B1.pt image.jpg`

## Limites et améliorations

Une seule seed, recherche du lr courte, CNN limité par les 60 époques, et des erreurs d'étiquettes dans le dataset. Pistes : corriger les étiquettes, plusieurs seeds, plus d'époques et Mixup pour le CNN, test-time augmentation pour le transfert.
