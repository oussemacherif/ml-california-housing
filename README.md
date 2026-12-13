# Prédire la valeur des logements en Californie

Projet de Machine Learning (régression supervisée) — **Oussema Cherif**, 3 GLSI, Groupe B.

Comparaison de trois modèles (Ridge, Random Forest, HistGradientBoosting), mesure de l'effet du nettoyage des données, puis fine-tuning du meilleur modèle.

## Contenu

| Fichier | Description |
|---|---|
| `cherif_oussema_B.ipynb` | Notebook exécuté de bout en bout (graine 42) |
| `housing.csv` | Jeu de données California Housing (20 640 blocs) |
| `requirements.txt` | Dépendances Python |

## Résultats principaux

- Le nettoyage complet améliore Ridge mais dégrade Random Forest et HistGradientBoosting : supprimer les prix plafonnés à 500 001 $ fait sous-estimer les quartiers chers.
- Meilleur modèle : HistGradientBoosting, RMSE test ≈ 43 458 $ après fine-tuning (R² ≈ 0,86), soit −4,5 % d'erreur par rapport aux hyperparamètres par défaut.

## Lancer le notebook

```bash
pip install -r requirements.txt
jupyter notebook cherif_oussema_B.ipynb
```

Puis *Run All* (environ 10 minutes sur un seul cœur). `housing.csv` doit rester à côté du notebook.

## Source des données

Pace, R. K. & Barry, R. (1997), *Sparse Spatial Autoregressions*, Statistics & Probability Letters, 33(3). Version distribuée par A. Géron : https://github.com/ageron/handson-ml2/tree/master/datasets/housing

🌐 **Tous les détails du projet** (rapport, présentation, résultats) : https://ml-california-housing.netlify.app/