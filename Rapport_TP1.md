# Rapport — TP1 « Bases de PyTorch »

**MADE BY ASSAAD ELKHANFARI** — Module IA Générative Multi-Modale — Encadrant : Pr. Mohamed YOUSSFI

## 1. Les fichiers source analysés
- `activite-1-pytorch.zip` / dossier `activite-1-pytorch` : corrigé de KAMEL KAMAL (`Activite_pratique_Bases_de_Pytorch_KAMEL_KAMAL.ipynb`, 107 cellules), `README.md`, `requirements.txt`.
- `samedi.rar`, dossier `tp1` : l'énoncé `Activite pratique Bases de Pytorch.ipynb` (106 cellules, code à trous `...` / `# TODO`) et le rendu étudiant `TP1_METTIRGANE_Salah_Eddine_G2.ipynb` (125 cellules, code rempli + réponses rédigées + sorties).

## 2. Différences entre les versions
| Version | État du code | Rédaction |
|---|---|---|
| Énoncé (`samedi/tp1`) | Trous à compléter dans les 4 exercices | Questions posées, aucune réponse |
| Corrigé KAMEL | Tous les trous remplis | Peu de markdown, pas de réponses aux questions complémentaires |
| Rendu humain METTIRGANE | Tout rempli | Cellules « Réponses » et « Réponses aux questions complémentaires », interprétations |

C'est le rendu humain qui sert de modèle : il ne se contente pas de faire tourner le code, il explique chaque étape en français.

## 3. Ce qui a été corrigé
- **Formule du biais** dans l'exercice 1 : le rendu de référence oubliait de diviser par l'écart-type (`model.weight @ moyenne.T`). Formule correcte : `(model.bias - (model.weight / ecart_type) @ moyenne.T) * 1000`.
- **Portabilité** : `torcheval`/`torchmetrics` remplacés par `scikit-learn`, `torchviz` remplacé par l'affichage du graphe Autograd.
- **Sorties régénérées** par une exécution complète : les chiffres du texte sont ceux réellement obtenus (PyTorch 2.13 ici contre 2.10 dans le rendu d'origine, d'où un tirage aléatoire différent).
- Titre et signature remplacés par « **MADE BY ASSAAD ELKHANFARI** ».

## 4. Résultats
- Exercice 1 (salaire) : MSE final **0,239**, MAE **381,64 DH**, w1 = **592,7 DH/an**, w2 = **1490,7 DH/niveau**, b = **4090,3 DH**, prédiction (7 ans, expertise 4) = **14 201,94 DH** (règle théorique : 14 200 DH).
- Exercice 2 (Iris) : réseau `Linear(4,16) → ReLU → Linear(16,3)`, accuracy ≈ **97 %**, matrice de confusion et comparaison avec un modèle linéaire.
- Exercice 3 (MNIST MLP) : accuracy **97,58 %**, précision/rappel/F1 macro, matrice de confusion, sauvegarde `mnist_mlp.pth`.
- Exercice 4 (MNIST CNN) : Conv2d 1→32→64 + MaxPool + Dropout, accuracy **98,86 %**, images mal classées, sauvegarde `mnist_cnn.pth`.
- Validation : 125 cellules, 60 cellules de code **toutes exécutées, 0 erreur**.

## 5. Pour relancer le notebook
Dépendances : `torch`, `torchvision`, `scikit-learn`, `matplotlib`, `numpy`. MNIST est téléchargé au premier lancement (connexion requise) ; les fichiers `.pth` sont recréés à chaque exécution. CPU suffisant.
