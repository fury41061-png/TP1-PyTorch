# TP1 — Bases de PyTorch : les concepts expliqués simplement

**MADE BY ASSAAD ELKHANFARI**

Ce document complète `Rapport_TP1.md`. Le rapport explique *ce qui a été fait* ; ici on explique *ce que c'est* et *ce que tu dois apprendre*.

---

## 1. Les concepts, en langage simple

### Tensor
Un **tensor** est un tableau de nombres. C'est l'équivalent d'un `numpy.ndarray`, mais PyTorch peut calculer ses dérivées et le placer sur GPU.
- 0 dimension : un nombre (`tensor(3.0)`) ;
- 1 dimension : un vecteur ;
- 2 dimensions : une matrice ;
- 3+ dimensions : par exemple des images `(batch, canaux, hauteur, largeur)`.

**shape** = la taille, **dtype** = le type des nombres (`float32`, `long`…), **device** = `cpu` ou `cuda`.

### Autograd
PyTorch retient toutes les opérations faites sur un tensor avec `requires_grad=True` : c'est le **graphe de calcul**. `.backward()` parcourt ce graphe en sens inverse et remplit `.grad` (la dérivée de la perte par rapport à chaque paramètre). C'est ce qui évite de calculer les dérivées à la main.

### nn.Module et nn.Linear
- `nn.Module` : la brique de base pour construire un réseau. On y met les couches dans `__init__` et le calcul dans `forward()`.
- `nn.Linear(entrées, sorties)` : une couche qui calcule `y = x @ W + b`. C'est une régression linéaire ; avec une fonction d'activation après, ça devient un neurone.

### Fonctions d'activation
Sans activation, plusieurs couches linéaires se réduisent à une seule. Les activations apportent de la non-linéarité :
- **ReLU** : `max(0, x)` — simple et rapide, la plus utilisée ;
- **sigmoid** : entre 0 et 1, utile pour de la classification binaire ;
- **tanh** : entre -1 et 1.

### Loss (fonction de coût)
Elle mesure l'erreur du modèle ; plus elle est petite, mieux c'est.
- **MSE** : moyenne des carrés des erreurs → régression ;
- **CrossEntropyLoss** : classification multi-classes. Elle attend des **logits** (scores bruts), pas des probabilités : elle applique le softmax elle-même ;
- **BCEWithLogitsLoss** : classification binaire.

### Optimizer
Il utilise les gradients pour changer les poids. `SGD` fait un petit pas dans la direction qui réduit la perte ; `Adam` adapte le pas pour chaque paramètre (souvent plus rapide). Le **learning rate** est la taille du pas : trop grand → le modèle diverge, trop petit → il apprend trop lentement.

### La boucle d'entraînement (le cœur du TP)
 À chaque itération (époque ou lot) :
1. `optimizer.zero_grad()` — efface les anciens gradients ;
2. `y_pred = model(x)` — forward, la prédiction ;
3. `loss = criterion(y_pred, y)` — mesure de l'erreur ;
4. `loss.backward()` — calcul des gradients ;
5. `optimizer.step()` — mise à jour des poids.

### train() / eval()
`train()` active l'entraînement (Dropout actif, batchnorm mise à jour) ; `eval()` désactive ces comportements pour tester. On utilise souvent `with torch.no_grad()` en évaluation pour ne pas construire le graphe et économiser la mémoire.

### Dataset / DataLoader
- `Dataset` : contient les exemples et leurs étiquettes ;
- `DataLoader` : mélange et découpe en **mini-lots** (batchs). Un lot permet de mettre à jour les poids plus souvent et d'entraîner plus efficacement qu'avec toutes les données d'un coup.

### Normalisation / standardisation
On centre et réduit les entrées : `(x - moyenne) / écart-type`. Le modèle apprend plus vite quand les variables sont sur la même échelle. **Important** : les statistiques sont calculées sur l'entraînement **uniquement**, sinon on fait fuir de l'information du test.

### Époque, batch, overfitting
- **Époque** : un passage complet sur les données ;
- **Batch** : un petit groupe d'exemples ;
- **Overfitting** : le modèle mémorise l'entraînement et performe mal sur le test. On le surveille en comparant les deux.

### Métriques
- **MAE** : erreur absolue moyenne, en unités compréhensibles (ici des DH) ;
- **Accuracy** : proportion de bonnes réponses ;
- **Précision / rappel / F1** : utiles quand les classes sont déséquilibrées ;
- **Matrice de confusion** : tableau qui montre quelles classes sont confondues.

### MLP et CNN
- **MLP** (perceptron multicouche) : couches linéaires + ReLU, adapté à des vecteurs de caractéristiques ;
- **CNN** : couches `Conv2d` qui détectent des motifs locaux dans les images, `MaxPool2d` qui réduit la taille, `Flatten` qui aplatit avant la couche linéaire, `Dropout` qui désactive aléatoirement des neurones pour limiter l'overfitting.

### state_dict
C'est un dictionnaire qui contient les poids appris. `torch.save(model.state_dict(), "fichier.pth")` sauvegarde ; `load_state_dict(...)` recharge. On sauvegarde les poids, pas l'objet modèle entier.

---

## 2. Ce que fait ce TP

Le TP est en deux parties :
1. **Un cours pratique** : manipulation des tensors, autograd, construction d'un réseau, loss, optimizer, boucle d'entraînement, `train()`/`eval()`, DataLoader, sauvegarde. Les exemples sont de petites régressions et classifications synthétiques.
2. **Quatre exercices** :
   - **Exercice 1** : prédire un salaire à partir de l'ancienneté et de l'expertise (régression linéaire multiple, normalisation, MAE, retrouver les coefficients) ;
   - **Exercice 2** : classifier des fleurs Iris avec un MLP ;
   - **Exercice 3** : classifier MNIST avec un MLP et des mini-lots ;
   - **Exercice 4** : classifier MNIST avec un CNN.

---

## 3. Ce que tu dois apprendre de ce TP

À la fin, tu dois être capable de :

- [ ] expliquer ce qu'est un tensor et lire sa `shape` ;
- [ ] dire ce que fait `.backward()` et pourquoi on appelle `zero_grad()` ;
- [ ] construire un modèle avec `nn.Sequential` ou une classe `nn.Module` ;
- [ ] choisir la bonne loss (MSE vs CrossEntropy) ;
- [ ] écrire la boucle d'entraînement en 5 étapes sans la copier bêtement ;
- [ ] expliquer pourquoi on normalise les données et pourquoi on le fait avec les stats du train ;
- [ ] calculer et interpréter une MAE, une accuracy, une matrice de confusion ;
- [ ] expliquer la différence entre MLP et CNN, et le rôle du Dropout ;
- [ ] sauvegarder et recharger un modèle avec `state_dict`.

**Le point le plus important :** cette mécanique (données → modèle → loss → backward → step → évaluation) est la même pour tous les modèles plus avancés vus ensuite (GAN, transformers, agents). Si tu maîtrises ce TP, les suivants deviennent beaucoup plus faciles.
