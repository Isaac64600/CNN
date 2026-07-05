# 🩺 Wound-AI — Plateforme intelligente d'analyse d'imagerie médicale des plaies

Assistant d'intelligence artificielle pour l'analyse de photos de plaies, développé avec
**PyTorch**. Il **classe** une plaie, **refuse** les images hors-domaine avant de les
classer, **retrouve les cas passés visuellement similaires**, et **trace chaque
entraînement** avec MLflow. Couvre les **Parties 1 à 3** du sujet.

> ⚕️ **Avertissement pédagogique.** Ce projet est réalisé dans un cadre **scolaire**. Il
> ne constitue **pas** un dispositif médical et ne doit **jamais** servir à un diagnostic
> réel.

---

## 📑 Sommaire

1. [Aperçu et fonctionnalités](#-aperçu-et-fonctionnalités)
2. [Le pipeline en un coup d'œil](#️-le-pipeline-en-un-coup-dœil)
3. [Architecture du projet](#-architecture-du-projet)
4. [Prérequis](#-prérequis)
5. [Installation](#-installation)
6. [Jeu de données](#-jeu-de-données)
7. [🚀 Démarrage rapide (pour l'évaluation)](#-démarrage-rapide-pour-lévaluation)
8. [Utilisation détaillée](#-utilisation-détaillée)
9. [Entraînement recommandé](#-entraînement-recommandé)
10. [Tests](#-tests)
11. [Dépannage (FAQ)](#-dépannage-faq)
12. [Livrables (Parties 1–3)](#-livrables-parties-13)
13. [Stack technique](#-stack-technique)

---

## 🗺️ Aperçu et fonctionnalités

1. **Classification** d'une photo de plaie en un type (abrasion, contusion, brûlure,
   coupure, ongle incarné, lacération, plaie par arme blanche) via un **CNN** au choix
   (**ResNet50 / EfficientNet-B0 / VGG16**), avec un **score de confiance**.
2. **Détection des images hors-domaine (OOD)** grâce à un **auto-encodeur convolutif**
   *avant* toute classification — un garde-fou pour éviter qu'une photo de chat soit
   diagnostiquée « brûlure 87 % ».
3. **Recherche de cas passés similaires** via des **embeddings + une base vectorielle
   ChromaDB**.
4. **Suivi des expériences** avec **MLflow**, pour comparer architectures et
   hyperparamètres de façon rigoureuse.
5. **Application web multi-pages Streamlit** réunissant l'exploration, l'entraînement et la
   prédiction.

---

## ⛓️ Le pipeline en un coup d'œil

```
Image téléversée
   │
   ▼
[ÉTAPE 1] Filtre OOD (auto-encodeur)  ──► score d'anomalie
   │                                        │ score ≥ seuil
   │ score < seuil (image connue)           ▼
   ▼                                   🚨 « Image inconnue » — ARRÊT
[ÉTAPE 2] Classification CNN ──► « Contusion (87 %) »
   │
   └──► Cas passés similaires (base vectorielle, top-K)
```

Chaque étape se **dégrade proprement** : si le classifieur, l'auto-encodeur ou la base
vectorielle n'est pas prêt, l'étape affiche un message d'information au lieu de planter.

---

## 🧱 Architecture du projet

```
core/                          Logique métier réutilisable (aucune dépendance à l'UI)
  config.py                    Chemins, constantes, hyperparamètres (source de vérité unique)
  data_processing.py           Chargement / exploration / découpage / augmentation, dataloaders
  model_utils.py               Construction, entraînement, évaluation, sauvegarde du CNN
  autoencoder.py               Garde-fou OOD : auto-encodeur + erreur de reconstruction + seuil
  image_similarity.py          Classifieur → extracteur de features → embeddings
  database.py                  Base vectorielle ChromaDB : indexation + recherche du plus proche
scripts/
  train_autoencoder.py         Entraîne + calibre + sauvegarde l'auto-encodeur OOD (L5)
  index_embeddings.py          Calcule les embeddings du dataset et remplit la base vectorielle
  run_mlflow.bat / .ps1        Lanceurs du serveur MLflow (Windows)
  run_all.bat                  Lanceur « tout-en-un » : MLflow + application Streamlit
app-streamlit/
  Home.py                      Page d'accueil + métriques clés
  pages/1_Dataset_Explorer.py  Distribution des classes + images d'exemple
  pages/2_Training.py          Entraîner un modèle depuis l'UI (journalisé dans MLflow)
  pages/3_Prediction.py        Téléversement → OOD → classification → cas similaires
notebooks/
  01_exploration.ipynb         Analyse exploratoire des données (EDA, livrable L2)
  02_evaluation.ipynb          Évaluation test : matrices de confusion, reports, erreurs (L5)
  03_autoencoder.ipynb         Auto-encodeur : reconstruction + détection d'anomalies OOD (L3/L5)
tests/                         Contrôles pytest
data/
  raw/<Classe>/*.jpg           Un sous-dossier par classe (les images)
models/                        Poids sauvegardés (*.pt) — ignoré par git
reports/                       Figures / rapports générés — ignoré par git
```

**Principe clé :** `core/` contient de la logique **pure et testable**, sans dépendance à
Streamlit. Les pages Streamlit et les scripts ne sont que de fins **appelants** de `core/`.

---

## ✅ Prérequis

- **Python 3.11 ou 3.12** (⚠️ **recommandé** — voir la note ci-dessous).
- ~2 Go d'espace disque (dépendances PyTorch incluses).
- **GPU NVIDIA optionnel** : l'entraînement utilise CUDA si disponible, sinon bascule
  automatiquement sur le CPU.

> ⚠️ **Note sur la version de Python.** Le projet fonctionne mieux sous **Python 3.11/3.12**.
> Sous **Python 3.14**, MLflow 3.14 échoue à démarrer (import cassé
> `importlib.abc.Traversable`, déplacé vers `importlib.resources.abc` en 3.14). Si vous
> devez rester en 3.14, voir la section [Dépannage](#-dépannage-faq).

---

## 📦 Installation

**Windows (PowerShell)** — recommandé :

```powershell
# 1. Créer et activer l'environnement virtuel (Python 3.12 conseillé)
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2. Installer les dépendances
pip install -r requirements.txt
pip install -r requirements_tests.txt   # pour exécuter les tests (optionnel)
```

**macOS / Linux** :

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -r requirements_tests.txt
```

---

## 📁 Jeu de données

Le jeu de données d'images de plaies est fourni **sur Moodle**. Téléchargez-le et
dézippez-le dans `data/raw/`, **un sous-dossier par classe** :

```
data/raw/
  Abrasions/       (~85 images)
  Bruises/         (~122 images)
  Burns/           (~59 images)
  Cut/             (~50 images)
  Ingrown_nails/   (~31 images)
  Laceration/      (~61 images)
  Stab_wound/      (~23 images)
```

Soit **~431 images réparties en 7 classes** (jeu **déséquilibré** — voir le notebook EDA).
**Ne jamais committer les images** (`data/raw/` est dans `.gitignore`).

---

## 🚀 Démarrage rapide (pour l'évaluation)

> Le chemin le plus court pour voir le projet tourner, une fois les
> [dépendances installées](#-installation) et le [dataset en place](#-jeu-de-données).

### Windows — en un clic

1. Placez le dataset dans `data/raw/` (voir ci-dessus).
2. **Double-cliquez sur `scripts\run_all.bat`.**
   → Lance le **serveur MLflow** (http://localhost:5000) *et* l'**application Streamlit**
   (http://localhost:8501).
3. Dans le navigateur, sur **http://localhost:8501** :
   - Page **« Dataset Explorer »** → visualiser la distribution et des exemples.
   - Page **« Training »** → entraîner un modèle (ex. `resnet50`, 30 époques). Il est
     sauvegardé dans `models/`.
   - Page **« Prediction »** → téléverser une image de plaie et dérouler le pipeline.
4. Ouvrez **http://localhost:5000** pour comparer les entraînements dans MLflow.

### En ligne de commande (multiplateforme)

```bash
# Terminal 1 — serveur MLflow (à démarrer AVANT d'entraîner)
mlflow server --host 127.0.0.1 --port 5000

# Terminal 2 — application Streamlit
streamlit run app-streamlit/Home.py
```

> ℹ️ **Important :** l'entraînement pointe l'URI de suivi vers `http://localhost:5000`
> (voir `core/config.py`). **Le serveur MLflow doit donc tourner avant de lancer un
> entraînement**, sinon la journalisation échoue.

---

## 🧭 Utilisation détaillée

### 1) Exploration des données (livrable L2)
- **Notebook** : `notebooks/01_exploration.ipynb` (EDA complète, en français : distribution,
  déséquilibre, exemples, aperçu des augmentations, conclusions).
- **UI** : page *Dataset Explorer*.

### 2) Entraînement d'un classifieur (livrables L3–L4, L6–L7)
- **UI** : page *Training* — choisir l'architecture, les époques, le taux d'apprentissage,
  le gel du backbone (transfer learning) et le rééquilibrage des classes. Chaque run est
  journalisé dans MLflow ; le meilleur modèle est sauvegardé dans `models/*.pt`.

### 3) Garde-fou OOD — auto-encodeur (livrable L5)
Un script prêt à l'emploi entraîne l'auto-encodeur, calibre son seuil d'anomalie, puis le
sauvegarde dans `models/autoencoder.pt` (repris automatiquement par la page *Prediction*) :

```bash
python scripts/train_autoencoder.py     
python scripts/train_autoencoder.py --epochs 40 --lr 5e-4 --percentile 97
```

> ℹ️ Comme pour les classifieurs, l'entraînement est journalisé dans MLflow : **démarrer le
> serveur MLflow avant** de lancer le script.

### 4) Indexation des embeddings — recherche de similarité (livrable L8)

```bash
python scripts/index_embeddings.py            # utilise le dernier models/*.pt
python scripts/index_embeddings.py --reset    # vide et reconstruit la collection
```

### 5) Prédiction (pipeline complet)
- **UI** : page *Prediction* — téléverser une image : **OOD → classification (top-3) →
  cas similaires**. Chaque étape se dégrade proprement si un composant manque.

---

## 🎛️ Entraînement recommandé

Réglages conseillés (jeu petit et déséquilibré → **transfer learning** avec backbone gelé
et **rééchantillonnage pondéré**) :

| Modèle | Taux d'apprentissage | Réglages communs |
|---|---|---|
| **resnet50** (baseline) | `1e-3` | Backbone **gelé** ✅ · Échantillonneur pondéré ✅ · **30 époques** (l'arrêt anticipé décide, patience = 7) |
| **efficientnet_b0** | `5e-4` | idem |
| **vgg16** | `1e-4` | idem |

**Plan d'expériences suggéré** (couvre L4 = ≥ 2 architectures, L6 = ≥ 4 runs MLflow) :
1. `resnet50` @ `1e-3` (gelé, pondéré)
2. `efficientnet_b0` @ `5e-4` (gelé, pondéré)
3. `vgg16` @ `1e-4` (gelé, pondéré)
4. Meilleur modèle **sans** échantillonneur pondéré → démontre l'impact du rééquilibrage
   sur les classes rares (à lire dans la matrice de confusion / le F1 par classe).

> ⚠️ Détails de l'UI : le curseur **« Batch size » est actuellement sans effet**
> (l'entraînement utilise toujours `config.BATCH_SIZE = 32`) ; le rééquilibrage passe
> **uniquement** par la case **« Weighted sampler »** — gardez-la **cochée**.

---

## 🧪 Tests

```bash
pytest
```

> Les tests sont pour l'instant des **squelettes** (`@pytest.mark.skip`) qui documentent le
> *contrat* attendu de chaque fonction (dimensions de sortie, gel du backbone, aller-retour
> sauvegarde/chargement, normalisation L2, etc.). Ils s'affichent donc comme **ignorés**,
> pas en échec.

