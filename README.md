# Recherche d'information dans la littérature scientifique

Projet de Bureau d'Études (Data Science) : construction d'un moteur de recherche sémantique d'articles scientifiques, depuis le chargement des données jusqu'à l'évaluation du classement produit.

## Objectif

Étant donné une requête (un article scientifique), le système doit classer un ensemble de documents candidats afin de faire remonter en tête les articles réellement pertinents (cités par la requête).

Pour chaque requête du jeu de données :
- 5 documents sont des exemples positifs (articles effectivement cités) ;
- ~25 documents sont des exemples négatifs.

Le problème est donc formulé comme une tâche de **ranking / recherche d'information**, évaluée à l'aide de l'**AUC** (Area Under the ROC Curve), qui mesure la capacité du modèle à attribuer un score plus élevé aux documents pertinents qu'aux documents non pertinents.

## Jeu de données

Les données sont fournies sous forme de fichiers `.jsonl` / `.tsv` (issus d'un challenge Kaggle) :

| Fichier | Contenu |
|---|---|
| `corpus.jsonl` | ~25 657 articles scientifiques (id, titre, résumé, métadonnées de citation) |
| `queries.jsonl` | 1000 requêtes (articles dont on connaît les références) |
| `valid.tsv` | Jugements de pertinence (qrels) pour 700 requêtes — `query-id`, `corpus-id`, `score` |
| `sample_submission.csv` | Format attendu pour la soumission finale (paires requête/candidat à scorer) |

> Les données ne sont pas versionnées dans ce dépôt. Le notebook les charge depuis un zip stocké sur Google Drive (`dataset_BE2.zip`) monté dans Google Colab.

## Approche

Le notebook [`Pouvoir.ipynb`](Pouvoir.ipynb) explore plusieurs familles de méthodes, de la plus simple à la plus élaborée :

### 1. Représentations lexicales (baseline)
- **Bag-of-Words (Count Vectorizer)** avec tokenisation + stemming (Porter Stemmer) et suppression des stop-words.
- **TF-IDF** sur les titres des articles.
- Scoring par similarité cosinus entre le vecteur de la requête et ceux des candidats.

### 2. Représentation sémantique par embeddings (Sentence-BERT)
- Encodage dense des titres via le modèle pré-entraîné `all-MiniLM-L6-v2` (`sentence-transformers`).
- Recherche dense (*dense retrieval*) par similarité cosinus entre embeddings normalisés.
- Mise en cache des embeddings du corpus sur disque (pickle, écriture atomique) pour éviter de les recalculer.

### 3. Analyse exploratoire thématique (LDA)
- Latent Dirichlet Allocation sur le corpus (titre + texte) pour identifier des thématiques latentes (ex. robotique/contrôle, data/analyse, réseaux sociaux, sécurité des systèmes, antennes/médical, apprentissage/vision).
- Visualisations : heatmap document × topic, histogramme des topics dominants.
- Étape purement exploratoire, non utilisée dans le score final.

### 4. Modélisation en graphe + score hybride (approche finale)
- Construction d'un **graphe orienté de citations** (`networkx`) : articles et requêtes en nœuds, arêtes *citant → cité*.
- Calcul d'un **Personalized PageRank** par requête (vecteur de téléportation centré sur la requête) pour capturer la proximité topologique dans le graphe de citations.
- **Score hybride** combinant similarité sémantique (Sentence-BERT) et score structurel (PageRank personnalisé, normalisé localement par requête) :

  ```
  score = weight_sim * similarité_cosinus + (1 - weight_sim) * lambda_ppr * pagerank_normalisé
  ```

- Génération du fichier de soumission (`submission_final.csv`) à partir de `sample_submission.csv`.

## Résultats (AUC)

| Méthode | AUC |
|---|---|
| Bag-of-Words (Count) | 0.7419 |
| TF-IDF | 0.7452 |
| Sentence-BERT (dense retrieval) | 0.9586 |
| **Hybride (SBERT + Personalized PageRank)** | **0.9768** |

L'approche hybride combinant sémantique et structure du graphe de citations obtient les meilleures performances.

## Structure du dépôt

```
.
├── Pouvoir.ipynb   # Notebook principal (toutes les étapes ci-dessus)
└── README.md
```

## Prérequis

Le notebook a été développé et exécuté sur **Google Colab** (montage de Google Drive pour l'accès aux données).

Principales dépendances Python :

```
sentence-transformers
scikit-learn
networkx
pandas
numpy
scipy
matplotlib
nltk
```

Installation rapide :

```bash
pip install sentence-transformers scikit-learn networkx pandas numpy scipy matplotlib nltk
```

## Utilisation

1. Ouvrir `Pouvoir.ipynb` dans Google Colab (ou Jupyter).
2. Placer/monter le jeu de données (`dataset_BE2.zip` contenant `corpus.jsonl`, `queries.jsonl`, `valid.tsv`, `sample_submission.csv`).
3. Adapter le chemin `zip_path` (et les chemins d'extraction) si nécessaire.
4. Exécuter les cellules dans l'ordre :
   - chargement des données,
   - baselines lexicales (Count / TF-IDF) + évaluation AUC,
   - embeddings Sentence-BERT + évaluation AUC,
   - (optionnel) analyse thématique LDA,
   - construction du graphe de citations, Personalized PageRank, score hybride, génération de la soumission.

## Conclusion

Ce notebook illustre la progression d'un moteur de recherche d'information, des méthodes lexicales classiques (TF-IDF) aux méthodes sémantiques par embeddings, jusqu'à une approche hybride combinant sémantique et structure du graphe de citations, qui offre les meilleures performances (AUC ≈ 0.977). Les pistes d'amélioration incluent l'exploitation du résumé (abstract) en plus du titre, le fine-tuning du modèle d'embeddings, et l'optimisation des poids du score hybride.
