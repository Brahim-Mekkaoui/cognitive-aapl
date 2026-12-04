# CHANGELOG v5 : agent explicatif sans LLM

## Objectif
Expliquer les chutes anormales d'Apple (AAPL) que les modèles ne prévoient pas, avec un raisonnement entièrement traçable : quelle donnée, quelle règle, quel poids. Aucun grand modèle de langage (LLM, *Large Language Model*) n'est utilisé.

## Ajouts
| Élément | Fichier | Rôle |
|---|---|---|
| Paquet agent | `src/explainer/` | 5 étapes : détecter, collecter, mesurer, raisonner, rédiger |
| Règles | `config/explanation_rules.toml` | 14 règles (familles marché, spécifique, contexte) |
| Événements | `data/events_calendar.csv` | 65 événements datés et sourcés (Fed, CPI, tarifs, Apple…) |
| Ontologie | `src/explainer/ontology_extension.py` | Classes `Event` (6 sous-classes), `Explanation`, `ExplanationRule` ; 12 règles en SWRL |
| Graphe | `src/explainer/graph_writer.py`, `knowledge_graph/explanation_queries.cypher` | Nœuds `Event`, `Explanation`, `ExplanationRule` ; relations `AFFECTS`, `EXPLAINS`, `CITES`, `USES_RULE`, `BASED_ON` |
| Tableau de bord | `dashboard/why_view.py` | 5e vue « Pourquoi ? » |
| Tests | `tests/test_explainer.py` | 10 tests (dont SHAP exact et graphe = CSV) |
| Documentation | `docs/Guide_Agent_Explicatif.md`, `docs/Captures_Protege_Etapes.md` | Guide pas à pas, étapes Protégé |
| Livrables | `Rapport_Final_AAPL_v5.docx/.pdf`, `Presentation_AAPL_v5.pptx/.pdf` | Rapport 12 sections et 18 diapositives |

## Résultats
- 65 chutes détectées (61 par le seuil −3 %, 4 par la VaR 95 % seule).
- Confiance : 40 élevée, 19 moyenne, 6 faible. 47 chutes n'ont pas d'événement dans le calendrier.
- Les faits lus dans Neo4j et dans les CSV sont identiques sur les 65 dates (test automatisé).
- Ontologie : 2 649 triplets, SHACL conforme. Graphe : 8 751 nœuds, 15 988 relations.

## Modifications de l'existant (compatibles)
- `src/ontology_builder.py` appelle la couche explicative (version 3.0.0).
- `knowledge_graph/import_graph.py` importe la couche explicative après l'import principal.
- `dashboard/app.py` : 5e vue ajoutée, les 4 vues existantes sont inchangées.
- `docs/Rapport_Final.md` réécrit avec les chiffres à jour (sections 6.1 à 6.3 corrigées).

## Limites connues
- Seuils et règles fixés à la main ; le bêta est fixe (calculé sur l'entraînement).
- Calendrier d'événements partiel ; une co-occurrence n'est pas une preuve de causalité.
- Les règles SWRL se chargent sans erreur, mais l'inférence par Pellet n'a pas été exécutée ici (incompatibilité Java) : à vérifier dans Protégé.
