# Captures Protégé : étapes exactes (15 minutes)

Le cahier des charges demande l'ontologie « avec Protégé » et une capture. L'ontologie est générée par script
(`python -m src.ontology_builder`) ; il reste à l'ouvrir dans Protégé, à vérifier sa cohérence avec un raisonneur
et à faire 5 captures. Protégé est un logiciel de bureau : ces captures se font sur votre ordinateur.

## 1. Installer Protégé
1. Télécharger Protégé 5.6.4 (gratuit) : https://protege.stanford.edu → *Download* (version Windows, macOS ou Linux).
2. Décompresser et lancer `Protege.exe` (Windows) ou `Protégé.app` (macOS). Java est inclus.

## 2. Ouvrir l'ontologie
1. *File → Open…* → choisir `ontology/financial_ontology.owl` du projet.
2. Si Protégé demande de résoudre des imports manquants (liens FIBO), cliquer *No* / *Cancel* : les liens FIBO sont
   des `rdfs:seeAlso`, pas des imports.

## 3. Les 5 captures à faire (enregistrer dans `docs/captures/protege/`)
| N° | Où cliquer | Ce que la capture doit montrer | Nom du fichier |
|---|---|---|---|
| 1 | Onglet **Entities → Classes** ; déplier `owl:Thing`, `DomainEntity`, `ObservationEvent`, `AnalyticalArtifact`, `Event` | La hiérarchie : les 6 classes imposées (Company, Sector, Market, TradingSession, Prediction, PredictionModel) + Event (6 sous-classes), Explanation, ExplanationRule | `01_classes.png` |
| 2 | Onglet **Object properties** ; cliquer sur `BELONGS_TO` | Les relations, et pour `BELONGS_TO` son *Domain* (Company) et son *Range* (Sector) dans le panneau *Description* | `02_proprietes_objet.png` |
| 3 | Onglet **Individuals by class** (ou *Entities → Individuals*) ; cliquer sur `Session_AAPL_2025_04_03` | Un individu séance avec ses propriétés (close, rsi14, spxReturn…) et ses relations (IN_REGIME…) | `03_individu_seance.png` |
| 4 | Menu **Reasoner → HermiT** puis **Reasoner → Start reasoner** | Pas de message d'incohérence ; en bas à droite « Reasoner active » ; les classes inférées apparaissent en jaune | `04_raisonneur_coherent.png` |
| 5 | Menu **Window → Tabs → SWRLTab** | Les 12 règles SWRL de l'agent (R01_CHOC_MARCHE…), lisibles sous la forme `TradingSession(?s) ^ spxReturn(?s, ?x) ^ swrlb:lessThanOrEqual(?x, -0.02) -> suggestsCause(?s, R01_CHOC_MARCHE)` | `05_regles_swrl.png` |

Capture d'écran : `Windows + Maj + S` (Windows) ou `Cmd + Maj + 4` (macOS).

## 4. Bonus : faire raisonner les règles SWRL (Pellet)
HermiT vérifie la cohérence mais ne calcule pas les comparaisons numériques (`swrlb:lessThanOrEqual`).
Pour voir l'ontologie **déduire** les causes :
1. *File → Check for plugins…* → cocher **Pellet** → *Install*, puis redémarrer Protégé.
2. *Reasoner → Pellet* → *Start reasoner*.
3. Ouvrir l'individu `Session_AAPL_2025_04_03` : dans *Property assertions*, des lignes en jaune
   `suggestsCause R01_CHOC_MARCHE`, `R02_PEUR_VIX`, `R06_POLITIQUE_COMMERCIALE`, `R13_VOLUME_PANIQUE` apparaissent :
   ce sont des faits **déduits par les règles**, pas écrits à la main. C'est la meilleure capture pour le jury
   (`06_inference_pellet.png`).

Si Pellet n'est pas disponible dans votre version, la capture 5 (règles visibles) suffit.

## 5. Ce qu'il faut savoir dire à l'oral
- « L'ontologie est générée par un script Python (rdflib) pour être reproductible, puis vérifiée dans Protégé avec HermiT. »
- « Les règles de l'agent sont déclarées une seule fois (fichier TOML) et exportées dans l'ontologie comme individus
  `ExplanationRule` et comme règles SWRL. »
- « SHACL vérifie les données (types, bornes du RSI entre 0 et 100) ; le raisonneur vérifie la logique (classes disjointes). »
