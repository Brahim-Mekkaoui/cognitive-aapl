"""Couche 4 : Ontologie financière OWL 2 alignée FIBO, mapping Neo4j documenté et validation SHACL."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
from pyshacl import validate as shacl_validate
from rdflib import BNode, Graph, Literal, Namespace, OWL, RDF, RDFS, URIRef, XSD
from rdflib.collection import Collection

FIN = Namespace("http://www.semanticweb.org/financial-cognitive-system/ontology#")
FIBO_ORG = "https://spec.edmcouncil.org/fibo/ontology/FND/Organizations/FormalOrganizations/FormalOrganization"
FIBO_EQ = "https://spec.edmcouncil.org/fibo/ontology/SEC/Equities/EquityInstruments/ListedShare"
FIBO_IDX = "https://spec.edmcouncil.org/fibo/ontology/IND/MarketIndices/BasketIndices/EquityIndex"
FIBO_VOL = "https://spec.edmcouncil.org/fibo/ontology/IND/Indicators/Indicators/Volatility"
SH = Namespace("http://www.w3.org/ns/shacl#")

# Correspondance entre les noms OWL et les propriétés Neo4j
OWL_NEO4J_PROPERTY_MAPPING = [
    {"owl_property": "sessionId", "neo4j_label": "TradingSession", "neo4j_property": "sessionId", "type": "xsd:string"},
    {"owl_property": "rsi14", "neo4j_label": "TradingSession", "neo4j_property": "RSI", "type": "xsd:double"},
    {"owl_property": "volatility20", "neo4j_label": "TradingSession", "neo4j_property": "volatility", "type": "xsd:double"},
    {"owl_property": "highLowRange", "neo4j_label": "TradingSession", "neo4j_property": "highLowRange", "type": "xsd:double"},
    {"owl_property": "closeSma20Ratio", "neo4j_label": "TradingSession", "neo4j_property": "closeSma20Ratio", "type": "xsd:double"},
    {"owl_property": "garmanKlassVol", "neo4j_label": "TradingSession", "neo4j_property": "garmanKlassVol", "type": "xsd:double"},
    {"owl_property": "relativeVolume", "neo4j_label": "TradingSession", "neo4j_property": "relativeVolume", "type": "xsd:double"},
    {"owl_property": "predictionId", "neo4j_label": "Prediction", "neo4j_property": "predictionId", "type": "xsd:string"},
    {"owl_property": "actualReturn", "neo4j_label": "Prediction", "neo4j_property": "actualReturn", "type": "xsd:double"},
    {"owl_property": "split", "neo4j_label": "Prediction", "neo4j_property": "split", "type": "xsd:string"},
    {"owl_property": "isSelected", "neo4j_label": "PredictionModel", "neo4j_property": "isSelected", "type": "xsd:boolean"},
    {"owl_property": "isDegenerate", "neo4j_label": "PredictionModel", "neo4j_property": "isDegenerate", "type": "xsd:boolean"},
]


def build_shacl_shapes(output_ttl: Path = Path("ontology/financial_shapes.ttl")) -> Graph:
    """Construit le graphe SHACL vérifiant contraintes de cardinalité, types et bornes métier."""
    sg = Graph()
    sg.bind("sh", SH)
    sg.bind("fin", FIN)
    sg.bind("xsd", XSD)

    # 1. Company shape : ticker + companyName + BELONGS_TO Sector + LISTED_ON Market
    c_shape = FIN.CompanyShape
    sg.add((c_shape, RDF.type, SH.NodeShape))
    sg.add((c_shape, SH.targetClass, FIN.Company))
    for prop, dtype, min_c in [("ticker", XSD.string, 1), ("companyName", XSD.string, 1)]:
        bn = BNode()
        sg.add((c_shape, SH.property, bn))
        sg.add((bn, SH.path, FIN[prop]))
        sg.add((bn, SH.datatype, dtype))
        sg.add((bn, SH.minCount, Literal(min_c)))
    for obj_p, target_cls in [("BELONGS_TO", "Sector"), ("LISTED_ON", "Market")]:
        bn = BNode()
        sg.add((c_shape, SH.property, bn))
        sg.add((bn, SH.path, FIN[obj_p]))
        sg.add((bn, SH["class"], FIN[target_cls]))
        sg.add((bn, SH.minCount, Literal(1)))

    # 2. TradingSession shape : close > 0, rsi14 in [0, 100], volume >= 0, sessionId unique-pattern
    ts_shape = FIN.TradingSessionShape
    sg.add((ts_shape, RDF.type, SH.NodeShape))
    sg.add((ts_shape, SH.targetClass, FIN.TradingSession))
    for prop, dtype in [
        ("sessionId", XSD.string),
        ("date", XSD.date),
        ("close", XSD.double),
        ("volume", XSD.long),
        ("rsi14", XSD.double),
        ("volatility20", XSD.double),
    ]:
        bn = BNode()
        sg.add((ts_shape, SH.property, bn))
        sg.add((bn, SH.path, FIN[prop]))
        sg.add((bn, SH.datatype, dtype))
        sg.add((bn, SH.minCount, Literal(1)))
        if prop == "close":
            sg.add((bn, SH.minExclusive, Literal(0.0, datatype=XSD.double)))
        elif prop == "rsi14":
            sg.add((bn, SH.minInclusive, Literal(0.0, datatype=XSD.double)))
            sg.add((bn, SH.maxInclusive, Literal(100.0, datatype=XSD.double)))
        elif prop == "volatility20":
            sg.add((bn, SH.minInclusive, Literal(0.0, datatype=XSD.double)))

    # 3. Prediction shape : 1 GENERATED_BY PredictionModel + actualReturn + split
    p_shape = FIN.PredictionShape
    sg.add((p_shape, RDF.type, SH.NodeShape))
    sg.add((p_shape, SH.targetClass, FIN.Prediction))
    bn_gen = BNode()
    sg.add((p_shape, SH.property, bn_gen))
    sg.add((bn_gen, SH.path, FIN.GENERATED_BY))
    sg.add((bn_gen, SH["class"], FIN.PredictionModel))
    sg.add((bn_gen, SH.minCount, Literal(1)))
    sg.add((bn_gen, SH.maxCount, Literal(1)))
    for prop, dtype in [("predictionId", XSD.string), ("predictedReturn", XSD.double), ("split", XSD.string)]:
        bn = BNode()
        sg.add((p_shape, SH.property, bn))
        sg.add((bn, SH.path, FIN[prop]))
        sg.add((bn, SH.datatype, dtype))
        sg.add((bn, SH.minCount, Literal(1)))

    output_ttl.parent.mkdir(parents=True, exist_ok=True)
    sg.serialize(destination=str(output_ttl), format="turtle", encoding="utf-8")
    return sg


def _validate_logical_axioms(g: Graph) -> dict:
    """Vérifie programmatiquement les axiomes OWL (disjonction des classes, réflexivité/symétrie NEXT_SESSION)."""
    core = ["Company", "Sector", "Market", "TradingSession", "Prediction", "PredictionModel"]
    class_members = {c: set(g.subjects(RDF.type, FIN[c])) for c in core}
    disjoint_violations = []
    for i, c1 in enumerate(core):
        for c2 in core[i + 1 :]:
            overlap = class_members[c1].intersection(class_members[c2])
            if overlap:
                disjoint_violations.append((c1, c2, [str(x) for x in overlap]))

    # Vérifier NEXT_SESSION : irréflexive & asymétrique & fonctionnelle
    next_edges = list(g.triples((None, FIN.NEXT_SESSION, None)))
    self_loops = [str(s) for s, _, o in next_edges if s == o]
    edge_pairs = {(s, o) for s, _, o in next_edges}
    symmetry_violations = [str(s) for (s, o) in edge_pairs if (o, s) in edge_pairs]
    out_deg: dict[str, int] = {}
    for s, _, _ in next_edges:
        out_deg[str(s)] = out_deg.get(str(s), 0) + 1
    functional_violations = [k for k, v in out_deg.items() if v > 1]

    return {
        "disjoint_violations": disjoint_violations,
        "next_session_self_loops": self_loops,
        "next_session_symmetry_violations": symmetry_violations,
        "next_session_functional_violations": functional_violations,
        "axioms_consistent": not (
            disjoint_violations or self_loops or symmetry_violations or functional_violations
        ),
    }



_OWL_SECTIONS = (
    ("Annotation properties", OWL.AnnotationProperty),
    ("Object properties", OWL.ObjectProperty),
    ("Data properties", OWL.DatatypeProperty),
    ("Classes", OWL.Class),
    ("Individuals", OWL.NamedIndividual),
)


def _owl_block(g: Graph, root) -> str:
    """Sérialise un sujet et ses nœuds anonymes en RDF/XML, sans l'enveloppe rdf:RDF."""
    sub = Graph()
    for prefix, ns in g.namespaces():
        sub.bind(prefix, ns, override=True, replace=True)
    todo, seen = [root], set()
    while todo:
        node = todo.pop()
        if node in seen:
            continue
        seen.add(node)
        for s, p, o in g.triples((node, None, None)):
            sub.add((s, p, o))
            if isinstance(o, BNode):
                todo.append(o)
    # Les listes RDF (règles SWRL, disjonctions) contiennent des littéraux que pretty-xml ne sait pas écrire.
    fmt = "xml" if (None, RDF.first, None) in sub else "pretty-xml"
    xml = sub.serialize(format=fmt)
    body = xml.split(">", 2)[2] if xml.startswith("<?xml") else xml
    body = body[body.index(">") + 1:] if body.lstrip().startswith("<rdf:RDF") else body
    body = body.rsplit("</rdf:RDF>", 1)[0]
    return "\n".join(line for line in body.strip("\n").splitlines() if line.strip())


def write_owl(g: Graph, path: Path) -> None:
    """Écrit l'ontologie en RDF/XML, entités regroupées par catégorie et triées (même présentation que Protégé)."""
    head = g.serialize(format="pretty-xml")
    opening = head[head.index("<rdf:RDF"):]
    opening = opening[: opening.index(">") + 1]
    base = str(FIN).rstrip("#")
    opening = opening.replace("<rdf:RDF", f'<rdf:RDF\n   xml:base="{base}"', 1)

    referenced = {o for o in g.objects() if isinstance(o, BNode)}
    placed: set = set()
    parts = ['<?xml version="1.0" encoding="utf-8"?>', opening, ""]

    for onto in sorted(g.subjects(RDF.type, OWL.Ontology)):
        parts += [_owl_block(g, onto), ""]
        placed.add(onto)

    def section(title: str, subjects) -> None:
        subjects = [s for s in subjects if s not in placed]
        if not subjects:
            return
        bar = "/" * 72
        parts.extend([f"    <!-- {bar}", f"    //", f"    // {title}", f"    //", f"    {bar} -->", ""])
        for s in subjects:
            placed.add(s)
            if isinstance(s, URIRef):
                parts.append(f"    <!-- {s} -->")
            parts.extend([_owl_block(g, s), ""])

    for title, rdf_type in _OWL_SECTIONS:
        section(title, sorted(s for s in g.subjects(RDF.type, rdf_type) if isinstance(s, URIRef)))
    section("Other entities", sorted({s for s in g.subjects() if isinstance(s, URIRef)}))
    free = [s for s in set(g.subjects()) if isinstance(s, BNode) and s not in referenced]
    section("General axioms", sorted((s for s in free if (s, RDF.type, URIRef("http://www.w3.org/2003/11/swrl#Imp")) not in g), key=str))
    section("Rules", sorted((s for s in free if (s, RDF.type, URIRef("http://www.w3.org/2003/11/swrl#Imp")) in g), key=lambda b: str(sorted(g.predicate_objects(b)))))

    parts.append("</rdf:RDF>")
    path.write_text("\n".join(parts) + "\n", encoding="utf-8")


def build_financial_ontology(
    output_owl: Path = Path("ontology/financial_ontology.owl"),
    prepared_csv: Path = Path("data/stock_AAPL_prepared.csv"),
    predictions_csv: Path = Path("models/predictions_history.csv"),
    summary_json: Path = Path("models/modeling_summary.json"),
    eda_json: Path = Path("data/eda_report.json"),
    shacl_ttl: Path = Path("ontology/financial_shapes.ttl"),
    validation_json: Path = Path("ontology/ontology_validation_report.json"),
) -> Graph:
    """Écrit l'ontologie OWL 2 alignée FIBO et ses formes SHACL, puis valide l'ensemble."""
    g = Graph()
    g.bind("owl", OWL)
    g.bind("rdf", RDF)
    g.bind("rdfs", RDFS)
    g.bind("xsd", XSD)
    g.bind("", FIN)

    ontology_uri = FIN[""].toPython().rstrip("#")
    onto_ref = URIRef(ontology_uri)
    g.add((onto_ref, RDF.type, OWL.Ontology))
    g.add((onto_ref, RDFS.label, Literal("Financial Cognitive System Ontology", lang="en")))
    g.add(
        (
            onto_ref,
            RDFS.comment,
            Literal(
                "Ontologie OWL 2 alignée FIBO modélisant entreprises cotées, indices, événements de marché, "
                "régimes de volatilité, séances boursières, modèles prédictifs et prédictions.",
                lang="fr",
            ),
        )
    )
    g.add((onto_ref, OWL.versionInfo, Literal("1.0.0")))

    # --- Super-classes + 6 classes obligatoires + extension sémantique ---
    super_classes = {
        "DomainEntity": ("Entité structurelle du domaine financier.", None),
        "ObservationEvent": ("Événement temporel d'observation sur les marchés.", None),
        "AnalyticalArtifact": ("Artefact analytique issu de la modélisation prédictive.", None),
        "MarketRegime": ("Régime de volatilité ou de dynamique de marché.", FIBO_VOL),
        "MarketEvent": ("Événement financier daté (résultats trimestriels ou choc macro).", None),
    }
    for cls_name, (desc, fibo_ref) in super_classes.items():
        cls = FIN[cls_name]
        g.add((cls, RDF.type, OWL.Class))
        g.add((cls, RDFS.comment, Literal(desc, lang="fr")))
        if fibo_ref:
            g.add((cls, RDFS.seeAlso, URIRef(fibo_ref)))

    core_classes = {
        "Company": ("DomainEntity", "Entreprise cotée en bourse", FIBO_ORG),
        "Sector": ("DomainEntity", "Secteur économique", None),
        "Market": ("DomainEntity", "Marché financier", None),
        "TradingSession": ("ObservationEvent", "Séance boursière", FIBO_EQ),
        "Prediction": ("AnalyticalArtifact", "Résultat d'une prédiction de rendement ou volatilité", None),
        "PredictionModel": ("AnalyticalArtifact", "Modèle statistique, économétrique ou ML", None),
    }
    for cls_name, (parent, desc, fibo_ref) in core_classes.items():
        cls = FIN[cls_name]
        g.add((cls, RDF.type, OWL.Class))
        g.add((cls, RDFS.subClassOf, FIN[parent]))
        g.add((cls, RDFS.comment, Literal(desc, lang="fr")))
        if fibo_ref:
            g.add((cls, RDFS.seeAlso, URIRef(fibo_ref)))

    # Extension multi-entités : BenchmarkIndex & sous-classes de PredictionModel & MarketEvent
    g.add((FIN.BenchmarkIndex, RDF.type, OWL.Class))
    g.add((FIN.BenchmarkIndex, RDFS.subClassOf, FIN.DomainEntity))
    g.add((FIN.BenchmarkIndex, RDFS.seeAlso, URIRef(FIBO_IDX)))
    g.add((FIN.BenchmarkIndex, RDFS.comment, Literal("Indice de référence ou indice de volatilité (SPY, QQQ, VIX)", lang="fr")))

    for ev_sub, desc in [
        ("EarningsAnnouncement", "Publication trimestrielle de résultats financiers (EPS)."),
        ("MacroMarketShock", "Choc systémique de marché reflété sur SPY/QQQ/VIX."),
    ]:
        g.add((FIN[ev_sub], RDF.type, OWL.Class))
        g.add((FIN[ev_sub], RDFS.subClassOf, FIN.MarketEvent))
        g.add((FIN[ev_sub], RDFS.comment, Literal(desc, lang="fr")))

    model_subclasses = {
        "BaselineModel": "Modèle de référence minimal (zéro, moyenne historique, AR(1)).",
        "LinearModel": "Modèle linéaire ou régularisé (OLS, Ridge, Lasso, ElasticNet).",
        "EnsembleModel": "Modèle d'ensemble non linéaire (Random Forest, LightGBM).",
        "EconometricVolatilityModel": "Modèle économétrique de volatilité (HAR, GARCH(1,1)).",
    }
    for sub_name, desc in model_subclasses.items():
        sub = FIN[sub_name]
        g.add((sub, RDF.type, OWL.Class))
        g.add((sub, RDFS.subClassOf, FIN.PredictionModel))
        g.add((sub, RDFS.comment, Literal(desc, lang="fr")))

    # Disjonction stricte des 6 classes principales
    disjoint_node = BNode()
    g.add((disjoint_node, RDF.type, OWL.AllDisjointClasses))
    members_list = BNode()
    Collection(g, members_list, [FIN[c] for c in core_classes])
    g.add((disjoint_node, OWL.members, members_list))

    # --- 6 Propriétés d'objet obligatoires + relations d'extension ---
    object_properties = [
        ("BELONGS_TO", "Company", "Sector", "Appartenance à un secteur", [OWL.FunctionalProperty]),
        ("LISTED_ON", "Company", "Market", "Cotation sur un marché", []),
        ("HAS_SESSION", "Company", "TradingSession", "Possède des séances", [OWL.InverseFunctionalProperty]),
        (
            "NEXT_SESSION",
            "TradingSession",
            "TradingSession",
            "Séance suivante",
            [OWL.FunctionalProperty, OWL.InverseFunctionalProperty, OWL.AsymmetricProperty, OWL.IrreflexiveProperty],
        ),
        ("HAS_PREDICTION", "TradingSession", "Prediction", "Prédiction associée", []),
        ("GENERATED_BY", "Prediction", "PredictionModel", "Modèle générateur", [OWL.FunctionalProperty]),
        # Relations d'extension sémantique multi-entités
        ("CO_MOVES_WITH", "Company", "Company", "Co-évolution boursière avec un pair sectoriel", [OWL.SymmetricProperty]),
        ("BENCHMARKED_AGAINST", "Company", "BenchmarkIndex", "Indice de référence boursier", []),
        ("IN_REGIME", "TradingSession", "MarketRegime", "Régime de volatilité associé à la séance", []),
        ("TRIGGERED_BY", "TradingSession", "MarketEvent", "Événement explicatif associé à un mouvement extrême", []),
    ]
    for prop_name, domain_cls, range_cls, desc, extra_types in object_properties:
        prop = FIN[prop_name]
        g.add((prop, RDF.type, OWL.ObjectProperty))
        for t in extra_types:
            g.add((prop, RDF.type, t))
        g.add((prop, RDFS.domain, FIN[domain_cls]))
        g.add((prop, RDFS.range, FIN[range_cls]))
        g.add((prop, RDFS.comment, Literal(desc, lang="fr")))

    # --- Propriétés de données alignées OWL <-> Neo4j ---
    data_properties = [
        ("sessionId", "TradingSession", XSD.string, "Identifiant unique (mappé Neo4j TradingSession.sessionId)"),
        ("date", "TradingSession", XSD.date, "Date de la séance boursière"),
        ("open", "TradingSession", XSD.double, "Prix d'ouverture ajusté"),
        ("high", "TradingSession", XSD.double, "Prix maximal de la séance"),
        ("low", "TradingSession", XSD.double, "Prix minimal de la séance"),
        ("close", "TradingSession", XSD.double, "Prix de clôture ajusté"),
        ("volume", "TradingSession", XSD.long, "Volume des transactions"),
        ("return", "TradingSession", XSD.double, "Rendement quotidien"),
        ("sma7", "TradingSession", XSD.double, "Moyenne mobile sur 7 séances"),
        ("sma20", "TradingSession", XSD.double, "Moyenne mobile sur 20 séances"),
        ("rsi14", "TradingSession", XSD.double, "RSI 14 séances (mappé Neo4j TradingSession.RSI)"),
        ("volatility20", "TradingSession", XSD.double, "Volatilité 20j (mappé Neo4j TradingSession.volatility)"),
        ("highLowRange", "TradingSession", XSD.double, "Amplitude relative (High-Low)/Close"),
        ("closeSma20Ratio", "TradingSession", XSD.double, "Écart relatif stationnaire Close/SMA_20 - 1"),
        ("garmanKlassVol", "TradingSession", XSD.double, "Estimateur de volatilité Garman-Klass 20j"),
        ("relativeVolume", "TradingSession", XSD.double, "Volume relatif logarithmique vs MA20"),
        # Prediction
        ("predictionId", "Prediction", XSD.string, "Identifiant unique de la prédiction (mappé Neo4j Prediction.predictionId)"),
        ("predictedReturn", "Prediction", XSD.double, "Rendement prédit pour la séance suivante"),
        ("actualReturn", "Prediction", XSD.double, "Rendement réel observé à la séance cible"),
        ("predictedVolatility", "Prediction", XSD.double, "Volatilité prédite |Return(t+1)|"),
        ("actualAbsReturn", "Prediction", XSD.double, "Amplitude absolue réalisée |Return(t+1)|"),
        ("predictionDate", "Prediction", XSD.date, "Date d'émission de la prédiction"),
        ("targetDate", "Prediction", XSD.date, "Date cible de la séance prédite"),
        ("split", "Prediction", XSD.string, "Sous-ensemble chronologique (validation ou test)"),
        # PredictionModel
        ("modelName", "PredictionModel", XSD.string, "Nom du modèle prédictif"),
        ("evaluationMetric", "PredictionModel", XSD.string, "Résumé des métriques d'évaluation"),
        ("isSelected", "PredictionModel", XSD.boolean, "Indique si le modèle est retenu sur validation"),
        ("isDegenerate", "PredictionModel", XSD.boolean, "Modèle appris dont la prévision est constante (équivalent à une baseline)"),
        ("valRmse", "PredictionModel", XSD.double, "RMSE sur validation"),
        ("testRmse", "PredictionModel", XSD.double, "RMSE sur test"),
        ("testR2", "PredictionModel", XSD.double, "R² sur test"),
        # Company / Sector / Market / BenchmarkIndex / MarketRegime / MarketEvent
        ("ticker", "Company", XSD.string, "Symbole boursier"),
        ("companyName", "Company", XSD.string, "Raison sociale"),
        ("sectorName", "Sector", XSD.string, "Nom du secteur économique"),
        ("marketName", "Market", XSD.string, "Nom du marché financier"),
        ("regimeName", "MarketRegime", XSD.string, "Libellé du régime de volatilité"),
        ("eventDate", "MarketEvent", XSD.date, "Date de l'événement financier"),
        ("eventType", "MarketEvent", XSD.string, "Catégorie d'événement"),
        ("surprisePct", "MarketEvent", XSD.double, "Surprise EPS en pourcentage"),
    ]
    for prop_name, domain_cls, xsd_type, desc in data_properties:
        prop = FIN[prop_name]
        g.add((prop, RDF.type, OWL.DatatypeProperty))
        g.add((prop, RDFS.domain, FIN[domain_cls]))
        g.add((prop, RDFS.range, xsd_type))
        g.add((prop, RDFS.comment, Literal(desc, lang="fr")))

    # --- Individus Structurels : Entreprises, Secteurs, Marchés, Benchmarks & Régimes ---
    tech = FIN.Technology
    g.add((tech, RDF.type, OWL.NamedIndividual))
    g.add((tech, RDF.type, FIN.Sector))
    g.add((tech, FIN.sectorName, Literal("Technology", datatype=XSD.string)))

    nasdaq = FIN.NASDAQ
    g.add((nasdaq, RDF.type, OWL.NamedIndividual))
    g.add((nasdaq, RDF.type, FIN.Market))
    g.add((nasdaq, FIN.marketName, Literal("NASDAQ", datatype=XSD.string)))

    nyse_arca = FIN.NYSE_Arca
    g.add((nyse_arca, RDF.type, OWL.NamedIndividual))
    g.add((nyse_arca, RDF.type, FIN.Market))
    g.add((nyse_arca, FIN.marketName, Literal("NYSE Arca", datatype=XSD.string)))

    for sym, uri_name, cname in [
        ("AAPL", "AppleInc", "Apple Inc."),
        ("MSFT", "MicrosoftCorp", "Microsoft Corporation"),
        ("NVDA", "NvidiaCorp", "NVIDIA Corporation"),
    ]:
        comp = FIN[uri_name]
        g.add((comp, RDF.type, OWL.NamedIndividual))
        g.add((comp, RDF.type, FIN.Company))
        g.add((comp, FIN.ticker, Literal(sym, datatype=XSD.string)))
        g.add((comp, FIN.companyName, Literal(cname, datatype=XSD.string)))
        g.add((comp, FIN.BELONGS_TO, tech))
        g.add((comp, FIN.LISTED_ON, nasdaq))

    g.add((FIN.AppleInc, FIN.CO_MOVES_WITH, FIN.MicrosoftCorp))
    g.add((FIN.AppleInc, FIN.CO_MOVES_WITH, FIN.NvidiaCorp))

    for idx_uri, idx_name in [("SPY", "SPY"), ("QQQ", "QQQ"), ("VIX", "^VIX")]:
        b = FIN[idx_uri]
        g.add((b, RDF.type, OWL.NamedIndividual))
        g.add((b, RDF.type, FIN.BenchmarkIndex))
        g.add((b, RDFS.label, Literal(idx_name, datatype=XSD.string)))
        g.add((FIN.AppleInc, FIN.BENCHMARKED_AGAINST, b))

    for reg_uri, r_label in [
        ("HighVolRegime", "Haute volatilité (>= Q90)"),
        ("NormalVolRegime", "Volatilité normale (< Q90)"),
    ]:
        r = FIN[reg_uri]
        g.add((r, RDF.type, OWL.NamedIndividual))
        g.add((r, RDF.type, FIN.MarketRegime))
        g.add((r, FIN.regimeName, Literal(r_label, datatype=XSD.string)))

    # --- Individus Modèles ---
    model_specs = [
        ("Zero_Baseline", "ZeroBaselineModel", FIN.BaselineModel),
        ("Historical_Mean", "HistoricalMeanModel", FIN.BaselineModel),
        ("AR1_Benchmark", "AR1BenchmarkModel", FIN.BaselineModel),
        ("Linear_Regression", "LinearRegressionModel", FIN.LinearModel),
        ("Ridge", "RidgeModel", FIN.LinearModel),
        ("Lasso", "LassoModel", FIN.LinearModel),
        ("ElasticNet", "ElasticNetModel", FIN.LinearModel),
        ("Random_Forest", "RandomForestModel", FIN.EnsembleModel),
        ("LightGBM", "LightGBMModel", FIN.EnsembleModel),
        ("HAR_Model", "HARVolatilityModel", FIN.EconometricVolatilityModel),
        ("GARCH_1_1", "GARCHVolatilityModel", FIN.EconometricVolatilityModel),
    ]
    summary_data = json.loads(summary_json.read_text(encoding="utf-8")) if summary_json.exists() else {}
    selected_name = summary_data.get("selected_model_statistical") or summary_data.get("selected_model_on_validation", "Historical_Mean")
    metrics_dict = summary_data.get("metrics", {})
    vol_dict = summary_data.get("volatility_prediction", {})
    degenerate = dict(summary_data.get("degenerate_models") or {})
    preds_csv = summary_json.parent / "predictions_history.csv"
    if preds_csv.exists():
        from src.modeling import detect_constant_models

        df_p = pd.read_csv(preds_csv)
        degenerate.update(detect_constant_models(df_p[[m for m, *_ in model_specs if m in df_p.columns]]))

    model_uri_map: dict[str, URIRef] = {}
    for m_key, m_local, m_cls in model_specs:
        m_uri = FIN[m_local]
        model_uri_map[m_key] = m_uri
        g.add((m_uri, RDF.type, OWL.NamedIndividual))
        g.add((m_uri, RDF.type, m_cls))
        g.add((m_uri, FIN.modelName, Literal(m_key, datatype=XSD.string)))
        g.add((m_uri, FIN.isSelected, Literal(bool(m_key == selected_name), datatype=XSD.boolean)))
        g.add((m_uri, FIN.isDegenerate, Literal(m_key in degenerate, datatype=XSD.boolean)))
        if m_key in degenerate:
            g.add((m_uri, RDFS.comment, Literal(f"Modèle dégénéré : {degenerate[m_key]}.", lang="fr")))
        m_info = metrics_dict.get(m_key) or vol_dict.get(m_key)
        if m_info:
            val_m = m_info.get("validation", {})
            test_m = m_info.get("test", {})
            g.add(
                (
                    m_uri,
                    FIN.evaluationMetric,
                    Literal(
                        f"Val RMSE={val_m.get('rmse', 0):.6f} | Test RMSE={test_m.get('rmse', 0):.6f}, R2={test_m.get('r2', 0):+.4f}",
                        datatype=XSD.string,
                    ),
                )
            )
            g.add((m_uri, FIN.valRmse, Literal(float(val_m.get("rmse", 0.0)), datatype=XSD.double)))
            g.add((m_uri, FIN.testRmse, Literal(float(test_m.get("rmse", 0.0)), datatype=XSD.double)))
            g.add((m_uri, FIN.testR2, Literal(float(test_m.get("r2", 0.0)), datatype=XSD.double)))
        else:
            g.add((m_uri, FIN.evaluationMetric, Literal("Référence méthodologique", datatype=XSD.string)))

    # --- Individus Événements vérifiés (depuis eda_report.json) & 10 dernières séances + prédictions ---
    eda_data = json.loads(eda_json.read_text(encoding="utf-8")) if eda_json.exists() else {}
    events_by_date: dict[str, URIRef] = {}
    for ev in eda_data.get("verified_outliers", []):
        d_str = ev["date"]
        ev_uri = FIN[f"Event_AAPL_{d_str.replace('-', '_')}"]
        ev_cls = FIN.EarningsAnnouncement if "Résultats" in ev["category"] else FIN.MacroMarketShock
        g.add((ev_uri, RDF.type, OWL.NamedIndividual))
        g.add((ev_uri, RDF.type, ev_cls))
        g.add((ev_uri, FIN.eventDate, Literal(d_str, datatype=XSD.date)))
        g.add((ev_uri, FIN.eventType, Literal(ev["category"], datatype=XSD.string)))
        if ev.get("earnings_surprise_pct") is not None:
            g.add((ev_uri, FIN.surprisePct, Literal(float(ev["earnings_surprise_pct"]), datatype=XSD.double)))
        events_by_date[d_str] = ev_uri

    if prepared_csv.exists() and predictions_csv.exists():
        df_prep = pd.read_csv(prepared_csv)
        df_pred = pd.read_csv(predictions_csv)
        vol_q90 = float(df_prep["Volatility_20"].quantile(0.90))

        # 10 dernières séances consécutives de test (chaîne NEXT_SESSION stricte)
        sample_preds = df_pred.tail(10)
        prev_session_uri = None
        for _, prow in sample_preds.iterrows():
            d_str = str(prow["Date"])
            s_rows = df_prep[df_prep["Date"] == d_str]
            if s_rows.empty:
                continue
            srow = s_rows.iloc[0]
            s_uri = FIN[f"Session_AAPL_{d_str.replace('-', '_')}"]
            g.add((s_uri, RDF.type, OWL.NamedIndividual))
            g.add((s_uri, RDF.type, FIN.TradingSession))
            g.add((s_uri, FIN.sessionId, Literal(f"AAPL_{d_str}", datatype=XSD.string)))
            g.add((s_uri, FIN.date, Literal(d_str, datatype=XSD.date)))
            g.add((s_uri, FIN.open, Literal(float(srow["Open"]), datatype=XSD.double)))
            g.add((s_uri, FIN.high, Literal(float(srow["High"]), datatype=XSD.double)))
            g.add((s_uri, FIN.low, Literal(float(srow["Low"]), datatype=XSD.double)))
            g.add((s_uri, FIN.close, Literal(float(srow["Close"]), datatype=XSD.double)))
            g.add((s_uri, FIN.volume, Literal(int(srow["Volume"]), datatype=XSD.long)))
            g.add((s_uri, FIN["return"], Literal(float(srow["Return"]), datatype=XSD.double)))
            g.add((s_uri, FIN.sma7, Literal(float(srow["SMA_7"]), datatype=XSD.double)))
            g.add((s_uri, FIN.sma20, Literal(float(srow["SMA_20"]), datatype=XSD.double)))
            g.add((s_uri, FIN.rsi14, Literal(float(srow["RSI_14"]), datatype=XSD.double)))
            g.add((s_uri, FIN.volatility20, Literal(float(srow["Volatility_20"]), datatype=XSD.double)))
            g.add((s_uri, FIN.highLowRange, Literal(float(srow["High_Low_Range"]), datatype=XSD.double)))
            if "Close_SMA20_Ratio" in srow:
                g.add((s_uri, FIN.closeSma20Ratio, Literal(float(srow["Close_SMA20_Ratio"]), datatype=XSD.double)))
            if "GarmanKlass_Vol" in srow:
                g.add((s_uri, FIN.garmanKlassVol, Literal(float(srow["GarmanKlass_Vol"]), datatype=XSD.double)))
            if "Relative_Volume" in srow:
                g.add((s_uri, FIN.relativeVolume, Literal(float(srow["Relative_Volume"]), datatype=XSD.double)))

            regime_uri = FIN.HighVolRegime if float(srow["Volatility_20"]) >= vol_q90 else FIN.NormalVolRegime
            g.add((s_uri, FIN.IN_REGIME, regime_uri))
            if d_str in events_by_date:
                g.add((s_uri, FIN.TRIGGERED_BY, events_by_date[d_str]))

            g.add((FIN.AppleInc, FIN.HAS_SESSION, s_uri))
            if prev_session_uri is not None:
                g.add((prev_session_uri, FIN.NEXT_SESSION, s_uri))
            prev_session_uri = s_uri

            for model_key in ["Zero_Baseline", "Ridge", "Random_Forest", "LightGBM"]:
                if model_key in prow and model_key in model_uri_map:
                    p_uri = FIN[f"Pred_AAPL_{d_str.replace('-', '_')}_{model_key}"]
                    g.add((p_uri, RDF.type, OWL.NamedIndividual))
                    g.add((p_uri, RDF.type, FIN.Prediction))
                    g.add((p_uri, FIN.predictionId, Literal(f"AAPL_{d_str}_{model_key}", datatype=XSD.string)))
                    g.add((p_uri, FIN.predictedReturn, Literal(float(prow[model_key]), datatype=XSD.double)))
                    g.add((p_uri, FIN.actualReturn, Literal(float(prow["Actual_Next_Return"]), datatype=XSD.double)))
                    if "Actual_Abs_Return" in prow:
                        g.add((p_uri, FIN.actualAbsReturn, Literal(float(prow["Actual_Abs_Return"]), datatype=XSD.double)))
                    g.add((p_uri, FIN.predictionDate, Literal(d_str, datatype=XSD.date)))
                    g.add((p_uri, FIN.targetDate, Literal(str(prow["Target_Date"]), datatype=XSD.date)))
                    g.add((p_uri, FIN["split"], Literal(str(prow["Split"]), datatype=XSD.string)))
                    g.add((s_uri, FIN.HAS_PREDICTION, p_uri))
                    g.add((p_uri, FIN.GENERATED_BY, model_uri_map[model_key]))

    # --- Couche explicative (Event, Explanation, ExplanationRule, règles SWRL) ---
    # Le détail est dans src/explainer/ontology_extension.py (module séparé pour rester lisible).
    from src.explainer.ontology_extension import ajouter_couche_explicative

    explainer_summary = ajouter_couche_explicative(g, FIN)

    output_owl.parent.mkdir(parents=True, exist_ok=True)
    write_owl(g, output_owl)

    # Validation SHACL et contrôle des axiomes
    shapes_graph = build_shacl_shapes(shacl_ttl)
    conforms, _, shacl_report_text = shacl_validate(
        g,
        shacl_graph=shapes_graph,
        ont_graph=g,
        inference="rdfs",
        abort_on_first=False,
    )
    axiom_audit = _validate_logical_axioms(g)

    val_summary = {
        "triples_count": int(len(g)),
        "shacl_conforms": bool(conforms),
        "shacl_report_text": shacl_report_text.strip(),
        "axioms_audit": axiom_audit,
        "owl_neo4j_property_mapping": OWL_NEO4J_PROPERTY_MAPPING,
        "explainer_layer": explainer_summary,
    }
    validation_json.parent.mkdir(parents=True, exist_ok=True)
    validation_json.write_text(json.dumps(val_summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return g


if __name__ == "__main__":
    graph = build_financial_ontology()
    val = json.loads(Path("ontology/ontology_validation_report.json").read_text(encoding="utf-8"))
    print(f"Ontologie OWL 2 : {len(graph)} triplets RDF/OWL")
    print(f"Validation SHACL conforms : {val['shacl_conforms']}")
    print(f"Audit axiomes OWL cohérent : {val['axioms_audit']['axioms_consistent']}")
