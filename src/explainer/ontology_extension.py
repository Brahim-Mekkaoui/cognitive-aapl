"""Extension de l'ontologie : couche « explication ».

Ajoute à l'ontologie OWL (appelé par src/ontology_builder.py) :
  * classes   : Event (+ 6 sous-classes), Explanation, ExplanationRule ;
  * relations : AFFECTS (Event -> TradingSession), EXPLAINS (Explanation -> TradingSession),
                CITES (Explanation -> Event), USES_RULE (Explanation -> ExplanationRule),
                BASED_ON (Explanation -> Prediction), suggestsCause (TradingSession -> ExplanationRule) ;
  * individus : une ExplanationRule par règle du fichier config/explanation_rules.toml,
                les événements datés, et un exemple complet (séance du 3 avril 2025 + son Explanation) ;
  * règles SWRL (Semantic Web Rule Language) : la traduction logique des règles, visible dans
    l'onglet « SWRLTab » de Protégé. Un raisonneur qui gère SWRL (Pellet) en déduit
    suggestsCause(séance, règle) pour les individus de l'ontologie.

Le fichier TOML reste la seule source des règles : modifier une règle là-bas puis relancer
`python -m src.ontology_builder` met l'ontologie à jour.
"""

from __future__ import annotations

import json
import math

from rdflib import BNode, Graph, Literal, Namespace, URIRef
from rdflib.collection import Collection
from rdflib.namespace import OWL, RDF, RDFS, XSD

from src.explainer import config
from src.explainer.events import CATEGORIES
from src.explainer.evidence import DonneesLocales
from src.explainer.rules import Regle, charger_regles

SWRL = Namespace("http://www.w3.org/2003/11/swrl#")
SWRLB = Namespace("http://www.w3.org/2003/11/swrlb#")

BUILTIN = {"<": "lessThan", "<=": "lessThanOrEqual", ">": "greaterThan", ">=": "greaterThanOrEqual", "==": "equal"}
DEMO_DATE = "2025-04-03"


def _classes_et_proprietes(g: Graph, FIN: Namespace) -> None:
    def classe(nom, parent, commentaire):
        g.add((FIN[nom], RDF.type, OWL.Class))
        if parent:
            g.add((FIN[nom], RDFS.subClassOf, FIN[parent]))
        g.add((FIN[nom], RDFS.comment, Literal(commentaire, lang="fr")))

    classe("Event", None, "Fait daté et sourcé du monde extérieur (résultats, décision de la Fed, droits de douane...) : cause possible d'un mouvement. À distinguer de MarketEvent, qui est le choc observé sur le cours (l'effet).")
    descriptions = {
        "EarningsRelease": "Publication des résultats trimestriels d'Apple.",
        "MonetaryPolicyDecision": "Décision de politique monétaire de la Réserve fédérale (FOMC).",
        "TradePolicyAnnouncement": "Annonce de politique commerciale (droits de douane).",
        "MacroDataRelease": "Publication d'une statistique macroéconomique (inflation, emploi).",
        "CompanyNews": "Actualité propre à Apple (justice, produit, prix, analyste).",
        "GlobalMarketShock": "Choc touchant les marchés mondiaux.",
    }
    for cat, cls in CATEGORIES.items():
        classe(cls, "Event", f"{descriptions[cls]} (catégorie {cat} dans data/events_calendar.csv)")
    g.add((FIN.Event, OWL.disjointWith, FIN.TradingSession))

    classe("ExplanationRule", "AnalyticalArtifact", "Règle d'explication déclarée (config/explanation_rules.toml) : conditions sur des faits -> cause candidate.")
    classe("Explanation", "AnalyticalArtifact", "Explication produite par l'agent pour une chute : texte, poids des causes, règles et événements utilisés.")

    objets = [
        ("AFFECTS", "Event", "TradingSession", "L'événement peut agir sur cette séance (première séance après sa publication)."),
        ("EXPLAINS", "Explanation", "TradingSession", "L'explication porte sur cette séance."),
        ("CITES", "Explanation", "Event", "Événement cité comme cause."),
        ("USES_RULE", "Explanation", "ExplanationRule", "Règle déclenchée utilisée dans l'explication."),
        ("BASED_ON", "Explanation", "Prediction", "Prédiction du modèle retenu émise la veille."),
        ("suggestsCause", "TradingSession", "ExplanationRule", "Déduit par les règles SWRL : la règle s'applique à la séance."),
    ]
    for nom, dom, rng, com in objets:
        g.add((FIN[nom], RDF.type, OWL.ObjectProperty))
        g.add((FIN[nom], RDFS.domain, FIN[dom]))
        g.add((FIN[nom], RDFS.range, FIN[rng]))
        g.add((FIN[nom], RDFS.comment, Literal(com, lang="fr")))
    g.add((FIN.EXPLAINS, RDF.type, OWL.FunctionalProperty))

    donnees = [
        ("spxReturn", "TradingSession", XSD.double, "Rendement du S&P 500 le même jour (contexte de marché)."),
        ("vixLevel", "TradingSession", XSD.double, "Niveau du VIX à la clôture (fraction : 0,30 = 30 points)."),
        ("vixChange", "TradingSession", XSD.double, "Variation relative du VIX sur la séance."),
        ("eventId", "Event", XSD.string, "Identifiant stable (mappé Neo4j Event.eventId)."),
        ("eventTitle", "Event", XSD.string, "Titre de l'événement."),
        ("eventCategory", "Event", XSD.string, "Catégorie (RESULTATS, FED, POLITIQUE_COMMERCIALE...)."),
        ("eventMoment", "Event", XSD.string, "avant_ouverture, pendant_seance, apres_cloture ou hors_seance."),
        ("eventSource", "Event", XSD.string, "Source de l'information."),
        ("eventUrl", "Event", XSD.anyURI, "Lien vers la source."),
        ("ruleId", "ExplanationRule", XSD.string, "Identifiant de la règle."),
        ("ruleFamily", "ExplanationRule", XSD.string, "marche, specifique ou contexte."),
        ("rulePriority", "ExplanationRule", XSD.integer, "Ordre d'affichage dans une même famille."),
        ("ruleCondition", "ExplanationRule", XSD.string, "Conditions lisibles de la règle."),
        ("ruleTemplate", "ExplanationRule", XSD.string, "Phrase type utilisée quand la règle se déclenche."),
        ("ruleJustification", "ExplanationRule", XSD.string, "Justification financière de la règle."),
        ("explanationText", "Explanation", XSD.string, "Texte produit par l'agent."),
        ("evidenceLevel", "Explanation", XSD.string, "Niveau de preuve : forte (événement sourcé), moyenne (décomposition marché), faible ou insuffisante. Ce n'est pas une probabilité."),
        ("marketShare", "Explanation", XSD.double, "Part de la baisse expliquée par le marché (0 à 1)."),
        ("specificShare", "Explanation", XSD.double, "Part de la baisse propre à Apple (0 à 1)."),
        ("marketBeta", "Explanation", XSD.double, "Bêta utilisé pour la décomposition."),
    ]
    for nom, dom, typ, com in donnees:
        g.add((FIN[nom], RDF.type, OWL.DatatypeProperty))
        g.add((FIN[nom], RDFS.domain, FIN[dom]))
        g.add((FIN[nom], RDFS.range, typ))
        g.add((FIN[nom], RDFS.comment, Literal(com, lang="fr")))


# ---------------------------------------------------------------------------
# Traduction d'une règle en SWRL
# ---------------------------------------------------------------------------
class _ConstructeurSWRL:
    def __init__(self, g: Graph, FIN: Namespace, beta: float):
        self.g, self.FIN, self.beta = g, FIN, beta
        self.n = 0

    def var(self, nom: str) -> URIRef:
        v = URIRef(f"urn:swrl:var#{nom}")
        self.g.add((v, RDF.type, SWRL.Variable))
        return v

    def atome_classe(self, cls, x):
        a = BNode()
        self.g.add((a, RDF.type, SWRL.ClassAtom))
        self.g.add((a, SWRL.classPredicate, cls))
        self.g.add((a, SWRL.argument1, x))
        return a

    def atome_prop(self, prop, x, y, donnee: bool):
        a = BNode()
        self.g.add((a, RDF.type, SWRL.DatavaluedPropertyAtom if donnee else SWRL.IndividualPropertyAtom))
        self.g.add((a, SWRL.propertyPredicate, prop))
        self.g.add((a, SWRL.argument1, x))
        self.g.add((a, SWRL.argument2, y))
        return a

    def atome_builtin(self, nom, *args):
        a = BNode()
        self.g.add((a, RDF.type, SWRL.BuiltinAtom))
        self.g.add((a, SWRL.builtin, SWRLB[nom]))
        lst = BNode()
        Collection(self.g, lst, list(args))
        self.g.add((a, SWRL.arguments, lst))
        return a

    def traduire(self, regle: Regle) -> str | None:
        """Ajoute la règle SWRL ; renvoie None si elle n'est pas traduisible (et pourquoi dans le log)."""
        if regle.logique != "ET":
            return None
        FIN, s = self.FIN, self.var("s")
        corps = [self.atome_classe(FIN.TradingSession, s)]
        for k, c in enumerate(regle.conditions):
            x = self.var(f"x{k}_{regle.id}")
            seuil = c.seuil
            if c.op == "contient":
                e = self.var(f"e{k}")
                corps += [
                    self.atome_classe(FIN.Event, e),
                    self.atome_prop(FIN.AFFECTS, e, s, donnee=False),
                    self.atome_prop(FIN.eventCategory, e, Literal(seuil, datatype=XSD.string), donnee=True),
                ]
                continue
            if c.fait in ("rendement_marche", "variation_vix", "niveau_vix"):
                prop = {"rendement_marche": FIN.spxReturn, "variation_vix": FIN.vixChange, "niveau_vix": FIN.vixLevel}[c.fait]
                if c.fait == "niveau_vix":
                    seuil = seuil / 100.0
                corps.append(self.atome_prop(prop, s, x, donnee=True))
            elif c.fait == "volume_relatif":  # stocké en log dans l'ontologie
                corps.append(self.atome_prop(FIN.relativeVolume, s, x, donnee=True))
                seuil = math.log(seuil)
            elif c.fait in ("rsi_veille", "volatilite_veille"):
                v = self.var("veille")
                prop = FIN.rsi14 if c.fait == "rsi_veille" else FIN.volatility20
                corps += [self.atome_prop(FIN.NEXT_SESSION, v, s, donnee=False), self.atome_prop(prop, v, x, donnee=True)]
            elif c.fait == "part_specifique":  # rendement − bêta × marché
                r, m, bm = self.var("r"), self.var("m"), self.var("bm")
                corps += [
                    self.atome_prop(FIN["return"], s, r, donnee=True),
                    self.atome_prop(FIN.spxReturn, s, m, donnee=True),
                    self.atome_builtin("multiply", bm, Literal(round(self.beta, 4), datatype=XSD.double), m),
                    self.atome_builtin("subtract", x, r, bm),
                ]
            else:
                return None  # ex. moyenne des pairs ou série de baisses : non exprimable simplement en SWRL
            corps.append(self.atome_builtin(BUILTIN[c.op], x, Literal(float(seuil), datatype=XSD.double)))

        tete = [self.atome_prop(FIN.suggestsCause, s, FIN[regle.id], donnee=False)]
        imp = BNode()
        self.g.add((imp, RDF.type, SWRL.Imp))
        self.g.add((imp, RDFS.label, Literal(regle.id)))
        self.g.add((imp, RDFS.comment, Literal(f"{regle.nom} : {regle.condition_texte()}", lang="fr")))
        lb, lh = BNode(), BNode()
        Collection(self.g, lb, corps)
        Collection(self.g, lh, tete)
        self.g.add((imp, SWRL.body, lb))
        self.g.add((imp, SWRL.head, lh))
        return regle.id


def ajouter_couche_explicative(g: Graph, FIN: Namespace) -> dict:
    """Point d'entrée appelé par build_financial_ontology. Renvoie un petit résumé."""
    g.bind("swrl", SWRL)
    g.bind("swrlb", SWRLB)
    _classes_et_proprietes(g, FIN)
    d = DonneesLocales()

    # 1. Règles -> individus ExplanationRule + SWRL
    regles = charger_regles()
    swrl = _ConstructeurSWRL(g, FIN, d.beta)
    traduites, non_traduites = [], []
    for r in regles:
        u = FIN[r.id]
        g.add((u, RDF.type, OWL.NamedIndividual))
        g.add((u, RDF.type, FIN.ExplanationRule))
        g.add((u, RDFS.label, Literal(r.nom, lang="fr")))
        g.add((u, FIN.ruleId, Literal(r.id, datatype=XSD.string)))
        g.add((u, FIN.ruleFamily, Literal(r.famille, datatype=XSD.string)))
        g.add((u, FIN.rulePriority, Literal(r.priorite, datatype=XSD.integer)))
        g.add((u, FIN.ruleCondition, Literal(r.condition_texte(), datatype=XSD.string)))
        g.add((u, FIN.ruleTemplate, Literal(r.phrase, datatype=XSD.string)))
        g.add((u, FIN.ruleJustification, Literal(r.justification, datatype=XSD.string)))
        (traduites if swrl.traduire(r) else non_traduites).append(r.id)

    # 2. Événements datés -> individus
    ev_uri = {}
    for e in d.evenements.dropna(subset=["seance_impact"]).itertuples():
        u = FIN[e.eventId.replace("-", "_")]
        ev_uri[e.eventId] = (u, e.seance_impact)
        g.add((u, RDF.type, OWL.NamedIndividual))
        g.add((u, RDF.type, FIN[CATEGORIES[e.categorie]]))
        g.add((u, RDFS.label, Literal(e.titre, lang="fr")))
        g.add((u, FIN.eventId, Literal(e.eventId, datatype=XSD.string)))
        g.add((u, FIN.eventTitle, Literal(e.titre, datatype=XSD.string)))
        g.add((u, FIN.eventCategory, Literal(e.categorie, datatype=XSD.string)))
        g.add((u, FIN.eventMoment, Literal(e.moment, datatype=XSD.string)))
        g.add((u, FIN.eventSource, Literal(e.source, datatype=XSD.string)))
        if e.url:
            g.add((u, FIN.eventUrl, Literal(e.url, datatype=XSD.anyURI)))

    # 3. Exemple complet : séance du 3 avril 2025, sa veille, et son explication
    _exemple(g, FIN, d, ev_uri)
    return {"regles": len(regles), "swrl_traduites": traduites, "swrl_non_traduites": non_traduites, "evenements": len(ev_uri)}


def _session(g: Graph, FIN: Namespace, row) -> URIRef:
    d = str(row["Date"])
    u = FIN[f"Session_AAPL_{d.replace('-', '_')}"]
    g.add((u, RDF.type, OWL.NamedIndividual))
    g.add((u, RDF.type, FIN.TradingSession))
    g.add((u, FIN.sessionId, Literal(f"AAPL_{d}", datatype=XSD.string)))
    g.add((u, FIN.date, Literal(d, datatype=XSD.date)))
    for prop, col, typ in [
        ("open", "Open", XSD.double), ("high", "High", XSD.double), ("low", "Low", XSD.double),
        ("close", "Close", XSD.double), ("return", "Return", XSD.double), ("sma7", "SMA_7", XSD.double),
        ("sma20", "SMA_20", XSD.double), ("rsi14", "RSI_14", XSD.double), ("volatility20", "Volatility_20", XSD.double),
        ("highLowRange", "High_Low_Range", XSD.double), ("relativeVolume", "Relative_Volume", XSD.double),
        ("spxReturn", "SPX_Return", XSD.double), ("vixLevel", "VIX_Level", XSD.double), ("vixChange", "VIX_Change", XSD.double),
    ]:
        g.add((u, FIN[prop], Literal(float(row[col]), datatype=typ)))
    g.add((u, FIN.volume, Literal(int(row["Volume"]), datatype=XSD.long)))
    g.add((FIN.AppleInc, FIN.HAS_SESSION, u))
    return u


def _exemple(g: Graph, FIN: Namespace, d: DonneesLocales, ev_uri: dict) -> None:
    s = d.seances
    idx = s.index[s["Date"] == DEMO_DATE]
    if len(idx) == 0:
        return
    i = int(idx[0])
    veille = _session(g, FIN, s.iloc[i - 1])
    seance = _session(g, FIN, s.iloc[i])
    g.add((veille, FIN.NEXT_SESSION, seance))
    regime = FIN.HighVolRegime if float(s.iloc[i]["Volatility_20"]) >= d.seuil_q90 else FIN.NormalVolRegime
    g.add((seance, FIN.IN_REGIME, regime))
    for eid, (u, impact) in ev_uri.items():
        if impact == DEMO_DATE:
            g.add((u, FIN.AFFECTS, seance))

    # L'explication vient de models/explanations.json si l'agent a tourné, sinon on la calcule.
    expl = None
    if config.OUTPUT_JSON.exists():
        data = json.loads(config.OUTPUT_JSON.read_text(encoding="utf-8"))
        expl = next((e for e in data.get("explications", []) if e["date"] == DEMO_DATE), None)
    if expl is None:
        from src.explainer.agent import AgentExplicatif

        expl = AgentExplicatif().expliquer(DEMO_DATE).to_dict()
    x = FIN[f"Explanation_AAPL_{DEMO_DATE.replace('-', '_')}"]
    g.add((x, RDF.type, OWL.NamedIndividual))
    g.add((x, RDF.type, FIN.Explanation))
    g.add((x, FIN.EXPLAINS, seance))
    g.add((x, FIN.explanationText, Literal(expl["texte"], datatype=XSD.string)))
    g.add((x, FIN.evidenceLevel, Literal(expl["niveau_preuve"], datatype=XSD.string)))
    if expl.get("poids_marche") is not None:
        g.add((x, FIN.marketShare, Literal(float(expl["poids_marche"]), datatype=XSD.double)))
        g.add((x, FIN.specificShare, Literal(float(expl["poids_specifique"]), datatype=XSD.double)))
    g.add((x, FIN.marketBeta, Literal(float(expl["beta"]), datatype=XSD.double)))
    for c in expl["causes"] + expl["aggravants"]:
        g.add((x, FIN.USES_RULE, FIN[c["id"]]))
    for e in expl["evenements"]:
        if e["eventId"] in ev_uri:
            g.add((x, FIN.CITES, ev_uri[e["eventId"]][0]))
