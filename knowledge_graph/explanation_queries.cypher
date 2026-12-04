// ============================================================================
// Requêtes de l'agent explicatif (v5). Copiez-les dans Neo4j Browser.
// Dans Browser, définissez d'abord les paramètres :
//   :param ticker => 'AAPL'
//   :param date => '2025-04-03'
//   :param sessionId => 'AAPL_2025-04-03'
// ============================================================================

// Q_SEANCE : la séance, la séance de la veille (NEXT_SESSION) et le régime de volatilité
MATCH (c:Company {ticker: $ticker})-[:HAS_SESSION]->(s:TradingSession {date: $date})
OPTIONAL MATCH (veille:TradingSession)-[:NEXT_SESSION]->(s)
OPTIONAL MATCH (s)-[:IN_REGIME]->(r:MarketRegime)
RETURN s.return AS rendement, s.spxReturn AS rendement_marche, s.vixChange AS variation_vix,
       s.vixLevel AS niveau_vix, s.relativeVolume AS volume_relatif_log,
       s.var95Predicted AS var95_prevue, s.volPredicted AS vol_prevue,
       veille.RSI AS rsi_veille, veille.volatility AS volatilite_veille,
       veille.closeSma20Ratio AS ecart_tendance_veille, r.name AS regime,
       c.betaMarket AS beta;

// Q_PAIRS : rendement le même jour des entreprises reliées par CO_MOVES_WITH
MATCH (c:Company {ticker: $ticker})-[:CO_MOVES_WITH]->(pair:Company)-[:HAS_SESSION]->(ps:TradingSession {date: $date})
RETURN pair.ticker AS ticker, ps.return AS rendement
ORDER BY ticker;

// Q_SERIE : longueur de la série de baisses juste avant la séance (chemin NEXT_SESSION de longueur variable)
MATCH (s:TradingSession {sessionId: $sessionId})
OPTIONAL MATCH p = (debut:TradingSession)-[:NEXT_SESSION*1..15]->(s)
WHERE all(n IN nodes(p)[0..-1] WHERE n.return < 0)
RETURN coalesce(max(length(p)), 0) AS serie_baisses_avant;

// Q_EVENEMENTS : événements datés et sourcés reliés à la séance par AFFECTS
MATCH (e:Event)-[:AFFECTS]->(s:TradingSession {sessionId: $sessionId})
RETURN e.eventId AS eventId, e.date AS date, e.moment AS moment, e.category AS categorie,
       e.title AS titre, e.source AS source, e.url AS url
ORDER BY e.date;

// Explication enregistrée et ses preuves (Explanation -> séance, règles, événements, prédiction)
MATCH (x:Explanation {explanationId: 'EXPL_AAPL_2025-04-03'})-[r]->(n) RETURN x, r, n;

// Chutes dont aucune source n'explique la cause (à compléter dans data/events_calendar.csv)
MATCH (x:Explanation)-[:EXPLAINS]->(s:TradingSession)
WHERE NOT (x)-[:CITES]->(:Event)
RETURN s.date AS date, round(s.return * 100, 2) AS rendementPct, x.confidence AS confiance
ORDER BY s.return;

// Règles les plus souvent utilisées
MATCH (x:Explanation)-[:USES_RULE]->(r:ExplanationRule)
RETURN r.ruleId AS regle, r.name AS nom, count(x) AS nbExplications
ORDER BY nbExplications DESC;
