// ============================================================================
// Phase 6 : Requêtes Cypher documentées - Système Cognitif Financier
// Note : les rendements et la volatilité sont stockés en valeur décimale
// (ex. -0.03 correspond à -3 %). Seuil Q90 volatilité issu de l'EDA : 0.022996.
// ============================================================================

// ----------------------------------------------------------------------------
// Requête 1 : Identifier les dix séances AAPL présentant la plus forte volatilité.
// Objectif : Repérer les épisodes historiques d'instabilité maximale d'Apple Inc.
// ----------------------------------------------------------------------------
MATCH (c:Company {ticker: 'AAPL'})-[:HAS_SESSION]->(s:TradingSession)
RETURN s.date AS date,
       round(s.volatility, 6) AS volatility,
       round(s.return * 100, 2) AS returnPct
ORDER BY s.volatility DESC
LIMIT 10;

// ----------------------------------------------------------------------------
// Requête 2 : Identifier les séances AAPL dont le RSI est supérieur à 70.
// Objectif : Détecter les phases de surachat technique (momentum haussier extrême).
// ----------------------------------------------------------------------------
MATCH (c:Company {ticker: 'AAPL'})-[:HAS_SESSION]->(s:TradingSession)
WHERE s.RSI > 70
RETURN s.date AS date,
       round(s.close, 2) AS close,
       round(s.RSI, 2) AS RSI
ORDER BY s.date DESC;

// ----------------------------------------------------------------------------
// Requête 3 : Identifier les séances AAPL présentant un rendement inférieur à -3 %.
// Objectif : Examiner les chocs baissiers quotidiens importants.
// ----------------------------------------------------------------------------
MATCH (c:Company {ticker: 'AAPL'})-[:HAS_SESSION]->(s:TradingSession)
WHERE s.return < -0.03
RETURN s.date AS date,
       round(s.close, 2) AS close,
       round(s.return * 100, 2) AS returnPct,
       s.volume AS volume
ORDER BY s.return ASC;

// ----------------------------------------------------------------------------
// Requête 4 : Séances combinant forte volatilité (>= Q90 EDA = 0.022996) et rendement négatif.
// Objectif : Analyser les séances de stress en exploitant TradingSession, MarketRegime
// et la relation HAS_SESSION (multi-propriétés & multi-relations).
// ----------------------------------------------------------------------------
MATCH (c:Company {ticker: 'AAPL'})-[:HAS_SESSION]->(s:TradingSession)-[:IN_REGIME]->(r:MarketRegime)
WHERE s.volatility >= 0.022996 AND s.return < 0
RETURN c.ticker AS ticker,
       r.name AS regime,
       s.date AS date,
       round(s.volatility, 6) AS volatility,
       round(s.return * 100, 2) AS returnPct,
       round(s.RSI, 2) AS RSI
ORDER BY s.volatility DESC, s.return ASC
LIMIT 25;

// ----------------------------------------------------------------------------
// Requête 5 : Explorer les prédictions associées aux séances et les modèles générateurs.
// Objectif : Parcourir la chaîne complète Company -> TradingSession -> Prediction -> PredictionModel.
// ----------------------------------------------------------------------------
MATCH (c:Company {ticker: 'AAPL'})-[:HAS_SESSION]->(s:TradingSession)
      -[:HAS_PREDICTION]->(p:Prediction)-[:GENERATED_BY]->(m:PredictionModel)
RETURN c.ticker AS ticker,
       s.date AS sessionDate,
       p.targetDate AS targetDate,
       p.split AS split,
       m.name AS modelName,
       round(p.predictedReturn * 100, 4) AS predictedReturnPct,
       round(p.actualReturn * 100, 4) AS actualNextReturnPct,
       round(abs(p.predictedReturn - p.actualReturn) * 100, 4) AS absErrorPct
ORDER BY s.date DESC, m.name ASC
LIMIT 30;

// ----------------------------------------------------------------------------
// Requête 6 (Requête libre démontrant l'intérêt du graphe) :
// Détecter les séquences de 3 séances consécutives en baisse avec hausse de volatilité
// et comparer la prédiction du modèle sélectionné à la séance suivante (s4) via NEXT_SESSION.
// Note SQL : faisable à longueur fixe via LAG()/LEAD() en SQL, mais Cypher unifie
// naturellement le motif temporel variable (NEXT_SESSION*) et les jointures hétérogènes
// (Sector, Prediction, PredictionModel) dans un seul motif lisible.
// ----------------------------------------------------------------------------
MATCH (c:Company {ticker: 'AAPL'})-[:BELONGS_TO]->(sec:Sector),
      (c)-[:HAS_SESSION]->(s1:TradingSession)-[:NEXT_SESSION]->(s2:TradingSession)
      -[:NEXT_SESSION]->(s3:TradingSession)-[:NEXT_SESSION]->(s4:TradingSession),
      (s3)-[:HAS_PREDICTION]->(p:Prediction)-[:GENERATED_BY]->(m:PredictionModel)
WHERE s1.return < 0 AND s2.return < 0 AND s3.return < 0
  AND s3.volatility > s1.volatility
  AND m.isSelected = true
RETURN c.ticker AS ticker,
       sec.name AS sector,
       s1.date AS streakStart,
       s3.date AS streakEnd,
       s4.date AS nextSessionDate,
       round(s3.volatility, 5) AS volatilityEnd,
       m.name AS selectedModel,
       round(p.predictedReturn * 100, 4) AS predictedNextPct,
       round(s4.return * 100, 4) AS actualNextPct
ORDER BY s3.date DESC
LIMIT 15;

// ----------------------------------------------------------------------------
// Requête 7 (Extension multi-entités & contagion sectorielle) :
// Relier les chocs extrêmes vérifiés d'AAPL (MarketEvent, |Z|>3) aux réactions
// simultanées des pairs sectoriels MSFT/NVDA (CO_MOVES_WITH) et au niveau VIX.
// ----------------------------------------------------------------------------
MATCH (c:Company {ticker: 'AAPL'})-[:HAS_SESSION]->(sa:TradingSession)-[:TRIGGERED_BY]->(ev:MarketEvent),
      (sa)-[:IN_REGIME]->(reg:MarketRegime),
      (c)-[:CO_MOVES_WITH]->(peer:Company)-[:HAS_SESSION]->(sp:TradingSession {date: sa.date})
RETURN ev.date AS date,
       ev.category AS eventCategory,
       reg.name AS regime,
       round(sa.return * 100, 2) AS aaplReturnPct,
       peer.ticker AS peerTicker,
       round(sp.return * 100, 2) AS peerReturnPct,
       ev.vixClose AS vixClose
ORDER BY abs(sa.return) DESC, ev.date DESC, peer.ticker ASC
LIMIT 30;
