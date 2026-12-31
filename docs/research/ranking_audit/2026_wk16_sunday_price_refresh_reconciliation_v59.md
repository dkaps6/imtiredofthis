# V59 — Week 16 Sunday all-game price-only refresh, research reconciliation
2026-12-27 11:50:20.611629 AM ET capture (16:50:20.611629 UTC). Claude working branch commit `41c2faae42b738bf4ebb25bd662aa31a23ca2dcc`; raw `data/research/prices/raw_2026_wk16_sun_refresh.csv` blob `cad5e42716f3cc95aa6b99fcbb01a0b00a424c8f`, readable report blob `5d105dbc82b2e068a0501c4a22133691accf55b2`, prices-only run 52140357309. Morning 09:24:58 ET V53 crosswalk blob `959f2b88a45cfa65538ec18bd020f405c88efa87`. This is not a model rerun or independently verified live book status after timestamp. No change to frozen model/rules, no new scoring formula, no wagering selections.

Parsed every raw and morning source row, suffix-normalized for matching (Jr/Sr/II/III/IV), preserved source player spelling in delta. Main match event/player/market/side; alt match additionally exact numerical threshold. Zero duplicate normalized keys in either snapshot. 3,153 fresh FanDuel quotes: 650 main side quotes = 325 main markets, 2,503 alternatives; 3,047 prior quotes: 630 main sides, 2,417 alts. 141 normalized named players vs 138 previously; Mitchell Evans, Corey Kiner, Ian Thomas new to quote universe. All nine events captured at one timestamp, five main market types; no TD prices in raw. Changes are snapshot differences, not an inferred player-level role or probability. Price-only main movement counts same threshold with a changed price on either side; main threshold movement takes precedence. ALT counts exact rung price differences, additions and withdrawals. Delta CSV contains every union-key including unchanged, with archived baseline mean when available on matching morning key; a blank is not a projection of zero. Main price-change totals independently reconcile with the raw source and the report's main threshold counts.

| Game | Prior/main now | Main threshold moved | Main price only | Main added/removed | Prior/alt now | Alt repriced | Alt added/removed |
|---|---:|---:|---:|---:|---:|---:|---:|
|Tampa Bay Buccaneers @ Atlanta Falcons|37/40|14|7|3/0|243/289|160|50/4|
|Cleveland Browns @ Baltimore Ravens|41/41|5|5|0/0|297/299|170|4/2|
|Los Angeles Chargers @ Miami Dolphins|28/28|4|1|0/0|216/218|107|4/2|
|Arizona Cardinals @ New Orleans Saints|34/35|4|3|1/0|279/277|129|0/2|
|New England Patriots @ New York Jets|36/37|16|3|1/0|287/296|190|14/5|
|Carolina Panthers @ Pittsburgh Steelers|31/35|6|5|4/0|248/270|142|22/0|
|Tennessee Titans @ Las Vegas Raiders|31/33|12|9|2/0|260/273|198|14/1|
|San Francisco 49ers @ Kansas City Chiefs|41/40|4|2|0/1|304/299|98|0/5|
|Jacksonville Jaguars @ Dallas Cowboys|36/36|3|1|0/0|283/282|123|2/3|
|TOTAL|315/325|68|36|11/1|2417/2503|1317|110/24|
210 main markets unchanged; 1,076 alt rungs unchanged. New main market identities: Brian Robinson Jr. receiving yards 9.5, receptions 1.5, combined 79.5; Audric Estime rushing 29.5; Corey Kiner rushing 20.5; Mitchell Evans receiving 14.5 and receptions 1.5; Michael Pittman Jr. receiving 8.5 and receptions 1.5; Ian Thomas receiving 6.5 and receptions 0.5. Brandin Cooks receptions 0.5 withdrawn; not an inactive determination. Three additional named players require case review and no morning model mean on the newly listed markets. Never substitute model means from other markets.

V56 four corroborated football pathways: main threshold snapshots for context only (not approval): Otton receiving 22.5→27.5, Jeanty receiving 35.5→33.5, McMillan receiving 67.5 unchanged, Young passing 228.5 unchanged. Alt threshold and price changes preserved in full delta. Historical conversion does not become a hit probability. V58 inactive dependencies remain. Claude 11:50 status report blob `c7944cf64782ba6e1ba1bc71e0052a022db42a55` reports CAR/PIT lists through Steelers Depot (Waller/Ekwonu and Freiermuth out, Coker not listed), official-source claims for NE/NO, and conflicting NO reporting; not independently authenticated from official sites this step. TB/ATL/ARI/NYJ remaining complete lists unresolved in Claude report, Godwin unresolved and still quoted. Do not infer health from quote availability. Recheck direct sources and affected cases only; late-window inactive confirmation still pending.

Data: `data/research/ranking_audit/2026_wk16_sunday_price_refresh_delta_v59.csv`. No post-kickoff outcomes used.
