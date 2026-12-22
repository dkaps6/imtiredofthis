# PRISM named-player research V5 — Week 12 and Week 13 verified expansion

**2026-12-22 | retrospective research only.** Continues V4's fixed 31 distinct player/team/market cohort from recovered Week 14 and Week 15 Sunday boards; no outcome-aware rerank, odds decision, new gate, weight, or frozen-process change. The cohort is outcome-known and not an independent validation sample. W12/13 original pregame ranked lists have not been recovered, so these are football outcome/participation records, not a claimed historical ranking backtest.

## 1. Actual coverage recovered

The previously missing graded files were located on working branch `claude/nice-cori-4qkwqs` (not main). Full downloaded UTF-8 bytes checked with Git blob SHA-1:
- [W12](https://github.com/dkaps6/imtiredofthis/blob/claude/nice-cori-4qkwqs/data/market_track_record/graded/w12_2026_mainline_board_graded_v1.csv), blob `2b2d92e4e9e7678418312f3f3c85254dfed9f274`, 1,172 data rows, 58 cohort rows.
- [W13](https://github.com/dkaps6/imtiredofthis/blob/claude/nice-cori-4qkwqs/data/market_track_record/graded/w13_2026_mainline_board_graded_v1.csv), blob `ada0224a21cfe4c3a870f9291106fbe05f2239de`, 909 data rows, 44 cohort rows.

The source grade lacks explicit snap data; every cohort outcome was independently reconciled using 25 official NFL gamebooks linked by the NFL game-center recap pages, including official snap tables and lineup/DNP records. All 51 graded player-week market outcomes agree exactly, with two source book rows each deduplicated by event/player/team/market. For the remaining records, [NFL official bye schedule](https://www.nfl.com/news/2026-nfl-schedule-release-every-team-bye-week) verifies W13 Baltimore, Indianapolis, Las Vegas and NY Jets; no game for seven cohort players. Andy Dalton W12 was listed did not play, not an inactive or played zero, and three actuals outside archived grades were found.

| Scope | W12 | W13 | Total |
|---|---:|---:|---:|
| Fixed cohort | 31 | 31 | 62 |
| Played offensive snaps | 30 | 24 | 54 |
| Exact archive grade and official actual | 29 | 22 | 51 |
| Official-only played actual | 1 | 2 | 3 |
| Did not play (dressed) | 1 | 0 | 1 |
| Bye | 0 | 7 | 7 |
| Verified snap count and share for played games | 30 | 24 | 54 |
| Corresponding V4 source pregame form record available | 23 | 24 | 47 |
| Unresolved outcome/participation record | 0 | 0 | 0 |

Official-only actuals: W12 Shedeur Sanders 0 passing yards, one relief snap / one attempt; W13 Andy Dalton 253 pass yards, 62 snaps (95%), 40 attempts in relief; W13 George Pickens 23 receiving yards, 41 snaps (73%), 5 targets, 3 catches. These are football facts, not implied priced markets or recorded picks. Dalton's W12 actual is blank because he did not play; bye actuals blank. No zero is fabricated.

The seven W13 bye records belong to Richardson, Jonathan Taylor, Jeanty, Tre Tucker, Henry, Andrews and Mason Taylor. The original W12 Sunday/Monday form capture excluded already-played Wednesday/Thursday/Friday games; only actual membership in that snapshot is used (23 matches, eight cohort records absent because their teams were not included). W13 form snapshot covered 24 of 31 cohort keys (seven no matchup; official byes verified). Keep original form run fields and official actual fields separate; W12/13 grade files do not carry source runs on each row, so no exact same-run model-mean linkage is asserted. No claim that the historical model saw any retrospectively recovered news.

## 2. Full four-week view of the five repeated players from V4

W12/13 from V5 official gamebooks; W14/15 from [V4 paired panel](../../data/research/ranking_audit/2026_wk14_wk15_paired_opportunity_v4.csv). This table reports targets (receivers) or individual attempts (Richardson), followed by yards.

| Player | W12 | W13 | W14 | W15 |
|---|---|---|---|---|
| Pat Bryant | 7 / 42 | 8 / 115 | 6 / 79 | 9 / 84 |
| Cade Otton | 8 / 60 | 4 / 58 | 9 / 65 | 2 / 32 |
| Isaiah Likely | 2 / 30 | 11 / 57 | 12 / 66 | 5 / 20 |
| Drake London | 10 / 108 | 11 / 88 | 12 / 126 | 1 / 0 (concussion exit) |
| Anthony Richardson | 25 / 198 | bye | 31 / 210 | 32 / 145 |

The contrast is informative, not a predictive ranking. Bryant's targets varied 6–9 in these four games; his yards per target fluctuated 6.0 → 14.375 → 13.167 → 9.333. Likely's targets varied 2–12; his first W12 result of 30 yards came on one catch. Otton recorded similar W12–14 yardage with 8, 4 and 9 targets before W15 fell to two. One cannot treat identical outcome history as identical opportunity history. London W13 had in-game QB change and a documented injury play followed by subsequent catches (no exact health restriction inferred), W15 early concussion exit; not clean consecutive healthy-full observations. Richardson W12 was a confirmed starter despite raw model role QB3, and W13 bye is explicitly not a zero.

## 3. More named-player mechanisms from W12→13

All 31 rows are preserved in the side-by-side [comparison file](../../data/research/ranking_audit/2026_wk12_wk13_named_player_comparison_v5.csv). 23 players actually played in both weeks, including Sanders' one-snap W12 relief record; eight do not have two games. For the 17 paired receiving-market profiles (16 yards, one receptions), ten had actual snap percentages within five percentage points of each other; five of those ten nonetheless changed by at least three targets: Vele, Pickens, Likely, Freiermuth, McMillan. The five-point and three-target bands are descriptive bins selected to summarize the known observations, not future selection thresholds or a rule. Every played-game participation was verified; that does NOT certify a full healthy game, a route rate, or a cause.

| Player | Offensive snaps % W12→13 | Opportunity W12→13 | Actual W12→13 | What the numbers actually say |
|---|---:|---|---|---|
| Nico Collins | 91→83 | 8→7 targets (team 38→38) | 102→15 rec yds | Y/T 12.75→2.14. Team volume unchanged; mostly conversion difference; NFL Pro discusses difficult matchup; no causal certainty. |
| Germie Bernard | 77→72 | 2→2 targets (team 13→28) | 58→7 rec yds | Both games one catch; W12 one 58-yard reception, W13 one 7-yard catch. Identical target and catch count, radically different outcome. |
| Isaiah Likely | 79→79 | 2→11 targets (team 22→34) | 30→57 rec yds | Share 9.1→32.4%; one long W12 catch versus seven W13 catches. |
| Pat Freiermuth | 75→75 | 1→6 targets (team 13→28) | 1→28 rec yds | Share 7.7→21.4%; both team volume and individual allocation differed. |
| Cade Otton | 83→91 | 8→4 targets (team 45→25) | 60→58 rec yds | Increased snap share, fewer targets; improved conversion offset reduced volume. |
| Trey McBride | 94→87 | 9→4 targets (team 27→24) | 67→64 rec yds | Share 33.3→16.7%; 7.44→16 Y/T; QB mix changed. Similar yardage hides lower opportunity. |
| Jordyn Tyson | 82→58 | 7→2 targets (team 38→22) | 38→38 rec yds | QB change plus reduced snaps, both team and personal target share declined. Same yardage masks those changes; personal decline cause unresolved. |
| Devaughn Vele | 90→93 | 8→5 targets (team 38→22) | 27→30 rec yds | Team targets fell; player share 21.1→22.7%, Y/T improved. QB change known before W13. |
| George Pickens | 77→73 | 9→5 targets (team 28→27) | 67→23 rec yds | Same broad team volume; lower allocation and conversion. W13 not in grade archive. |
| Pat Bryant | 59→61 | 7→8 targets (team 40→27) | 42→115 rec yds | Share 17.5→29.6%, better conversion (four of seven vs eight of eight catches). |
| Tony Pollard | 96→92 | 20→37 carries (team 29→44 rushes) | 75→105 rush yds | 3.75→2.84 Y/C, extraordinary volume, independently noted by team. |
| Kirk Cousins | 100→100 | 29→42 attempts | 186→382 pass yds | Both attempt volume and efficiency (6.41→9.10 Y/A) up. |
| Bryce Young | 100→100 | 29→38 attempts | 304→255 pass yds | More attempts, lower output (10.48→6.71 Y/A). |
| Bo Nix | 100→84 | 40→27 attempts | 169→258 pass yds | 4.23→9.56 Y/A; game-script relief in 41-10 W13 win. |
| Shedeur Sanders | 1→100 | 1→21 attempts | 0→209 pass yds | One relief snap then confirmed starter; not a normal week-to-week efficiency observation. |
| Jameson Williams | 93→72 | 9→2 targets | 68→28 rec yds | Reported brief arm evaluation and return; impact on opportunity uncertain. No ordinary decomposition. |

Other cohort rows are included in source/paired files, even when no material conclusion can be supported. E.g. Ekeler 4→3 targets, 2→2 receptions; Warren 20→18 carries and 2→3 targets, 46→87 combined yards; Shakir 6→7 targets, 33→90 yards (W13 long catch 61 of 90); Diggs 7→5 targets, 66→30 yards despite snap share increase and W13 in-game QB change; McMillan 6→10 targets, 77→94 yards with almost unchanged snaps; Fannin 7→9 targets, 52→61 yards with new QB and team target total 37→20. These should remain individually interpreted, not position-derived blanket narratives.

## 4. Source-state and injury/role chronology

Ten QB-week rows have a corresponding archived form role; two direct QB1 vs actual starter inconsistencies:
- W12 Richardson raw QB3, depth QB1, official starter 100% snaps; actual 198 yards.
- W12 Sanders raw QB1, depth QB2, Watson official starter and Sanders one relief snap. W13 raw/depth QB1, coach explicitly announced starter after Watson's season-ending injury on Nov 30, then actual 100% snaps/209 yards. [Browns coach announcement, Nov 30](https://www.clevelandbrowns.com/news/shedeur-sanders-becomes-starting-quarterback-for-the-browns-ahead-of-week-13). The Dec 1 unofficial team depth chart still listed Watson first: a confirmed starter announcement is distinct from a nominal depth chart. This is an actual example of why the data label needs authority reconciliation, not a universal rule that depth_role wins.
- Dalton W12 QB2, DNP. W13 QB2, Penix officially active after questionable back designation (Falcons published inactives 11:31 ET); suffered a separate shoulder injury in Week 13, Dalton 95% snaps and 40 attempts. [Pregame report](https://www.atlantafalcons.com/news/atlanta-falcons-week-13-inactives-vs-detroit-lions), [postgame report](https://www.atlantafalcons.com/news/game-breakdown-falcons-lions-score-takeaways). Pregame change was a known risk, not a known shoulder exit.
- Fannin's QB changed Watson→Sanders; Vele and Tyson Shough→Rattler after Shough shoulder injury; [Saints Dec 2 starter announcement](https://www.neworleanssaints.com/news/spencer-rattler-to-start-at-quarterback-for-new-orleans-saints-against-green-bay). [Saints W13 recap](https://www.neworleanssaints.com/news/green-bay-packers-vs-new-orleans-saints-2026-week-13-game-recap) confirms run-heavy game (246 rush yards, 41 rushes). Individual Tyson snap decline cause remains unresolved. Diggs/Ekeler W13 Daniels injury and Mariota relief (24 of 28 attempts); [team postgame](https://www.commanders.com/news/instant-analysis-commanders-titans-week-13-2026). McBride QB rotation confirmed by passing tables, reason not verified. W13 Nix replaced in blowout per gamebook and [game report](https://www.cbssports.com/nfl/gametracker/live/NFL_20261206_MIA%40DEN/). W13 Jameson Williams brief arm evaluation [reported by CBS/RotoWire](https://www.cbssports.com/fantasy/football/news/lions-jameson-williams-limited-to-one-catch-in-win/), no quantified effect claimed. [Titans report](https://www.tennesseetitans.com/news/quick-hits-on-the-titans-from-friday-of-lions-week) confirms Pollard's extraordinary carry load.

Context that is clearly published pregame gets its own source/date fields (not a claim we used it in the original evaluation). Postgame evidence remains separate. No blanket HEALTHY_FULL classification from snap presence. Unresolved injury/usage context remains unresolved; the game statistics describe the observed output but do not become affirmative trend evidence. This fulfills the anomaly investigation principle while explicitly preserving gaps.

## 5. Exact descriptive attribution (not a model)

For a single market the observed result is represented as team market-relevant opportunities × individual share × conversion. Recorded team targets are not pass attempts. Rush denominator uses official team rushes (including QB rushes); for QB use official team attempts and player attempt share; receptions use catch probability conditional on a target. Combined yards are the sum of two separate identities. For 20 pairs the arithmetic change is allocated symmetrically across team volume, individual allocation and conversion by averaging the marginal changes over all six arithmetic orderings. Components sum to the exact observed difference; no causal meaning, fitted weights, prediction, or selection is implied. Three actual pairs withheld because of injury or one-snap relief context (Sanders, London, Jameson Williams); eight not two played games. Even remaining comparisons are labelled descriptive rather than clean healthy-full samples.
- Nico Collins −87 yards: team volume 0, allocation −7.45, conversion −79.55.
- Likely +27 yards: team volume +22.81, allocation +63.44, conversion −59.25. Offset substantial.
- Otton −2 yards: team volume −36.95, allocation −6.64, conversion +41.59.
- Bryant +73 yards: team volume −32.31, allocation +40.30, conversion +65.01.
- Pollard +30 yards: team volume +37.64, allocation +18.01, conversion −25.65.
- Tyson 0 yards change: team volume −25.19, allocation −32.50, conversion +57.69; role/health cause unresolved.

## 6. Durable evidence and next

Files (main, `data/research/ranking_audit/`):
- [official numerical facts](../../data/research/ranking_audit/2026_wk12_wk13_official_player_facts_v5.csv) — 62 actual-status records, individual/team opportunity, lineup and offensive snaps, gamebook URL and line pointers, pregame/postgame context.
- [exact branch grade subset](../../data/research/ranking_audit/2026_wk12_wk13_cohort_archive_grade_rows_v5.csv) — 102 source rows with original source branch/path/full blob SHA.
- [pregame form and official outcome join](../../data/research/ranking_audit/2026_wk12_wk13_player_evidence_join_v5.csv) — 62 records keyed to unchanged V4 form chronology.
- [31-player week comparison](../../data/research/ranking_audit/2026_wk12_wk13_named_player_comparison_v5.csv) — all cohorts, descriptive change components and exclusions.
- `python scripts/research/prism_week12_week13_cohort_v5.py` reproduces join and pair files from committed numerical source facts, selected grade rows, V4 raw form. Tested locally on these same source inputs; original branch files fully hash-verified and exact subset retained. Does not download gamebooks or reproduce their transcription; source pointers support verification. No full canonical clone run.

Next: recover W14 original pregame final ranking artifact if available; expand blinded observational evidence to broader independent cohorts only after explicit documented preregistration. Continue the existing natural game-specific research and optional Week16 pre/post evidence storage. V4's 186 rows remain immutable, V5 fills W12/13 outcomes as a separately linked verified extension, not a rewrite of old records. The evidence is sufficient for a useful audit of these player states, not grounds to claim improved rankings or future accuracy.
