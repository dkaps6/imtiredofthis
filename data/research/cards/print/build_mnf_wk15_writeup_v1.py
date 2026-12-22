"""Week-15 MNF NE @ KC player write-up in the PRISM Broadcast publication layout.

Content is GPT's write-up (PRISM_Week15_MNF_Player_Writeup.docx, relayed by the operator
2026-12-21), laid out without changing its findings. Two lines addressed to Claude were
dropped; the publication caveat they carried is kept as the closing disclaimer.
Run from this folder, then: node render_pdf.js <html> <pdf>.
"""
import html

OUT = 'wk15_2026_mnf_player_writeup_broadcast.html'
e = html.escape

PLAYERS = [
 dict(rank=1, name='Hunter Henry', tag='NE · TE', pos='Tight End', sel='20+ RECEIVING YARDS', odds='−188', kind='ALTERNATE LINE',
      stats=[('PRISM PROJECTION', '32.6 receiving yards'), ('SEASON HIT RATE', '92.3% (12 of 13)'), ('LAST FIVE', '5/5')],
      log=('yards', ['MIA', 'GB', 'DET', 'LAC', 'BUF', 'MIN'], [30, 35, 22, 38, 33, 43], 20),
      evaluation=["Henry presents one of the more consistent receiving-yardage profiles on tonight's slate. His production does not require substantial receiving volume or explosive downfield plays. His established role as New England's primary tight end provides a relatively straightforward path to modest yardage thresholds."],
      evidence=["Averaging 38.2 receiving yards per game this season.", "Recorded at least 20 receiving yards in 12 of 13 appearances.", "Produced 38, 33 and 43 receiving yards in DeVito's three recent starts.", "Received six targets against Minnesota last week.", "Kansas City has allowed the fourth-most receptions to opposing tight ends despite being particularly effective against wide receivers."],
      matchup=["Kansas City's pressure and perimeter coverage could encourage New England to utilize shorter, quicker passing concepts. Henry's underneath and intermediate receiving role fits that potential approach.", "New England also enters as a substantial underdog, potentially creating additional passing opportunities if the Patriots are forced to play from behind."],
      why=["PRISM projects Henry for 32.6 yards against a primary FanDuel line of 26.5. The alternate 20-yard threshold provides another seven yards of protection relative to the main market.", "The combination of role continuity, production with DeVito and the modest yardage requirement explains his original position at the top of the board."],
      risk="DeVito's health, New England's offensive efficiency and any unexpected changes to the Patriots' receiving personnel.",
      sources="NFL game log  •  RotoBaller Week 15 outlook  •  SportsHawk matchup"),
 dict(rank=2, name='Kenneth Walker III', tag='KC · RB', pos='Running Back', sel='2+ RECEPTIONS', odds='−360', kind='ALTERNATE LINE',
      stats=[('PRISM PROJECTION', '2.31 receptions'), ('SEASON HIT RATE', '90% (9 of 10 appearances)'), ('LAST FIVE', '5/5')],
      log=('receptions', ['LAC', 'SEA', 'DEN', 'NYJ', 'LAR', 'CIN'], [2, 4, 4, 4, 3, 3], 2),
      evaluation=["Walker was evaluated specifically as a receiving option rather than solely through his rushing production. His involvement in Kansas City's passing offense is an important component of his current role.", "We investigated his three missed games and confirmed that they resulted from a groin injury, rather than a disappearing offensive role."],
      evidence=["Recorded at least two receptions in nine of ten appearances.", "Recorded three receptions in each of his two games since returning from injury.", "Played approximately 81% of Kansas City's offensive snaps against Cincinnati.", "Ran 21 routes and received four targets in that game.", "Emmett Johnson received no targets in the same contest."],
      matchup=["Walker's receiving involvement creates a different path to production than his rushing-yardage market. Checkdowns, screens and designed short passes can generate receptions without requiring a lengthy gain or an exceptional rushing performance.", "However, we cannot assume that a favorable Kansas City game script automatically produces additional receiving opportunities."],
      why=["The primary receptions line is 2.5, while PRISM projects 2.31. Reducing the threshold to two receptions avoids needing a third catch, which is important given the model's expectation.", "His demonstrated receiving involvement and restored workload explain his high placement, although the heavily juiced price requires particular scrutiny."],
      risk="Reduced passing volume, Emmett Johnson's involvement on third downs, and a price that requires approximately a 78.3% break-even probability.",
      sources="Chiefs game log  •  ABC News injury return  •  FantasyPros Week 15 usage"),
 dict(rank=3, name='Patrick Mahomes', tag='KC · QB', pos='Quarterback', sel='225+ PASSING YARDS', odds='−130', kind='ALTERNATE LINE',
      stats=[('PRISM PROJECTION', '269.8 passing yards'), ('SEASON HIT RATE', '76.9% (10 of 13)'), ('LAST FIVE', '4/5')],
      log=('yards', ['NYJ', 'ATL', 'ARI', 'BUF', 'LAR', 'CIN'], [242, 348, 324, 174, 315, 243], 225),
      evaluation=["Mahomes presents a strong combination of established passing production, an experienced receiving group and a favorable opponent passing-yardage profile.", "His evaluation extends beyond Kansas City's projected offensive success. We specifically considered passing opportunity, efficiency, injury concerns and the potential for Kansas City to reduce passing volume while protecting a lead."],
      evidence=["Averaging 264.7 passing yards per game this season.", "Reached 225 passing yards in ten of thirteen games.", "New England allows 233.1 passing yards per game.", "Produced 324 and 348 passing yards in two games Kansas City won by substantial margins.", "Participated fully in practice despite his recent hamstring concern."],
      matchup=["New England's pass defense represents a more favorable statistical matchup than its tight-end-specific defensive performance might suggest.", "Kansas City's ability to generate passing yardage in comfortable victories is relevant because the spread creates a legitimate concern about second-half passing volume."],
      why=["PRISM's promoted quarterback projection is 269.8 yards against a main line of 228.5. The 225-yard threshold sits below both.", "One important qualification is that PRISM's underlying Monte Carlo and ensemble estimates are lower, approximately 235.7 and 225.3 respectively. Accordingly, the larger promoted projection should not be interpreted as universal model agreement."],
      risk="Hamstring limitations, forecast wind, offensive line availability and Kansas City transitioning to a run-heavy approach.",
      sources="NFL game log  •  Patriots game preview  •  Chiefs injury report  •  FanDuel player report"),
 dict(rank=4, name='Travis Kelce', tag='KC · TE', pos='Tight End', sel='30+ RECEIVING YARDS', odds='−245', kind='ALTERNATE LINE',
      stats=[('PRISM PROJECTION', '45.3 receiving yards'), ('SEASON HIT RATE', '84.6% (11 of 13)'), ('LAST FIVE', '4/5')],
      log=('yards', ['NYJ', 'ATL', 'ARI', 'BUF', 'LAR', 'CIN'], [72, 30, 74, 71, 14, 100], 30),
      evaluation=["Kelce continues to hold a substantial role in Kansas City's passing offense. His route participation, chemistry with Mahomes and ability to generate intermediate receiving yardage remain central to his evaluation.", "However, his name recognition and recent 100-yard game were not reasons to ignore the difficulty of tonight's individual positional matchup."],
      evidence=["Recorded 30 or more receiving yards in 11 of 13 games.", "Averaging approximately 59.3 receiving yards per game.", "Received ten targets and caught seven passes last week.", "Played approximately 87% of offensive snaps and participated in 83.3% of passing routes against Cincinnati."],
      matchup=["New England has been effective against tight ends, allowing 43.9 receiving yards per game to the entire position group, sixth-best in the league. Its linebacker and safety coverage represents a meaningful obstacle.", "This is why we were more conservative with Kelce's yardage threshold rather than blindly relying on his season average."],
      why=["PRISM projects Kelce for 45.3 receiving yards against a primary line of 41.5. The 30-yard alternate reduces the required production by nearly 28% relative to the main market.", "His underlying receiving involvement remains encouraging, but the opponent-specific concern prevents a higher ranking."],
      risk="New England's tight-end coverage, competition from Kansas City's other receivers and reduced overall passing volume.",
      sources="Chiefs game log  •  NFL Cincinnati gamebook  •  FantasyPros Week 15 usage  •  Patriots matchup analysis"),
 dict(rank=5, name='Noah Gray', tag='KC · TE', pos='Tight End', sel='OVER 10.5 RECEIVING YARDS', odds='−113', kind='MAIN LINE',
      stats=[('PRISM PROJECTION', '16.6 receiving yards'), ('SEASON HIT RATE', '76.9% (10 of 13)'), ('LAST FIVE', '4/5')],
      log=('yards', ['NYJ', 'ATL', 'ARI', 'BUF', 'LAR', 'CIN'], [11, 6, 21, 23, 21, 34], 10.5),
      evaluation=["Gray offers a completely different statistical profile from Kelce. His receiving role is smaller, but the market also requires considerably less production.", "We evaluated his individual involvement in Kansas City's multiple-tight-end personnel packages rather than treating him as an extension of Kelce's production."],
      evidence=["Exceeded 10.5 receiving yards in ten of thirteen games.", "Averaging 22.2 receiving yards per game.", "Recorded 21, 23, 21 and 34 receiving yards over his last four games.", "Averages approximately 11.1 yards per reception.", "Played approximately 48% of snaps and participated in 30.6% of routes last week."],
      matchup=["Gray's threshold can be reached through one intermediate reception or two shorter completions. That provides a relatively low statistical requirement, but his route participation means his opportunity is substantially less reliable than Kelce's.", "New England's strong tight-end defense applies to Gray as well, and the two Kansas City tight ends share a finite pool of receiving opportunities."],
      why=["PRISM projects 16.6 yards against the 10.5-yard main line. Its archived simulation estimates a 62.3% probability of exceeding that threshold, compared with a 53.1% break-even probability at the captured price.", "That is a modeled difference, not a demonstrated long-term betting edge."],
      risk="Limited target volume, strong opposing positional defense and the possibility of finishing with one short reception or no receptions.",
      sources="Chiefs game log  •  FantasyPros Week 15 usage"),
]
BOARD = [(1, 'Hunter Henry', '20+ receiving yards', '−188', '32.6 yards', '12/13'),
         (2, 'Kenneth Walker III', '2+ receptions', '−360', '2.31 receptions', '9/10'),
         (3, 'Patrick Mahomes', '225+ passing yards', '−130', '269.8 yards', '10/13'),
         (4, 'Travis Kelce', '30+ receiving yards', '−245', '45.3 yards', '11/13'),
         (5, 'Noah Gray', 'Over 10.5 receiving yards', '−113', '16.6 yards', '10/13')]
METHOD = [("Player identity", "Established abilities, production profile and individual reliability."),
          ("Current role", "Snap participation, route involvement, workload and opportunity distribution."),
          ("Recent form", "Investigation of injuries, absences, quarterback changes and abnormal performances."),
          ("Opponent analysis", "Team defense, position-specific matchup and relevant personnel."),
          ("Game environment", "Expected game script, tempo, weather and offensive efficiency."),
          ("Model validation", "Independent PRISM projections and underlying component agreement."),
          ("Market comparison", "Evaluation of main lines, alternate thresholds and their corresponding prices."),
          ("Risk assessment", "Identification of realistic scenarios in which each selection fails."),
          ("Final verification", "Official inactives, personnel changes and current market pricing.")]

CREST = ('<path d="M10 6 H90 V58 C90 84 70 98 50 106 C30 98 10 84 10 58 Z" fill="#13213b" stroke="#ffcf3f" stroke-width="5"/>'
         '<polygon points="50,24 28,70 72,70" fill="#f2f5fa"/><polygon points="50,24 50,70 72,70" fill="#c9d4e4"/>'
         '<rect x="22" y="80" width="56" height="5" fill="#ffcf3f"/>'
         '<text x="108" y="74" font-size="74" font-family="Teko" font-weight="700" fill="#f2f5fa">PRISM</text>'
         '<text x="110" y="98" font-size="17" fill="#ffcf3f" letter-spacing="5" font-weight="700">FOOTBALL MODEL</text>')

def chart(log):
    unit, opps, vals, thr = log
    top = max(max(vals), thr) * 1.15
    bars = ''
    for o, v in zip(opps, vals):
        h = v / top * 100
        hit = v > thr
        bars += (f'<div class="bc"><div class="bv">{v:g}</div><div class="bar {"hit" if hit else "miss"}" style="height:{h:.1f}%"></div>'
                 f'<div class="bo">{o}</div></div>')
    tl = thr / top * 100
    return (f'<div class="chart"><div class="ct">RECENT GAMES · {unit.upper()} vs THRESHOLD {thr:g}</div>'
            f'<div class="plot"><div class="thr" style="bottom:calc({tl:.1f}% + 18px)"><span>{thr:g}</span></div>{bars}</div></div>')

def player_page(p, n, total):
    st = ''.join(f'<div class="st"><div class="k">{k}</div><div class="v">{e(v)}</div></div>' for k, v in p['stats'])
    paras = lambda xs: ''.join(f'<p>{e(x)}</p>' for x in xs)
    ev = ''.join(f'<li>{e(x)}</li>' for x in p['evidence'])
    return f'''<div class="page">{band()}
<div class="ph"><div class="big">{p["rank"]}</div><div class="pm"><div class="nm">{e(p["name"])} <span class="tag">{p["tag"]}</span></div>
<div class="sel">{e(p["sel"])}</div><div class="kind">{p["kind"]} · NE @ KC · MON 8:15 PM ET</div></div><div class="od">{p["odds"]}<div class="odl">FANDUEL</div></div></div>
<div class="stats">{st}</div>
{chart(p["log"])}
<div class="cols"><div class="col"><h3>PLAYER EVALUATION</h3>{paras(p["evaluation"])}<h3>MATCHUP AND GAME SCRIPT</h3>{paras(p["matchup"])}</div>
<div class="col"><h3>SUPPORTING FOOTBALL EVIDENCE</h3><ul>{ev}</ul><h3>WHY THIS THRESHOLD</h3>{paras(p["why"])}</div></div>
<div class="risk"><b>PRIMARY RISK</b> {e(p["risk"])}</div>
<div class="src">Sources: {e(p["sources"])}</div>{foot(n, total)}</div>'''

def band():
    return (f'<div class="run"><svg viewBox="0 0 330 110">{CREST}</svg>'
            f'<div class="t">MONDAY NIGHT FOOTBALL<br>WEEK 15 · MON DEC 21</div></div>')
def foot(n, total):
    return (f'<div class="foot"><span>PRISM · PLAYER ROLE &amp; INDIVIDUAL SITUATION MODEL</span><span>{n} / {total}</span></div>')

css = """
@page{size:8.5in 11in;margin:0}*{box-sizing:border-box}body{margin:0;background:#0b1424;font-family:Inter,Arial,Helvetica,sans-serif;color:#13213b}
.page{width:8.5in;height:11in;background:#f2f5fa;position:relative;overflow:hidden;page-break-after:always;padding:0 0.45in}
.run{display:flex;align-items:center;justify-content:space-between;background:#13213b;margin:0 -0.45in 14px;padding:10px 0.45in;border-bottom:4px solid #ffcf3f}
.run svg{height:54px}.run .t{color:#ffcf3f;font-family:'Barlow Condensed',Arial;font-weight:800;letter-spacing:2px;text-align:right;font-size:16px;line-height:1.25}
h1{font-family:Teko,Arial;font-weight:700;font-size:54px;line-height:.9;margin:6px 0 0;letter-spacing:.5px}
.matchup{font-family:'Barlow Condensed',Arial;font-weight:800;font-size:22px;letter-spacing:1.5px;color:#4a5a78;margin:4px 0 10px}
.intro{font-size:12.5px;line-height:1.5;margin:0 0 12px}
.note{font-size:11px;color:#7a2b22;font-weight:700;margin:0 0 10px}
table.board{width:100%;border-collapse:collapse;font-size:13px;background:#fff}
.board th{background:#13213b;color:#ffcf3f;font-family:'Barlow Condensed',Arial;font-weight:800;letter-spacing:1.2px;font-size:13px;text-align:left;padding:8px}
.board td{padding:9px 8px;border-bottom:1px solid #dde3ee}.board td.r{font-family:Teko,Arial;font-size:26px;font-weight:700;width:40px}
.board td.o{font-weight:900;font-size:15px}.board td.p{font-weight:800}
.ph{display:flex;align-items:center;gap:14px;margin-bottom:10px}
.big{font-family:Teko,Arial;font-weight:700;font-size:86px;line-height:.8;color:#13213b;width:58px;text-align:center}
.pm{flex:1}.nm{font-family:Teko,Arial;font-weight:600;font-size:38px;line-height:.95}
.tag{font-family:'Barlow Condensed',Arial;font-size:15px;font-weight:800;background:#13213b;color:#ffcf3f;padding:2px 7px;border-radius:2px;vertical-align:middle;letter-spacing:1px}
.sel{font-family:'Barlow Condensed',Arial;font-weight:800;font-size:25px;letter-spacing:1px;margin-top:3px}
.kind{font-size:10.5px;font-weight:700;letter-spacing:1.2px;color:#4a5a78}
.od{font-family:Teko,Arial;font-weight:700;font-size:54px;line-height:.9;text-align:right;color:#13213b}.odl{font-family:'Barlow Condensed',Arial;font-size:12px;letter-spacing:2px;color:#4a5a78;font-weight:800}
.stats{display:flex;gap:8px;margin-bottom:10px}.st{flex:1;background:#13213b;color:#f2f5fa;padding:7px 10px;border-radius:3px}
.st .k{font-family:'Barlow Condensed',Arial;font-size:11.5px;letter-spacing:1.5px;color:#ffcf3f;font-weight:800}.st .v{font-weight:800;font-size:14px;margin-top:2px}
.chart{background:#fff;border:1px solid #dde3ee;border-radius:3px;padding:8px 12px 6px;margin-bottom:10px}
.ct{font-family:'Barlow Condensed',Arial;font-weight:800;font-size:12px;letter-spacing:1.5px;color:#4a5a78}
.plot{position:relative;height:118px;display:flex;align-items:flex-end;gap:16px;padding:0 36px 0 6px}
.bc{flex:1;height:100%;display:flex;flex-direction:column;justify-content:flex-end;align-items:center}
.bv{font-weight:900;font-size:12px;margin-bottom:2px}.bar{width:100%;border-radius:2px 2px 0 0}.bar.hit{background:#13213b}.bar.miss{background:#b9c3d4}
.bo{font-family:'Barlow Condensed',Arial;font-weight:800;font-size:12px;letter-spacing:1px;height:18px;line-height:18px}
.thr{position:absolute;left:0;right:0;border-top:2px dashed #ffcf3f;z-index:2}.thr span{position:absolute;right:0;top:-9px;background:#ffcf3f;color:#13213b;font-weight:900;font-size:10.5px;padding:1px 5px;border-radius:2px}
.cols{display:flex;gap:18px}.col{flex:1}
h3{font-family:'Barlow Condensed',Arial;font-weight:800;font-size:14px;letter-spacing:1.5px;margin:8px 0 4px;border-bottom:2px solid #13213b;padding-bottom:2px}
p{font-size:11.2px;line-height:1.45;margin:0 0 6px}ul{margin:0 0 6px;padding-left:16px}li{font-size:11.2px;line-height:1.4;margin-bottom:3px}
.risk{background:#fff4f2;border-left:6px solid #c0392b;padding:8px 10px;font-size:11.5px;margin-top:8px}.risk b{font-family:'Barlow Condensed',Arial;letter-spacing:1.5px;color:#c0392b;margin-right:6px;font-size:13px}
.src{font-size:9.5px;color:#4a5a78;margin-top:6px}
.foot{position:absolute;bottom:12px;left:0.45in;right:0.45in;display:flex;justify-content:space-between;font-size:9px;color:#4a5a78;letter-spacing:1px}
ol.m{padding-left:20px;margin:6px 0}ol.m li{font-size:12.5px;margin-bottom:6px}
.disc{background:#13213b;color:#f2f5fa;padding:12px 14px;border-radius:3px;font-size:11.5px;line-height:1.5;margin-top:12px}.disc b{color:#ffcf3f}
"""
total = 2 + len(PLAYERS)
rows = ''.join(f'<tr><td class="r">{r}</td><td class="p">{e(n)}</td><td>{e(m)}</td><td class="o">{o}</td><td>{e(pr)}</td><td>{h}</td></tr>' for r, n, m, o, pr, h in BOARD)
cover = f'''<div class="page">{band()}
<h1>MONDAY NIGHT FOOTBALL</h1><div class="matchup">NEW ENGLAND PATRIOTS AT KANSAS CITY CHIEFS · DECEMBER 21, 2026</div>
<p class="intro">The full player-by-player write-up for our five ranked selections. The original ranking is preserved, and each selection was rechecked against the archived PRISM projections, FanDuel lines, player game logs and supporting football evidence.</p>
<h3>CURRENT RANKED BOARD</h3>
<p class="note">Provisional pregame board. Prices captured at 12:35 PM ET. Final inactive and pricing reconciliation remains pending.</p>
<table class="board"><tr><th>RANK</th><th>PLAYER</th><th>MARKET</th><th>ODDS</th><th>PRISM PROJECTION</th><th>SEASON</th></tr>{rows}</table>
<div class="src">Sources: PRISM archived model board  •  FanDuel price capture</div>{foot(1, total)}</div>'''
pages = [cover] + [player_page(p, i + 2, total) for i, p in enumerate(PLAYERS)]
mlist = ''.join(f'<li><b>{e(a)}:</b> {e(b)}</li>' for a, b in METHOD)
pages.append(f'''<div class="page">{band()}
<h1>PRISM EVALUATION METHODOLOGY</h1><div class="matchup">HOW EVERY SELECTION IS EVALUATED</div>
<p class="intro">Every selection is evaluated independently through:</p><ol class="m">{mlist}</ol>
<p class="intro">Our objective is not to identify a predetermined number of selections. It is to identify individual player outcomes supported by multiple independent forms of football and statistical evidence.</p>
<div class="disc"><b>HIT RATES ARE NOT PROBABILITIES.</b> Season and recent hit rates describe what has happened; PRISM projections are expected production. Neither is a forecast probability of any selection winning. The archived data supports these evaluations, but the board is not yet officially locked, and no sustained profitable edge or guaranteed outcome has been established.</div>
{foot(total, total)}</div>''')
open(OUT, 'w').write(f'<!doctype html><html><head><meta charset="utf-8"><link rel="stylesheet" href="fonts.css"><style>{css}</style></head><body>{"".join(pages)}</body></html>')
print('wrote', OUT, len(pages), 'pages')
