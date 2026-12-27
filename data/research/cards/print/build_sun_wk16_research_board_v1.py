"""Week-16 Sunday updated research board + full player breakdown, PRISM Broadcast layout.

Content is GPT's (relayed by the operator 2026-12-27), laid out without changing its findings.
Before printing, every FD price was checked against the 11:50 AM ET prices-only capture
(data/research/prices/raw_2026_wk16_sun_refresh.csv) and every PRISM number against the board's
model_proj (run 52121920620, archived 2026-12-27T14:27:48Z): all 17 match. The last-five charts
are nflverse weekly player stats (each matches GPT's "most recently" record).
Run from this folder, then: node render_pdf.js <html> <pdf>.
"""
import html

OUT = 'wk16_2026_sun_research_board_broadcast.html'
e = html.escape
CLS = {'Corroborated': ('#2f9e5b', 'CORROBORATED EVIDENCE'),
       'Mixed': ('#d4a017', 'MIXED BUT SUBSTANTIAL SUPPORTING EVIDENCE'),
       'Conditional': ('#e07b24', 'CONDITIONAL EVIDENCE'),
       'Thin': ('#c0392b', 'THIN SUPPORTING EVIDENCE')}
KO = {'CAR @ PIT': '1:00', 'TEN @ LV': '4:05', 'ARI @ NO': '1:00', 'JAX @ DAL': '8:20', 'NE @ NYJ': '1:00',
      'SF @ KC': '4:25', 'CLE @ BAL': '1:00'}

# board: player, matchup (as GPT wrote it), exact line, odds, prism, class
# detail: tag, game, selection, unit, line used for hits, threshold shown, season, last5, log, bullets, risk, verdict
P = [
 dict(n='Bryce Young', mu='CAR–PIT', ex='200+ pass yds', od=-245, pr='245.8', c='Corroborated', tag='CAR · QB', g='CAR @ PIT',
      sel='200+ passing yards', unit='passing yards', line=199.5, thr=200, sea='13/14', l5='5/5',
      log=[('W11', 'BAL', 254), ('W12', 'TB', 304), ('W13', 'MIN', 255), ('W14', 'NO', 312), ('W15', 'CIN', 340)],
      b=["Historical performance: 13/14 games and 5/5 most recently at this threshold.",
         "Opportunity: Controls approximately 99% of Carolina's passing attempts.",
         "Efficiency: Averaging 7.79 yards per attempt. At that historical efficiency, approximately 26 attempts would produce 200 yards.",
         "Matchup: Our opponent-adjusted research shows Pittsburgh allowing starting quarterbacks approximately 10.8 additional passing yards relative to their respective averages.",
         "Availability: Jalen Coker is active. Darren Waller and Ikem Ekwonu are inactive, creating some offensive-line and personnel uncertainty."],
      risk="Pittsburgh's pass rush disrupting efficiency or Carolina experiencing an unusually low passing-volume game.",
      v="Strong alignment between individual opportunity, historical production and the model."),
 dict(n='Ashton Jeanty', mu='LV–TEN', ex='25+ rec yds', od=-220, pr='37.5', c='Corroborated', tag='LV · RB', g='TEN @ LV',
      sel='25+ receiving yards', unit='receiving yards', line=24.5, thr=25, sea='12/14', l5='5/5',
      log=[('W10', 'SEA', 46), ('W11', 'DEN', 90), ('W12', 'CLE', 66), ('W14', 'LAC', 29), ('W15', 'DEN', 86)],
      b=["Historical performance: 12/14 games and 5/5 most recently.",
         "Opportunity: His receiving involvement remains meaningful despite commanding only approximately 50% of team rushing attempts.",
         "Efficiency: Averaging 8.19 receiving yards per target, with a 73.8% catch rate.",
         "Matchup: Tennessee allowed primary running backs approximately 5.4 additional receiving yards relative to their own averages in our defensive research.",
         "Threshold difficulty: Approximately three targets at his historical efficiency would produce 25 yards.",
         "Pricing: Improved from -250 to -220."],
      risk="Reduced passing volume or changes to the backfield's receiving responsibilities. Official afternoon inactives remain pending.",
      v="His receiving role has independent support rather than relying solely on his rushing workload."),
 dict(n='Tetairoa McMillan', mu='CAR–PIT', ex='40+ rec yds', od=-470, pr='66.2', c='Corroborated', tag='CAR · WR', g='CAR @ PIT',
      sel='40+ receiving yards', unit='receiving yards', line=39.5, thr=40, sea='12/14', l5='5/5',
      log=[('W11', 'BAL', 71), ('W12', 'TB', 77), ('W13', 'MIN', 94), ('W14', 'NO', 71), ('W15', 'CIN', 171)],
      b=["Historical performance: 12/14 games and 5/5 most recently.",
         "Opportunity: 25% season target share and 23% recent target share.",
         "Participation: Approximately 94% route participation in Week 15.",
         "Efficiency: Averaging 9.95 yards per target and commanding 39% of Carolina's air yards.",
         "Matchup: Pittsburgh's yardage defense against primary receivers is approximately neutral in our opponent-adjusted research.",
         "Availability: Coker's activation provides clarity around the receiving personnel, although his workload is not guaranteed."],
      risk="Expensive pricing and the possibility that Carolina's passing efficiency declines. His Week 15 explosive production should not be considered a recurring baseline.",
      v="Strong individual role and production evidence, with pricing being the principal limitation."),
 dict(n='Cam Ward', mu='TEN–LV', ex='225+ pass yds', od=-130, pr='261.8', c='Mixed', tag='TEN · QB', g='TEN @ LV',
      sel='225+ passing yards', unit='passing yards', line=224.5, thr=225, sea='7/14', l5='5/5',
      log=[('W11', 'DAL', 248), ('W12', 'JAX', 253), ('W13', 'WAS', 285), ('W14', 'DET', 256), ('W15', 'IND', 249)],
      b=["Historical performance: 7/14 games, but 5/5 most recently.",
         "Opportunity: Controls virtually 100% of Tennessee's passing attempts.",
         "Efficiency: Averaging 6.60 yards per attempt.",
         "Matchup: Las Vegas allowed starting quarterbacks approximately 31.2 additional passing yards relative to their respective averages.",
         "Model: PRISM projects substantial production above the threshold.",
         "Pricing: Improved from -136 to -130."],
      risk="At historical efficiency, Ward needs approximately 34 attempts to produce 225 yards. That's close to Tennessee's historical passing opportunity pool, meaning a lower-volume game could create difficulty.",
      v="Strong recent trend and matchup, but the full-season record does not support treating recent success as automatic."),
 dict(n='Trey McBride', mu='ARI–NO', ex='40+ rec yds', od=-400, pr='44.1', c='Mixed', tag='ARI · TE', g='ARI @ NO',
      sel='40+ receiving yards', unit='receiving yards', line=39.5, thr=40, sea='12/14', l5='4/5',
      log=[('W10', 'LA', 37), ('W11', 'KC', 54), ('W12', 'WAS', 67), ('W13', 'PHI', 64), ('W15', 'NYJ', 71)],
      b=["Historical performance: 12/14 games and 4/5 most recently.",
         "Opportunity: 29% season target share and 26% recent share.",
         "Participation: Approximately 91% recent route participation.",
         "Efficiency: Averaging 6.50 yards per target.",
         "Threshold difficulty: Approximately six targets at historical efficiency."],
      risk="New Orleans has been one of the more restrictive defenses against primary tight ends in our matchup research. Arizona's quarterback transition introduces additional uncertainty around conversion efficiency.",
      v="Outstanding individual involvement, but the defensive matchup and price prevent an uncomplicated assessment."),
 dict(n='Javonte Williams', mu='DAL–JAX', ex='40+ rush yds', od=-250, pr='58.2', c='Mixed', tag='DAL · RB', g='JAX @ DAL',
      sel='40+ rushing yards', unit='rushing yards', line=39.5, thr=40, sea='12/14', l5='4/5',
      log=[('W10', 'SF', 63), ('W11', 'TEN', 67), ('W12', 'PHI', 101), ('W13', 'SEA', 32), ('W15', 'LA', 65)],
      b=["Historical performance: 12/14 games and 4/5 most recently.",
         "Opportunity: 67% season carry share and 64% recent carry share.",
         "Efficiency: Averaging 3.89 yards per carry.",
         "Threshold difficulty: Approximately 10–11 carries at historical efficiency.",
         "Pricing: Improved from -260 to -250."],
      risk="Jacksonville ranked as the most restrictive defense against primary running-back rushing production in our opponent-adjusted research. Dallas falling behind could also reduce the total rushing opportunity pool.",
      note="This is particularly relevant to our earlier backtesting discovery: maintaining a strong carry share does not protect a running back against his team abandoning the run.",
      v="Strong workload evidence, difficult matchup and meaningful game-script vulnerability."),
 dict(n='Geno Smith', mu='NYJ–NE', ex='O211.5 pass yds', od=-113, pr='236.2', c='Mixed', tag='NYJ · QB', g='NE @ NYJ',
      sel='Over 211.5 passing yards', unit='passing yards', line=211.5, thr=211.5, sea='8/14', l5='2/5', main=True,
      log=[('W10', 'BUF', 148), ('W11', 'LAC', 176), ('W12', 'MIA', 243), ('W14', 'DEN', 171), ('W15', 'ARI', 261)],
      b=["Historical performance: 8/14 games, but 2/5 most recently.",
         "Opportunity: Approximately 97% recent passing-attempt share.",
         "Efficiency: Averaging 7.75 yards per attempt.",
         "Threshold difficulty: Approximately 27–28 attempts at historical efficiency.",
         "Availability: Christian Gonzalez is active for New England. Jets guard Dylan Parham is inactive."],
      risk="Recent efficiency has been highly inconsistent. Smith produced 261 yards on 23 attempts in Week 15 but only 171 yards on 39 attempts in Week 14.",
      v="Strong model support and reliable quarterback role, but opportunity volume alone does not ensure sufficient production."),
 dict(n='Chris Olave', mu='NO–ARI', ex='40+ rec yds', od=-500, pr='60.0', c='Mixed', tag='NO · WR', g='ARI @ NO',
      sel='40+ receiving yards', unit='receiving yards', line=39.5, thr=40, sea='12/14', l5='4/5',
      log=[('W11', 'CHI', 102), ('W12', 'CIN', 129), ('W13', 'GB', 9), ('W14', 'CAR', 146), ('W15', 'TB', 104)],
      b=["Historical performance: 12/14 games and 4/5 most recently.",
         "Opportunity: Consistent 28% season and recent target share.",
         "Participation: 100% route participation in Week 15.",
         "Efficiency: Averaging 9.15 yards per target.",
         "Air yards: Commands approximately 50% of New Orleans' air yards.",
         "Availability: Spencer Rattler remains the quarterback following Tyler Shough's confirmed absence."],
      risk="Arizona has been relatively restrictive against primary wide receivers, and the price is expensive. Olave's recent explosive reception should not be projected as a weekly occurrence.",
      v="Extremely strong individual involvement, with matchup and pricing considerations limiting the overall assessment."),
 dict(n='Brock Purdy', mu='SF–KC', ex='200+ pass yds', od=-490, pr='249.9', c='Mixed', tag='SF · QB', g='SF @ KC',
      sel='200+ passing yards', unit='passing yards', line=199.5, thr=200, sea='12/13', l5='5/5',
      log=[('W10', 'DAL', 389), ('W11', 'MIN', 255), ('W13', 'NYG', 308), ('W14', 'LA', 217), ('W15', 'LAC', 327)],
      b=["Historical performance: 12/13 games and 5/5 most recently.",
         "Opportunity: Controls virtually 100% of San Francisco's passing attempts.",
         "Efficiency: Averaging 9.03 yards per attempt.",
         "Threshold difficulty: Approximately 22–23 attempts at historical efficiency.",
         "Model: PRISM projects close to 250 passing yards."],
      risk="Kansas City's defensive matchup, offensive-line availability and changes to receiving personnel could affect his normally excellent efficiency. Afternoon availability confirmation remains outstanding.",
      v="Very strong historical production, but expensive pricing and personnel dependencies remain."),
 dict(n='Mason Taylor', mu='NYJ–NE', ex='20+ rec yds', od=-146, pr='26.6', c='Mixed', tag='NYJ · TE', g='NE @ NYJ',
      sel='20+ receiving yards', unit='receiving yards', line=19.5, thr=20, sea='8/12', l5='5/5',
      log=[('W10', 'BUF', 20), ('W11', 'LAC', 25), ('W12', 'MIA', 50), ('W14', 'DEN', 54), ('W15', 'ARI', 47)],
      b=["Historical performance: 8/12 games and 5/5 most recently in our threshold dataset.",
         "Opportunity: Stable 13% target share.",
         "Efficiency: Averaging 8.17 yards per target.",
         "Threshold difficulty: Approximately 2.5 targets at historical efficiency.",
         "Pricing: Worsened from -128 to -146."],
      risk="Taylor participated in only approximately 56% of passing routes in Week 15. His rotation and New England's relatively restrictive tight-end defense create opportunity uncertainty.",
      v="Supportive recent results, but less reliable participation than some of the primary receiving options."),
 dict(n='Mark Andrews', mu='BAL–CLE', ex='10+ rec yds', od=-450, pr='24.4', c='Mixed', tag='BAL · TE', g='CLE @ BAL',
      sel='10+ receiving yards', unit='receiving yards', line=9.5, thr=10, sea='13/14', l5='5/5',
      log=[('W10', 'LAC', 82), ('W11', 'CAR', 14), ('W12', 'HOU', 20), ('W14', 'TB', 19), ('W15', 'PIT', 23)],
      b=["Historical performance: 13/14 games and 5/5 most recently.",
         "Efficiency: Averaging 6.27 yards per target.",
         "Threshold difficulty: Approximately two targets at historical efficiency.",
         "Opportunity: Still involved in Baltimore's offense, although his target share has declined from 16% seasonally to 11% recently."],
      risk="Cleveland ranks among the more restrictive defenses against primary tight ends. Other Baltimore tight ends are also distributing receiving opportunities.",
      v="Historical evidence supports the low threshold, but reduced involvement and expensive pricing deserve attention."),
 dict(n='Hunter Henry', mu='NE–NYJ', ex='20+ rec yds', od=-320, pr='34.2', c='Conditional', tag='NE · TE', g='NE @ NYJ',
      sel='20+ receiving yards', unit='receiving yards', line=19.5, thr=20, sea='13/14', l5='5/5',
      log=[('W10', 'DET', 22), ('W12', 'LAC', 38), ('W13', 'BUF', 33), ('W14', 'MIN', 43), ('W15', 'KC', 40)],
      b=["Historical performance: 13/14 games and 5/5 most recently.",
         "Opportunity: Consistent 15% target share.",
         "Efficiency: Averaging 9.10 yards per target and an 83.1% catch rate.",
         "Matchup: The Jets have allowed primary tight ends approximately seven additional receiving yards relative to their respective averages.",
         "Availability: Tommy DeVito is confirmed active."],
      risk="DeVito's chest injury, Henry's rotating route participation and competition from Eli Raridon. The odds also worsened from -300 to -320.",
      v="Strong historical and matchup evidence, with some remaining quarterback-related uncertainty."),
 dict(n='Trevor Lawrence', mu='JAX–DAL', ex='250+ pass yds', od=-125, pr='266.9', c='Conditional', tag='JAX · QB', g='JAX @ DAL',
      sel='250+ passing yards', unit='passing yards', line=249.5, thr=250, sea='5/13', l5='3/5',
      log=[('W10', 'TEN', 352), ('W11', 'NYG', 301), ('W12', 'TEN', 258), ('W13', 'CHI', 149), ('W14', 'PIT', 175)],
      b=["Historical performance: 5/13 games and 3/5 most recently.",
         "Opportunity: Historically controls virtually all Jacksonville passing attempts when healthy.",
         "Efficiency: Averaging 7.86 yards per attempt.",
         "Matchup: Dallas allowed starting quarterbacks approximately 21.5 additional passing yards relative to their respective averages.",
         "Threshold difficulty: Approximately 32 attempts at historical efficiency."],
      risk="Lawrence is returning from a concussion after missing Week 15. Jacksonville's passing distribution under its backup quarterback cannot necessarily be transferred directly to Lawrence.",
      v="Supportive matchup and model projection, offset by return-to-play and volume uncertainty."),
 dict(n='DK Metcalf', mu='PIT–CAR', ex='40+ rec yds', od=-140, pr='48.1', c='Conditional', tag='PIT · WR', g='CAR @ PIT',
      sel='40+ receiving yards', unit='receiving yards', line=39.5, thr=40, sea='8/14', l5='3/5',
      log=[('W11', 'PHI', 2), ('W12', 'DEN', 36), ('W13', 'HOU', 59), ('W14', 'JAX', 91), ('W15', 'BAL', 67)],
      b=["Historical performance: 8/14 games and 3/5 most recently.",
         "Opportunity: Approximately 22% recent target share.",
         "Participation: 100% route participation in Week 15.",
         "Air yards: Commands approximately 46% of Pittsburgh's air yards.",
         "Matchup: Carolina has allowed primary receivers approximately 13.9 additional receiving yards relative to their averages."],
      risk="Will Howard is making his first NFL start. Metcalf's deeper receiving role means quarterback accuracy, protection and passing depth are especially important.",
      v="Favorable individual role and matchup, but the quarterback transition prevents confidently extrapolating historical conversion rates."),
 dict(n='Germie Bernard', mu='PIT–CAR', ex='25+ rec yds', od=-132, pr='36.7', c='Conditional', tag='PIT · WR', g='CAR @ PIT',
      sel='25+ receiving yards', unit='receiving yards', line=24.5, thr=25, sea='9/14', l5='4/5',
      log=[('W11', 'PHI', 40), ('W12', 'DEN', 58), ('W13', 'HOU', 7), ('W14', 'JAX', 26), ('W15', 'BAL', 46)],
      b=["Historical performance: 9/14 games and 4/5 most recently in our threshold dataset.",
         "Opportunity: 16% recent target share and nine targets in Week 15.",
         "Participation: Approximately 91% route participation in Week 15.",
         "Efficiency: Averaging 6.40 yards per target.",
         "Threshold difficulty: Approximately four targets at historical efficiency."],
      risk="Howard's first NFL start creates uncertainty around target distribution. Bernard's previous nine-target game occurred under a different quarterback situation and cannot automatically be repeated.",
      v="Supportive recent involvement, with uncertainty around the new offensive environment."),
 dict(n='Mack Hollins', mu='NE–NYJ', ex='25+ rec yds', od=-210, pr='31.1', c='Conditional', tag='NE · WR', g='NE @ NYJ',
      sel='25+ receiving yards', unit='receiving yards', line=24.5, thr=25, sea='8/10', l5='4/5',
      log=[('W10', 'DET', 48), ('W12', 'LAC', 32), ('W13', 'BUF', 42), ('W14', 'MIN', 14), ('W15', 'KC', 33)],
      b=["Historical performance: 8/10 games and 4/5 most recently.",
         "Opportunity: His target share has increased from 19% seasonally to 23% recently.",
         "Participation: Approximately 90% route participation in Week 15.",
         "Efficiency: Averaging 7.39 yards per target.",
         "Availability: DeVito is confirmed active."],
      risk="The Jets ranked as the second-most restrictive defense against primary wide receivers in our opponent-adjusted yardage research. Pricing also worsened from -194 to -210.",
      v="Improved individual opportunity, offset by a difficult defensive matchup."),
 dict(n='Fernando Mendoza', mu='LV–TEN', ex='225+ pass yds', od=-130, pr='248.2', c='Thin', tag='LV · QB', g='TEN @ LV',
      sel='225+ passing yards', unit='passing yards', line=224.5, thr=225, sea='1/6', l5='1/5',
      log=[('W10', 'SEA', 143), ('W11', 'DEN', 267), ('W12', 'CLE', 174), ('W14', 'LAC', 211), ('W15', 'DEN', 224)],
      b=["Historical performance: 1/6 games at this threshold.",
         "Opportunity: Approximately 91% recent passing-attempt share.",
         "Efficiency: Averaging 7.31 yards per attempt.",
         "Matchup: Tennessee has been highly accommodating to opposing quarterback passing production.",
         "Threshold difficulty: Approximately 31 attempts at historical efficiency."],
      risk="His actual threshold performance does not corroborate the favorable model projection. Recent outputs of 224 and 211 passing yards illustrate how close he can come without clearing the original threshold.",
      v="Favorable matchup and projection, but insufficient individual historical threshold support."),
]
UNIT_PR = {'passing yards': 'passing yards', 'receiving yards': 'receiving yards', 'rushing yards': 'rushing yards'}

CREST = ('<path d="M10 6 H90 V58 C90 84 70 98 50 106 C30 98 10 84 10 58 Z" fill="#13213b" stroke="#ffcf3f" stroke-width="5"/>'
         '<polygon points="50,24 28,70 72,70" fill="#f2f5fa"/><polygon points="50,24 50,70 72,70" fill="#c9d4e4"/>'
         '<rect x="22" y="80" width="56" height="5" fill="#ffcf3f"/>'
         '<text x="108" y="74" font-size="74" font-family="Teko" font-weight="700" fill="#f2f5fa">PRISM</text>'
         '<text x="110" y="98" font-size="17" fill="#ffcf3f" letter-spacing="5" font-weight="700">FOOTBALL MODEL</text>')
amer = lambda a: f"+{a}" if a > 0 else f"−{abs(a)}"
dash = lambda s: s.replace(' -', ' −')


def bullet(s):
    k, _, rest = s.partition(': ')
    return f'<li><b>{e(k)}:</b> {e(dash(rest))}</li>'


def chip(c):
    return f'<span class="chip" style="background:{CLS[c][0]}">{c.upper()}</span>'


def chart(p):
    vals = [v for _, _, v in p['log']]
    top = max(max(vals), p['thr']) * 1.2
    bars = ''.join(f'<div class="bc"><div class="bar {"hit" if v > p["line"] else "miss"}" style="height:{v / top * 100:.1f}%">'
                   f'<span class="bv">{v:g}</span></div></div>' for _, _, v in p['log'])
    labs = ''.join(f'<div class="bo">{o}<i>{w}</i></div>' for w, o, _ in p['log'])
    shown = f"{p['thr']:g}+" if not p.get('main') else f"O{p['thr']:g}"
    return (f'<div class="chart"><div class="ct">LAST FIVE GAMES · {p["unit"].upper()} vs {shown}</div>'
            f'<div class="plot">{bars}<div class="thr" style="bottom:{p["thr"] / top * 100:.1f}%"><span>{shown}</span></div></div>'
            f'<div class="labs">{labs}</div></div>')


def block(p, i, head):
    col = CLS[p['c']][0]
    sec = f'<div class="sec" style="border-color:{col}"><span style="color:{col}">■</span> {CLS[p["c"]][1]}</div>' if head else ''
    kind = 'MAIN LINE' if p.get('main') else 'ALTERNATE LINE'
    note = f'<p class="nt">{e(p["note"])}</p>' if p.get('note') else ''
    return f'''<div class="pb">{sec}
<div class="ph"><div class="big">{i}</div><div class="pm"><div class="nm">{e(p["n"])} <span class="tag">{p["tag"]}</span></div>
<div class="sel">{e(p["sel"].upper())}</div><div class="kind">{kind} · {p["g"]} · {KO[p["g"]]} PM ET</div></div>
<div class="od">{amer(p["od"])}<div class="odl">FANDUEL</div></div></div>
<div class="stats"><div class="st"><div class="k">PRISM PROJECTION</div><div class="v">{p["pr"]} {UNIT_PR[p["unit"]]}</div></div>
<div class="st"><div class="k">AT THIS THRESHOLD</div><div class="v">{p["sea"]} games</div></div>
<div class="st"><div class="k">MOST RECENT</div><div class="v">{p["l5"]}</div></div>
<div class="st" style="background:{col}"><div class="k" style="color:#13213b">EVIDENCE</div><div class="v">{p["c"]}</div></div></div>
<div class="row"><ul class="ev">{"".join(bullet(x) for x in p["b"])}</ul>{chart(p)}</div>
<div class="risk"><b>PRIMARY RISK</b> {e(dash(p["risk"]))}</div>{note}
<div class="verd" style="border-color:{col}"><b style="color:{col}">OVERALL EVALUATION: {p["c"].upper()}</b> {e(p["v"])}</div></div>'''


def band():
    return (f'<div class="run"><svg viewBox="0 0 330 110">{CREST}</svg>'
            f'<div class="t">WEEK 16 SUNDAY<br>SUN DEC 27 · UPDATED RESEARCH BOARD</div></div>')


def foot(n, total):
    return f'<div class="foot"><span>PRISM · PLAYER ROLE &amp; INDIVIDUAL SITUATION MODEL</span><span>{n} / {total}</span></div>'


css = """
@page{size:8.5in 11in;margin:0}*{box-sizing:border-box}body{margin:0;background:#0b1424;font-family:Inter,Arial,Helvetica,sans-serif;color:#13213b}
.page{width:8.5in;height:11in;background:#f2f5fa;position:relative;overflow:hidden;page-break-after:always;padding:0 0.45in}
.run{display:flex;align-items:center;justify-content:space-between;background:#13213b;margin:0 -0.45in 12px;padding:9px 0.45in;border-bottom:4px solid #ffcf3f}
.run svg{height:50px}.run .t{color:#ffcf3f;font-family:'Barlow Condensed',Arial;font-weight:800;letter-spacing:2px;text-align:right;font-size:15px;line-height:1.25}
h1{font-family:Teko,Arial;font-weight:700;font-size:50px;line-height:.9;margin:4px 0 0;letter-spacing:.5px}
.matchup{font-family:'Barlow Condensed',Arial;font-weight:800;font-size:20px;letter-spacing:1.5px;color:#4a5a78;margin:2px 0 8px}
.intro{font-size:11.5px;line-height:1.45;margin:0 0 8px}
.note{font-size:10.5px;color:#7a2b22;font-weight:700;margin:0 0 8px}
table.board{width:100%;border-collapse:collapse;font-size:11.5px;background:#fff}
.board th{background:#13213b;color:#ffcf3f;font-family:'Barlow Condensed',Arial;font-weight:800;letter-spacing:1.2px;font-size:12px;text-align:left;padding:6px 7px}
.board td{padding:4px 7px;border-bottom:1px solid #dde3ee}.board td.r{font-family:Teko,Arial;font-size:18px;font-weight:700;width:30px;line-height:1}
.board td.o{font-weight:900}.board td.p{font-weight:800}
.board tr.gh td{background:#e6ebf3;font-family:'Barlow Condensed',Arial;font-weight:800;letter-spacing:1.3px;font-size:11px;padding:3px 7px}
.chip{display:inline-block;color:#fff;font-family:'Barlow Condensed',Arial;font-weight:800;font-size:11px;letter-spacing:1px;padding:1px 7px;border-radius:2px}
.boxes{display:flex;gap:12px;margin-top:8px}.box{flex:1;background:#fff;border:1px solid #dde3ee;border-top:4px solid #13213b;padding:7px 10px}
.box h4{font-family:'Barlow Condensed',Arial;font-weight:800;font-size:13px;letter-spacing:1.3px;margin:0 0 4px}
.box li,.box p{font-size:10.8px;line-height:1.4;margin:0 0 3px}.box ul{margin:0;padding-left:15px}
.callout{background:#13213b;color:#f2f5fa;padding:9px 12px;border-radius:3px;font-size:11.2px;line-height:1.45;margin-top:10px}.callout b{color:#ffcf3f}
.pb{height:4.6in;border-bottom:2px solid #c9d4e4;padding-top:6px;position:relative}.pb:last-of-type{border-bottom:none}
.sec{font-family:'Barlow Condensed',Arial;font-weight:800;font-size:13px;letter-spacing:1.6px;border-left:6px solid;padding:1px 8px;margin:0 0 6px;background:#fff}
.ph{display:flex;align-items:center;gap:12px;margin-bottom:6px}
.big{font-family:Teko,Arial;font-weight:700;font-size:66px;line-height:.8;width:50px;text-align:center}
.pm{flex:1}.nm{font-family:Teko,Arial;font-weight:600;font-size:31px;line-height:.95}
.tag{font-family:'Barlow Condensed',Arial;font-size:13px;font-weight:800;background:#13213b;color:#ffcf3f;padding:2px 7px;border-radius:2px;vertical-align:middle;letter-spacing:1px}
.sel{font-family:'Barlow Condensed',Arial;font-weight:800;font-size:20px;letter-spacing:1px;margin-top:2px}
.kind{font-size:9.5px;font-weight:700;letter-spacing:1.2px;color:#4a5a78}
.od{font-family:Teko,Arial;font-weight:700;font-size:44px;line-height:.9;text-align:right}.odl{font-family:'Barlow Condensed',Arial;font-size:11px;letter-spacing:2px;color:#4a5a78;font-weight:800}
.stats{display:flex;gap:6px;margin-bottom:6px}.st{flex:1;background:#13213b;color:#f2f5fa;padding:4px 8px;border-radius:3px}
.st .k{font-family:'Barlow Condensed',Arial;font-size:10.5px;letter-spacing:1.4px;color:#ffcf3f;font-weight:800}.st .v{font-weight:800;font-size:12.5px;margin-top:1px}
.row{display:flex;gap:12px}.ev{flex:1.55;margin:0;padding-left:15px}.ev li{font-size:10.6px;line-height:1.36;margin-bottom:2px}
.chart{flex:1;background:#fff;border:1px solid #dde3ee;border-radius:3px;padding:5px 8px 3px;align-self:flex-start}
.ct{font-family:'Barlow Condensed',Arial;font-weight:800;font-size:10.5px;letter-spacing:1.2px;color:#4a5a78}
.plot{position:relative;height:92px;display:flex;gap:8px;margin:14px 34px 0 2px;border-bottom:1px solid #9aa6ba}
.bc{flex:1;height:100%;position:relative}
.bar{position:absolute;bottom:0;left:0;right:0;border-radius:2px 2px 0 0}.bar.hit{background:#13213b}.bar.miss{background:#b9c3d4}
.bv{position:absolute;top:-13px;left:50%;transform:translateX(-50%);background:#fff;padding:0 2px;z-index:3;font-weight:900;font-size:10px;color:#13213b;line-height:12px}
.labs{display:flex;gap:8px;margin:2px 34px 0 2px}
.bo{flex:1;font-family:'Barlow Condensed',Arial;font-weight:800;font-size:10.5px;letter-spacing:.5px;line-height:12px;text-align:center}
.bo i{display:block;font-style:normal;color:#7a879e;font-size:9.5px}
.thr{position:absolute;left:0;right:-34px;border-top:2px dashed #e0a800;z-index:2}.thr span{position:absolute;right:0;top:-9px;background:#ffcf3f;font-weight:900;font-size:9.5px;padding:1px 4px;border-radius:2px}
.risk{background:#fff4f2;border-left:6px solid #c0392b;padding:5px 9px;font-size:10.6px;line-height:1.35;margin-top:6px}.risk b{font-family:'Barlow Condensed',Arial;letter-spacing:1.4px;color:#c0392b;margin-right:5px;font-size:12px}
.nt{font-size:10.4px;font-style:italic;margin:4px 0 0;line-height:1.35}
.verd{background:#fff;border-left:6px solid;padding:5px 9px;font-size:10.6px;line-height:1.35;margin-top:5px}.verd b{font-family:'Barlow Condensed',Arial;letter-spacing:1.4px;margin-right:5px;font-size:12px}
.src{font-size:9px;color:#4a5a78;margin-top:6px;line-height:1.4}
.foot{position:absolute;bottom:12px;left:0.45in;right:0.45in;display:flex;justify-content:space-between;font-size:9px;color:#4a5a78;letter-spacing:1px}
table.sum{border-collapse:collapse;font-size:12px;background:#fff;width:3.4in}.sum td,.sum th{padding:5px 9px;border-bottom:1px solid #dde3ee;text-align:left}
.sum th{background:#13213b;color:#ffcf3f;font-family:'Barlow Condensed',Arial;letter-spacing:1.2px}.sum td.n{font-weight:900;text-align:right}
h3{font-family:'Barlow Condensed',Arial;font-weight:800;font-size:14px;letter-spacing:1.5px;margin:8px 0 4px;border-bottom:2px solid #13213b;padding-bottom:2px}
ul.k{margin:4px 0 6px;padding-left:16px}ul.k li{font-size:11px;line-height:1.4;margin-bottom:2px}p.b{font-size:11px;line-height:1.45;margin:0 0 6px}
"""

pairs = [P[i:i + 2] for i in range(0, len(P), 2)]
total = 1 + len(pairs)
rows, last = '', None
for i, p in enumerate(P, 1):
    if p['c'] != last:
        rows += f'<tr class="gh"><td colspan="7" style="border-left:6px solid {CLS[p["c"]][0]}">{CLS[p["c"]][1]}</td></tr>'
        last = p['c']
    rows += (f'<tr><td class="r">{i}</td><td class="p">{e(p["n"])}</td><td>{p["mu"]}</td><td>{e(p["ex"])}</td>'
             f'<td class="o">{amer(p["od"])}</td><td>{p["pr"]}</td><td>{chip(p["c"])}</td></tr>')
cover = f'''<div class="page">{band()}
<h1>WEEK 16 SUNDAY</h1><div class="matchup">UPDATED RESEARCH BOARD · DECEMBER 27, 2026</div>
<p class="note">Pricing snapshot: 11:50 AM ET. Ordered by football evidence classification, retaining the original relative order within each classification—not a new wagering-value ranking.</p>
<table class="board"><tr><th>#</th><th>PLAYER</th><th>MATCHUP</th><th>EXACT LINE</th><th>FD ODDS</th><th>PRISM</th><th>EVIDENCE</th></tr>{rows}</table>
<div class="boxes"><div class="box"><h4>ORIGINAL LINES REMOVED FROM THE COMPARISON</h4><ul>
<li><b>Cade Otton:</b> Over 22.5 receiving yards is no longer quoted. His underlying evaluation remains strong.</li>
<li><b>Shedeur Sanders:</b> Over 209.5 passing yards is no longer quoted, and subsequent research identified weak historical threshold support.</li></ul></div>
<div class="box"><h4>NEW PLAYERS ADDED</h4><p>None conclusively earned an upgrade into the corroborated classification through our additional research.</p></div></div>
<div class="callout">The biggest difference from our morning assessment is that we are no longer treating <b>Cam Ward's recent production</b> or <b>Fernando Mendoza's model projection</b> as sufficient evidence on their own. That directly addresses one of the ranking weaknesses we've been investigating.</div>
<div class="src">Sources: PRISM archived model board (9:24 AM ET run)  •  FanDuel lines-only capture, 11:50 AM ET  •  nflverse game logs (charts). All early-game inactive lists have been reconciled.</div>
{foot(1, total)}</div>'''

pages, seen = [cover], set()
for k, pr in enumerate(pairs):
    body = ''
    for p in pr:
        i = P.index(p) + 1
        body += block(p, i, p['c'] not in seen)
        seen.add(p['c'])
    if k == 0:
        body = ('<div class="sec" style="border-color:#13213b;margin-top:0">FULL INDIVIDUAL PLAYER BREAKDOWN · PRICING SNAPSHOT 11:50 AM ET · '
                'HISTORICAL HIT RATES ARE OBSERVED RESULTS, NOT FORECASTS OF TODAY\'S PROBABILITY</div>') + body
    if k == len(pairs) - 1:
        body += f'''<div class="pb" style="border:none"><h3>WHAT OUR ADDITIONAL RESEARCH ACCOMPLISHED</h3>
<div style="display:flex;gap:18px"><table class="sum"><tr><th>CLASSIFICATION</th><th style="text-align:right">PLAYERS</th></tr>
<tr><td>{chip("Corroborated")}</td><td class="n">3</td></tr><tr><td>{chip("Mixed")}</td><td class="n">8</td></tr>
<tr><td>{chip("Conditional")}</td><td class="n">5</td></tr><tr><td>{chip("Thin")}</td><td class="n">1</td></tr>
<tr><td><b>Total remaining</b></td><td class="n">17</td></tr></table>
<div style="flex:1"><p class="b">The key improvement is that we're no longer confusing several distinct things:</p><ul class="k">
<li>High participation with guaranteed production.</li><li>High market-implied probability with proven value.</li>
<li>A favorable matchup with a reliable individual outcome.</li><li>Recent success with repeatable performance.</li>
<li>A strong PRISM projection with independent football validation.</li></ul></div></div>
<p class="b">These distinctions are especially important for our long-term ranking backtests. They allow us to identify whether a miss resulted from an incorrect player evaluation, unexpected game script, poor conversion assumptions, or an inappropriate threshold rather than simply declaring that the entire process failed.</p>
<div class="callout"><b>HIT RATES ARE NOT PROBABILITIES.</b> The historical hit rates in this report are observed results, not forecasts of today's probability. PRISM projections are expected production. No sustained profitable edge or guaranteed outcome has been established.</div></div>'''
    pages.append(f'<div class="page">{band()}{body}{foot(k + 2, total)}</div>')

open(OUT, 'w').write(f'<!doctype html><html><head><meta charset="utf-8"><link rel="stylesheet" href="fonts.css"><style>{css}</style></head><body>{"".join(pages)}</body></html>')
print('wrote', OUT, len(pages), 'pages')
