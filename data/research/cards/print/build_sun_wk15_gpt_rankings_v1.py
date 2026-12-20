"""Week-15 Sunday betting sheet (Broadcast layout) from GPT's complete Sunday rankings, 12:21 PM ET.

Selections, tiers, reasons and risks are GPT's (operator relayed them 2026-12-20); prices are the
12:20 PM FanDuel prices-only capture (data/research/prices/raw_2026_wk15_sun_refresh.csv) and the
PRISM numbers are the board's model_proj; all 24 were checked to match exactly before printing.
Run from this folder, then: node render_pdf.js <html> <pdf>.
"""
import html

OUT = 'wk15_2026_sun_gpt_rankings_broadcast.html'
e = html.escape

# rank, player, team, pos, game, kickoff, selection, odds, prism, main, tier, why, risk
P = [
 (1,'Stefon Diggs','WAS','WR','ATL @ WAS','1:00','30+ RECEIVING YARDS',-340,44.0,47.5,1,"About 24% of recent targets; 30+ in all 10 games alongside Antonio Williams; 12 of 12 this season.","Washington runs early, or Williams takes a bigger share."),
 (2,'Devaughn Vele','NO','WR','NO @ TB','1:00','20+ RECEIVING YARDS',-230,29.1,28.5,1,"86% of snaps, about 19% of targets; 30 and 31 yards in Rattler's two starts; Winfield is out.","Rattler struggles and New Orleans can't sustain drives."),
 (3,'Anthony Richardson','IND','QB','IND @ TEN','1:00','175+ PASSING YARDS',-210,234.2,196.5,1,"Every snap in both starts (198, 210); Tennessee is a favorable QB matchup; model nearly 60 yards over the number.","Indianapolis leans on Taylor, or Richardson runs instead of throwing."),
 (4,'Pat Bryant','DEN','WR','DEN @ LV','4:25','30+ RECEIVING YARDS',-270,37.0,43.5,1,"Target share up from about 15% to 22%; 78% of snaps; 30+ in five straight. CHECK 4:25 INACTIVES.","Denver builds a lead and stops throwing; Waddle's status."),
 (5,'Drake London','ATL','WR','ATL @ WAS','1:00','50+ RECEIVING YARDS',-390,63.0,77.5,1,"About 35% of recent targets, 94% of snaps; 88 and 126 in Dalton's two big games; 106 and 110 vs Washington before.","Pressure on Dalton, or Brian Robinson's return shifts Atlanta to the run."),
 (6,'Isaiah Likely','NYG','TE','CLE @ NYG','1:00','30+ RECEIVING YARDS',-350,47.5,48.5,1,"11 and 12 targets his last two games, about 27% share; Mooney is out; full practice, no designation.","Cleveland is tough on tight ends; low total; past 30s needed one big catch."),
 (7,'Bryce Young','CAR','QB','CIN @ CAR','1:00','200+ PASSING YARDS',-500,245.5,258.5,1,"250+ in four straight; Cincinnati is a very favorable QB matchup; one of the highest totals of the day.","Line injuries (Ekwonu out), Waller out; he once landed exactly on 200."),
 (8,'Tre Tucker','LV','WR','DEN @ LV','4:25','20+ RECEIVING YARDS',-220,40.2,28.5,2,"20% of targets and 37% of air yards; the model projects about twice the number. CHECK 4:25 INACTIVES.","Denver's pressure kills deep routes; Jack Bech's status."),
 (9,'Mark Andrews','BAL','TE','BAL @ PIT','1:00','10+ RECEIVING YARDS',-330,24.5,19.5,2,"Needs one decent catch; 10+ in 11 of 12 with Bateman active; model more than double the number.","Target share down to about 10%; Pittsburgh held him to 9 and 14 before; low total."),
 (10,'Kirk Cousins','MIN','QB','DET @ MIN','8:20','200+ PASSING YARDS',-420,274.3,248.5,2,"29 to 42 attempts as Minnesota's starter; 4 of 5 Minnesota starts over 200; model 74 yards over. CHECK SNF INACTIVES.","Detroit is closer to neutral after adjusting; Hockenson's status."),
 (11,'Jonathan Taylor','IND','RB','IND @ TEN','1:00','2+ RECEPTIONS',-470,2.7,3.5,2,"88-89% of snaps in Richardson's starts with 3 and 4 catches; 12 of 13 this season.","Richardson scrambles instead of checking down; few pass attempts."),
 (12,'Germie Bernard','PIT','WR','BAL @ PIT','1:00','OVER 20.5 RECEIVING YARDS',-113,35.3,20.5,3,"About 89% of snaps, short-area role; Baltimore missing two DBs; model 14.8 over the line.","Target share down to 13%; Pittsburgh wants to run."),
 (13,'Jameson Williams','DET','WR','DET @ MIN','8:20','25+ RECEIVING YARDS',-450,60.8,48.5,3,"13 of 13 this season; about 21% of targets; model 36 over. CHECK SNF INACTIVES.","Both starting tackles out; Minnesota's blitz; 28 on one catch recently."),
 (14,'Tetairoa McMillan','CAR','WR','CIN @ CAR','1:00','40+ RECEIVING YARDS',-420,58.9,65.5,3,"About 23% of targets and 37% of air yards; 70+ in four straight; great game environment.","Carolina's protection; a 35-yard miss recently; shares risk with Young."),
 (15,'Cade Otton','TB','TE','NO @ TB','1:00','OVER 30.5 RECEIVING YARDS',-113,36.9,30.5,3,"About 90% of snaps; 12 targets last game; 58+ in three straight.","New Orleans defends tight ends well; only 6 of 13 this season."),
 (16,'George Pickens','DAL','WR','DAL @ LAR','4:25','40+ RECEIVING YARDS',-330,49.3,60.5,3,"About 27% of targets, 36% of air yards; price improved from -420. CHECK 4:25 INACTIVES.","23 yards last game; Ferguson and Turpin return."),
 (17,'Trey McBride','ARI','TE','NYJ @ ARI','4:05','40+ RECEIVING YARDS',-360,43.5,60.5,3,"32% of recent targets, 80%+ of snaps; 64 and 67 with Slovis. CHECK 4:05 INACTIVES.","Only 3.5 yards of model cushion; inexperienced QB."),
 (18,'Pat Freiermuth','PIT','TE','BAL @ PIT','1:00','15+ RECEIVING YARDS',-380,25.2,28.5,3,"75-79% of snaps; about 15% of targets; price improved from -420.","14, 16, 9 and 51 in his last four vs Baltimore."),
 (19,'Jordyn Tyson','NO','WR','NO @ TB','1:00','25+ RECEIVING YARDS',-240,29.5,35.5,4,"73% of snaps; 38 and 26 in Rattler's starts.","Only six games since his injury; target share falling."),
 (20,'Shedeur Sanders','CLE','QB','CLE @ NYG','1:00','200+ PASSING YARDS',-205,213.9,220.5,4,"Confirmed starter; 297, 209 and 235 in his three starts.","Giants pass defense is strong and blitzes about 38%; low total."),
 (21,'Andy Dalton','ATL','QB','ATL @ WAS','1:00','175+ PASSING YARDS',-275,206.9,207.5,4,"41 attempts in his Atlanta start (250 and 253 in big games); Washington is a favorable QB matchup.","Only one official start; Robinson's return could shift the balance."),
 (22,'Nico Collins','HOU','WR','JAX @ HOU','1:00','50+ RECEIVING YARDS',-250,49.9,66.5,4,"About 90% of snaps; 74+ in five straight vs Jacksonville; Boutte is out.","Model almost exactly at 50; low total; 15 yards on 7 targets recently."),
 (23,'Jaylen Warren','PIT','RB','BAL @ PIT','1:00','UNDER 80.5 RUSH + RECEIVING YARDS',-113,62.8,80.5,5,"Snaps fell from 79% to 54%; Dowdle took 46%; model 17.7 under. WATCH ONLY.","Pittsburgh runs it all game and Warren gets his old workload back."),
 (24,'Austin Ekeler','WAS','RB','ATL @ WAS','1:00','UNDER 2.5 RECEPTIONS',-182,1.8,2.5,5,"26% of snaps last game; under in 9 of 10. WATCH ONLY.","Three easy check-downs beat it."),
]
TIERS = {1: ('TIER 1', 'STRONGEST OVERALL CASES'), 2: ('TIER 2', 'STRONG SUPPORTING PLAYS'),
         3: ('TIER 3', 'VALUE AND SECONDARY PLAYS'), 4: ('TIER 4', 'CONDITIONAL, LOWER CONFIDENCE'),
         5: ('TIER 5', 'WATCH-ONLY UNDERS')}
TCOL = {1: '#2f9e5b', 2: '#2f9e5b', 3: '#d4a017', 4: '#e07b24', 5: '#c0392b'}

CREST = ('<path d="M10 6 H90 V58 C90 84 70 98 50 106 C30 98 10 84 10 58 Z" fill="#13213b" stroke="#ffcf3f" stroke-width="5"/>'
         '<polygon points="50,24 28,70 72,70" fill="#f2f5fa"/><polygon points="50,24 50,70 72,70" fill="#c9d4e4"/>'
         '<rect x="22" y="80" width="56" height="5" fill="#ffcf3f"/>'
         '<text x="108" y="74" font-size="74" font-weight="800" fill="#f2f5fa">PRISM</text>'
         '<text x="110" y="98" font-size="17" fill="#ffcf3f" letter-spacing="5" font-weight="700">FOOTBALL MODEL</text>')
amer = lambda a: f"+{a}" if a > 0 else f"−{abs(a)}"

def leg(p):
    rk, pl, tm, pos, gm, ko, sel, od, pr, mn, t, why, risk = p
    return (f'<div class="leg"><div class="rk">{rk}</div><div class="mid">'
            f'<div class="who"><b>{e(pl)}</b> <span class="tag">{tm} · {pos}</span> <span class="gm">{gm} · {ko} PM ET</span></div>'
            f'<div class="sel">{e(sel)}</div>'
            f'<div class="why">{e(why)}</div><div class="risk"><b>Risk:</b> {e(risk)}</div></div>'
            f'<div class="nums"><div class="odds">{amer(od)}</div><div class="sm">PRISM {pr:g}</div><div class="sm">MAIN {mn:g}</div></div></div>')

css = """
@page{size:8.5in 11in;margin:0}*{box-sizing:border-box}body{margin:0;background:#0b1424;font-family:Inter,Arial,Helvetica,sans-serif;color:#13213b}
.page{width:8.5in;height:11in;background:#f2f5fa;position:relative;overflow:hidden;page-break-after:always;padding:0 0.42in}
.run{display:flex;align-items:center;justify-content:space-between;background:#13213b;margin:0 -0.42in 10px;padding:10px 0.42in}
.run svg{height:52px}.run .t{color:#ffcf3f;font-weight:800;letter-spacing:2px;text-align:right;font-size:13px;line-height:1.35}
.hdr{font-weight:900;font-size:22px;margin:6px 0 2px}.sub{font-size:10.5px;color:#4a5a78;margin-bottom:8px}
.tier{display:flex;align-items:baseline;gap:10px;margin:10px 0 4px;border-bottom:3px solid #13213b;padding-bottom:3px}
.tier .n{font-weight:900;font-size:15px}.tier .d{font-size:11px;letter-spacing:1.5px;font-weight:700;color:#4a5a78}
.leg{display:flex;gap:10px;background:#fff;border-left:6px solid var(--c);margin:5px 0;padding:6px 10px;border-radius:3px}
.rk{font-weight:900;font-size:20px;width:26px;color:#13213b}.mid{flex:1}
.who{font-size:13px}.tag{font-size:10px;font-weight:800;background:#13213b;color:#ffcf3f;padding:1px 5px;border-radius:2px}
.gm{font-size:10px;color:#4a5a78;font-weight:700;letter-spacing:.5px}
.sel{font-weight:900;font-size:14px;letter-spacing:.5px;margin:2px 0}.why{font-size:10.5px}.risk{font-size:10px;color:#7a2b22;margin-top:1px}
.nums{text-align:right;min-width:78px}.odds{font-weight:900;font-size:20px}.sm{font-size:9.5px;color:#4a5a78;font-weight:700}
.foot{position:absolute;bottom:12px;left:0.42in;right:0.42in;display:flex;justify-content:space-between;font-size:9px;color:#4a5a78;letter-spacing:1px}
.box{background:#fff;border:2px solid #13213b;padding:8px 10px;margin:8px 0;font-size:11px}
.box h3{margin:0 0 4px;font-size:12px;letter-spacing:1px}
"""
pages = []
order = [p for p in P]
chunks = [order[0:7], order[7:14], order[14:21], order[21:]]
for i, ch in enumerate(chunks, 1):
    body = ''
    if i == 1:
        body += ('<div class="hdr">SUNDAY RANKINGS · WEEK 15</div>'
                 '<div class="sub">FanDuel prices captured 12:20 PM ET Dec 20 (all checked). PRISM = model projection. MAIN = FanDuel main line. '
                 'Selections, tiers and reasons from the GPT ranking. Confirm every price in the app before placing. '
                 'Projections and history are not win probabilities.</div>')
    last = None
    for p in ch:
        t = p[10]
        if t != last:
            body += f'<div class="tier"><span class="n" style="color:{TCOL[t]}">{TIERS[t][0]}</span><span class="d">{TIERS[t][1]}</span></div>'
            last = t
        body += leg(p).replace('var(--c)', TCOL[t])
    if i == len(chunks):
        body += ('<div class="box"><h3>BEST PRICE + FOOTBALL EVIDENCE</h3>Vele 20+ (−230) · Richardson 175+ (−210) · Bryant 30+ (−270) · Tucker 20+ (−220) · Diggs 30+ (−340)</div>'
                 '<div class="box"><h3>SHARED RISK: SAME GAME SCRIPT</h3>Vele + Tyson (Rattler) · Young + McMillan (Carolina passing) · Dalton + London (Atlanta volume) · '
                 'Richardson + Taylor (Indianapolis passing) · Bernard + Freiermuth (Pittsburgh volume) · Cousins + J. Williams (SNF scoring)</div>'
                 '<div class="box"><h3>STILL TO CONFIRM</h3>4:05 / 4:25 inactives: Bryant, Tucker, Pickens, McBride. SNF inactives: Cousins, J. Williams.</div>')
    pages.append(f'<div class="page"><div class="run"><svg viewBox="0 0 330 110">{CREST}</svg>'
                 f'<div class="t">SUNDAY SLATE<br>WEEK 15 · SUN DEC 20</div></div>{body}'
                 f'<div class="foot"><span>PRISM · PLAYER ROLE &amp; INDIVIDUAL SITUATION MODEL</span><span>{i} / {len(chunks)}</span></div></div>')
open(OUT, 'w').write(f'<!doctype html><html><head><meta charset="utf-8"><link rel="stylesheet" href="fonts.css"><style>{css}</style></head><body>{"".join(pages)}</body></html>')
print('wrote', OUT)
