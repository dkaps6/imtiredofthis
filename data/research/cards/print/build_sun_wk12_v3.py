"""Render the week-12 Sunday card (v3) into the Broadcast print layout.

Reads data/research/cards/wk12_2026_sun_card_v3.csv (tickets, prices, reasons, risks)
and the last-five values passed in LAST5, so the PDF is generated from the card file
rather than retyped. Run from this folder, then: node render_pdf.js <html> <pdf>.
"""
import html, math
import pandas as pd

CARD = '../wk12_2026_sun_card_v3.csv'
OUT = 'wk12_2026_sun_card_v3_broadcast.html'

C = pd.read_csv(CARD)
GAME = {  # team -> (game label, kickoff)
    'NYJ': ('NYJ @ MIA', '1:00'), 'MIA': ('NYJ @ MIA', '1:00'), 'BAL': ('BAL @ HOU', '1:00'), 'HOU': ('BAL @ HOU', '1:00'),
    'ATL': ('ATL @ MIN', '1:00'), 'MIN': ('ATL @ MIN', '1:00'), 'NYG': ('NYG @ IND', '1:00'), 'IND': ('NYG @ IND', '1:00'),
    'NO': ('NO @ CIN', '1:00'), 'CIN': ('NO @ CIN', '1:00'), 'NE': ('NE @ LAC', '4:05'), 'LAC': ('NE @ LAC', '4:05'),
    'WAS': ('WAS @ ARI', '4:25'), 'ARI': ('WAS @ ARI', '4:25'), 'SEA': ('SEA @ SF', '4:25'), 'SF': ('SEA @ SF', '4:25'),
    'LV': ('LV @ CLE', '8:20'), 'CLE': ('LV @ CLE', '8:20')}
POS = {'Tyler Shough': 'QB', 'Deshaun Watson': 'QB', 'Jayden Daniels': 'QB', 'J.J. McCarthy': 'QB'}
LAST5 = {  # (player, market) -> last five values, oldest first (nflverse weekly stats)
    ('Chase Brown', 'rush_yards'): '39 · 55 · 57 · 44 · 6', ('Chase Brown', 'receptions'): '4 · 8 · 3 · 8 · 5',
    ('Deshaun Watson', 'rush_yards'): '40 · 29 · 19 · 2 · 49', ('Hunter Henry', 'receptions'): '4 · 7 · 3 · 3 · 2',
    ('Tyler Shough', 'rush_yards'): '32 · 7 · 51 · 25 · 34', ('Justice Hill', 'receptions'): '3 · 4 · 3 · 5 · 4',
    ('AJ Barner', 'receptions'): '3 · 4 · 2 · 2 · 3', ('Omarion Hampton', 'rush_yards'): '18 · 20 · 60 · 105 · 89',
    ('Ollie Gordon II', 'rush_yards'): '103 · 69 · 55 · 76 · 69', ('Jayden Daniels', 'rush_yards'): '10 · 23 · 16 · 28 · 55',
    ('J.J. McCarthy', 'rush_yards'): '26 · 1 · 22 · 34 · 33', ('T.J. Hockenson', 'receptions'): '1 · 4 · 4 · 4 · 6',
    ('Chig Okonkwo', 'receptions'): '7 · 2 · 6 · 4 · 4', ('Trey McBride', 'receptions'): '10 · 7 · 7 · 5 · 9',
    ('Bijan Robinson', 'rush_yards'): '61 · 63 · 76 · 100 · 71', ('Breece Hall', 'receptions'): '5 · 3 · 3 · 4 · 3',
    ('Christian McCaffrey', 'receptions'): '9 · 6 · 2 · 4 · 2'}
BUGS = [  # away, home, fav line, total, kickoff, venue, read
    ('NO', 'CIN', 'CIN −9.5', '48.5', '1:00 PM ET', 'RAIN · 51°F', "Rain all game (83-94%), gusts to 26 mph. Cincinnati should lead and run Chase Brown; Shough scrambles against the defense that gives up the most QB rushing yards."),
    ('ATL', 'MIN', 'MIN −7', '41.5', '1:00 PM ET', 'DOME', "Bijan is Atlanta's offense. Jordan Addison is out for Minnesota, which sends more throws to Hockenson."),
    ('NYJ', 'MIA', 'NYJ −5.5', '40.5', '1:00 PM ET', '80°F · DRY', "Breece Hall's role keeps growing. Miami's Ollie Gordon runs at the defense that allows the 2nd-most rushing yards to backs."),
    ('BAL', 'HOU', 'HOU −6.5', '47.5', '1:00 PM ET', 'DOME', "Baltimore is on Jacoby Brissett as a 6.5-point dog: short throws to Justice Hill."),
    ('NYG', 'IND', 'NYG −5.5', '42.5', '1:00 PM ET', 'DOME', "Indianapolis cut Daniel Jones; Anthony Richardson starts. McCarthy runs against the 8th-most generous defense to QB runs."),
    ('TEN', 'JAX', 'JAX −14.5', '48.5', '1:00 PM ET', '70°F', "No legs: a 14.5-point spread against the league's best run defense."),
    ('NE', 'LAC', 'NE −3', '35.5', '4:05 PM ET', 'DOME', "Two backup QBs, DeVito and Uiagalelei, and the lowest total of the day: tight-end checkdowns and the Chargers' run game."),
    ('WAS', 'ARI', 'WAS −6.5', '41.5', '4:25 PM ET', 'DOME', "Backup Josh Johnson leans on McBride against the defense that allows the most tight-end catches."),
    ('SEA', 'SF', 'SEA −1.5', '41.5', '4:25 PM ET', 'WIND · GUSTS 32', "Purdy is out and Mac Jones starts in a 17 mph wind with rain arriving late. Seattle stops the run, so San Francisco throws short. Darnold is back for Seattle."),
    ('LV', 'CLE', 'CLE −5.5', '38.5', '8:20 PM ET', 'RAIN · 47°F', "Sunday night in steady rain (near 100%): a ground game, and Watson's legs are Cleveland's offense."),
]
ODDS_WORD = {'SAFE': 'SAFE', 'MODERATE': 'MODERATE', 'MEDIUM': 'MEDIUM', 'HIGH': 'HIGH', 'LOTTERY': 'LOTTERY'}

e = html.escape
dec = lambda a: 1 + a / 100 if a > 0 else 1 + 100 / abs(a)
def amer(a): return f"+{int(a)}" if a > 0 else f"−{int(abs(a))}"
def rung(r): return f"{int(r.threshold + 0.5)}+ " + ('CATCHES' if r.market == 'receptions' else 'RUSH YDS')
def pos(p, m): return POS.get(p, 'RB' if m == 'rush_yards' else ('TE' if p in ('Hunter Henry', 'AJ Barner', 'T.J. Hockenson', 'Chig Okonkwo', 'Trey McBride') else 'RB'))
def disp(p): return p

CREST = ('<path d="M10 6 H90 V58 C90 84 70 98 50 106 C30 98 10 84 10 58 Z" fill="#13213b" stroke="#ffcf3f" stroke-width="5"/>'
         '<polygon points="50,24 28,70 72,70" fill="#f2f5fa"/><polygon points="50,24 50,70 72,70" fill="#c9d4e4"/>'
         '<rect x="22" y="80" width="56" height="5" fill="#ffcf3f"/>'
         '<text class="wm" x="108" y="74" font-size="74" fill="#f2f5fa">PRISM</text>'
         '<text x="110" y="98" font-size="17" fill="#ffcf3f" letter-spacing="5" font-weight="700">FOOTBALL MODEL</text>')
TOTAL_PAGES = 6
def run(n): return (f'<div class="run"><svg viewBox="0 0 330 110">{CREST}</svg>'
                    f'<div class="t">SUNDAY SLATE<br>WEEK 12 · SUN NOV 29</div></div>')
def foot(n): return f'<div class="foot"><span>PRISM · PLAYER ROLE &amp; INDIVIDUAL SITUATION MODEL</span><span>{n} / {TOTAL_PAGES}</span></div>'

def ticket(t, games_note=''):
    g = C[C.ticket == t]
    p = math.prod(dec(a) for a in g.price_american)
    odds = (p - 1) * 100
    nsg = g.team.map(lambda x: GAME[x][0]).nunique()
    lab = f"≈ +{odds:,.0f}"
    sub = 'ESTIMATE · FANDUEL SETS THE FINAL' if t != 'LOTTERY' else f'ABOUT {round(p):,} TO 1 · FANDUEL SETS THE FINAL'
    h = [f'<div class="seg"><div class="tier">{t}</div><div class="meta">{len(g)} LEGS · {nsg} GAMES</div>'
         f'<div class="odds"><div class="n">{lab}</div><div class="l">{sub}</div></div></div>']
    for i, r in enumerate(g.itertuples(), 1):
        gm, ko = GAME[r.team]
        h.append(f'<div class="lt"><div class="n">{i}</div><div class="body"><span class="nm">{e(disp(r.player))}</span>'
                 f'<span class="ps">{r.team} · {pos(r.player, r.market)}</span><span class="gm">{gm} {ko}</span>'
                 f'<span class="cl">{rung(r)}</span></div><div class="px">{amer(r.price_american)}</div></div>')
    return '\n'.join(h)

def card(r, show_watch=True):
    l5 = LAST5[(r.player, r.market)]
    w = f'<div class="rk">Watch: {e(r.watch)}</div>' if show_watch and isinstance(r.watch, str) and r.watch else ''
    return (f'<div class="tc"><h4>{e(disp(r.player))}</h4><div class="c">{rung(r)} · {amer(r.price_american)}</div>'
            f'<p>{e(r.football_reason)}</p><div class="f">LAST 5 · {l5}</div>{w}</div>')

def writeups(t, skip=()):
    g = C[C.ticket == t]
    return '<div class="tele">' + ''.join(card(r) for r in g.itertuples() if (r.player, r.market, r.threshold) not in skip) + '</div>'

css = open('wk12_2026_thu_card_v6_broadcast.html', encoding='utf-8').read().split('<style>')[1].split('</style>')[0]
css += """
.bugs10{display:grid;grid-template-columns:repeat(2,1fr);gap:7px;margin:14px 0 10px}
.bug2{background:var(--panel);border-radius:4px;overflow:hidden;display:grid;grid-template-columns:1.25in 1fr}
.bug2 .sc{background:var(--panel2);padding:5px 8px;display:flex;flex-direction:column;justify-content:center}
.bug2 .tm{font-family:Teko,sans-serif;font-weight:600;font-size:16pt;line-height:1}
.bug2 .ln{font-family:'Barlow Condensed',sans-serif;font-weight:700;font-size:8.3pt;color:var(--gold);letter-spacing:.06em}
.bug2 .ko{font-family:'Barlow Condensed',sans-serif;font-weight:600;font-size:8pt;color:var(--muted);letter-spacing:.08em}
.bug2 .rd{padding:6px 9px;font-size:8.1pt;line-height:1.32;color:var(--body);align-self:center}
.glance{display:grid;grid-template-columns:repeat(5,1fr);gap:7px;margin-top:6px}
.gl{background:var(--panel);border-radius:4px;padding:8px 10px;border-top:3px solid var(--gold)}
.gl .k{font-family:'Barlow Condensed',sans-serif;font-style:italic;font-weight:800;font-size:14pt;letter-spacing:.02em}
.gl .v{font-family:Teko,sans-serif;font-weight:700;font-size:20pt;line-height:1;color:var(--gold)}
.gl .s{font-family:'Barlow Condensed',sans-serif;font-weight:600;font-size:8.5pt;color:var(--muted);letter-spacing:.1em}
.h2{font-family:'Barlow Condensed',sans-serif;font-style:italic;font-weight:800;font-size:15pt;letter-spacing:.03em;margin:12px 0 2px}
.tight .lt{margin-bottom:4px}
.tight .tele{gap:6px;margin-top:8px}
"""

pages = []
# ---- page 1: masthead, the ten games, the card at a glance, notes
bugs = ''.join(f'<div class="bug2"><div class="sc"><div class="tm">{a} @ {h}</div><div class="ln">{fav} · O/U {tot}</div>'
               f'<div class="ko">{ko} · {e(v)}</div></div><div class="rd">{e(rd)}</div></div>' for a, h, fav, tot, ko, v, rd in BUGS)
gl = ''
for t in ['SAFE', 'MODERATE', 'MEDIUM', 'HIGH', 'LOTTERY']:
    g = C[C.ticket == t]; p = math.prod(dec(a) for a in g.price_american)
    gl += f'<div class="gl"><div class="k">{t}</div><div class="v">+{(p - 1) * 100:,.0f}</div><div class="s">{len(g)} LEGS · ESTIMATE</div></div>'
notes = """<div class="notes"><h3>BEFORE YOU BET</h3><ul>
<li><b>The payouts are estimates.</b> FanDuel prices legs from the same game together, so the number on your slip will differ.</li>
<li><b>Prices were captured at 8:15 AM ET.</b> If a line has moved by the time you bet, the price on your slip is the real one.</li>
<li><b>The Moderate and High overlap.</b> McBride, Bijan, Hall and McCaffrey are on both, so one miss sinks both.</li>
<li><b>Check inactives:</b> about 11:30 AM for the 1:00 games, 2:35 PM for 4:05, 2:55 PM for 4:25, and 6:50 PM for Sunday night. Every player on the card is active and off the injury report as of this morning.</li>
<li><b>Weather (National Weather Service, issued early this morning, at each kickoff):</b> rain in Cincinnati and Cleveland, wind gusting to 32 mph with rain arriving late in Santa Clara, dry and 80°F in Miami. Wet and windy games lean toward runs and short throws, which is what these legs are.</li>
</ul></div>"""
pages.append(f'''<section class="page"><div class="mast"><svg class="crest" viewBox="0 0 330 110">{CREST}</svg>
<div class="titlebar"><div class="a">SUNDAY SLATE</div><div class="b">WEEK 12 · SUN NOV 29 2026 · FANDUEL LINES 8:15 AM ET</div></div></div>
<div class="bugs10">{bugs}</div>
<div class="h2">THE CARD AT A GLANCE</div><div class="glance">{gl}</div>
{notes}{foot(1)}</section>''')
# ---- pages 2-4: SAFE, MODERATE, MEDIUM
for n, t in [(2, 'SAFE'), (3, 'MODERATE'), (4, 'MEDIUM')]:
    tight = ' tight' if t == 'MEDIUM' else ''  # 7 legs and 7 write-ups: slightly closer spacing
    gap = 4 if tight else 12
    pages.append(f'<section class="page{tight}">{run(n)}<div style="height:{gap}px"></div>{ticket(t)}{writeups(t)}{foot(n)}</section>')
# ---- page 5: HIGH (only the two new rungs get write-ups)
hi = C[C.ticket == 'HIGH']
new = hi[hi.apply(lambda r: not ((C.ticket != 'HIGH') & (C.ticket != 'LOTTERY') & (C.player == r.player) & (C.market == r.market) & (C.threshold == r.threshold)).any(), axis=1)]
same = [p for p in hi.player if p not in set(new.player)]
same_txt = ', '.join(same[:-1]) + ' and ' + same[-1]
tele = (f'<div class="tele"><div class="same">{e(same_txt.upper())}: SAME LINES AND READS AS EARLIER TICKETS.</div>'
        + ''.join(card(r) for r in new.itertuples()) + '</div>')
pages.append(f'<section class="page">{run(5)}<div style="height:12px"></div>{ticket("HIGH")}{tele}{foot(5)}</section>')
# ---- page 6: LOTTERY
lot = C[C.ticket == 'LOTTERY']
lot_tele = '<div class="tele">' + ''.join(
    f'<div class="tc"><h4>{e(r.player)}</h4><div class="c">{rung(r)} · {amer(r.price_american)}</div><p>{e(r.football_reason)}</p>'
    f'<div class="f">LAST 5 · {LAST5[(r.player, r.market)]}</div></div>' for r in lot.itertuples()) + '</div>'
lot_intro = ('<p class="intro">A lottery ticket: it hits only if six games all go to plan. One leg from each game, so no two legs '
             'need a game to go two different ways, and only one back has to reach 100. Every line sits above our own projection on purpose.</p>')
pages.append(f'<section class="page">{run(6)}<div style="height:12px"></div>{ticket("LOTTERY")}{lot_intro}{lot_tele}'
             f'<div class="foot"><span>PRISM · PLAYER ROLE &amp; INDIVIDUAL SITUATION MODEL · BET ONLY WHAT YOU\'RE FINE LOSING</span><span>6 / {TOTAL_PAGES}</span></div></section>')

doc = (f'<!doctype html><html><head><meta charset="utf-8"><title>PRISM Week 12 Sunday Card</title>'
       f'<link rel="stylesheet" href="fonts.css"><style>{css}</style></head><body>\n' + '\n'.join(pages) + '\n</body></html>')
open(OUT, 'w', encoding='utf-8').write(doc)
print('wrote', OUT)
