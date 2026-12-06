"""Render the week-13 Sunday card (v2, after the full per-leg audit) into the Broadcast print layout.

Reads data/research/cards/wk13_2026_sun_card_v1.csv (tickets, prices, reasons, watch notes, flags,
last five), so the PDF is generated from the card file rather than retyped. Run from this folder,
then: node render_pdf.js <html> <pdf>.
"""
import html, math
import pandas as pd

CARD = '../wk13_2026_sun_card_v2.csv'
OUT = 'wk13_2026_sun_card_v2_broadcast.html'

C = pd.read_csv(CARD)
KO = {'DET @ ATL': '1:00', 'JAX @ CHI': '1:00', 'GB @ NO': '1:00', 'WAS @ TEN': '1:00', 'PHI @ ARI': '4:05',
      'MIA @ DEN': '4:05', 'BUF @ NE': '4:25', 'CAR @ MIN': '4:25', 'HOU @ PIT': '8:20'}
WORD = {'rec_yards': 'RECEIVING YARDS', 'rush_yards': 'RUSHING YARDS', 'pass_yards': 'PASSING YARDS'}  # L20: never 'rec'
BUGS = [  # away, home, fav line, total, kickoff, conditions, read
    ('DET', 'ATL', 'DET −6.5', '53.5', '1:00 PM ET', 'DOME', "Highest total of the day, in a dome. Williams is the deep threat and LaPorta works underneath. Penix (back, MRI) is a game-time call; Andy Dalton backs up."),
    ('JAX', 'CHI', 'CHI −3', '43.5', '1:00 PM ET', 'RAIN · WIND 15', "Jacksonville is without Parker Washington and Brenton Strange (31% of its targets): no Lawrence. Odunze 30+ only; the measured wind effect rules out higher."),
    ('GB', 'NO', 'GB −6.5', '43.5', '1:00 PM ET', 'DOME', "No legs: Rattler replaces Shough and rookie Jordyn Tyson is back, two changes to Olave's role; Green Bay's top receivers and Jacobs are questionable."),
    ('WAS', 'TEN', 'WAS −3.5', '42.5', '1:00 PM ET', 'THUNDERSTORMS', "No legs: storms with gusts to 29. Diggs's low games, scaled by the measured wind effect, fall under 30."),
    ('PHI', 'ARI', 'PHI −3.5', '38.5', '4:05 PM ET', 'DOME', "Arizona's fifth QB, Kedon Slovis, makes his first start; McBride is the safety valve. Milton starts for Philadelphia."),
    ('MIA', 'DEN', 'DEN −16.5', '36.5', '4:05 PM ET', '33°F · LIGHT SNOW?', "Miami chases from behind: McCord throws to Douglas, and Gordon keeps his carries even in losses (over 40 in all 9 as the starter). Little wind."),
    ('BUF', 'NE', 'BUF −9.5', '43.5', '4:25 PM ET', '44°F · DRY', "Maye is out; DeVito starts. Buffalo should lead: Cook runs, Allen throws (never on the same ticket), and New England chases with Hollins."),
    ('CAR', 'MIN', 'MIN −7', '44.5', '4:25 PM ET', 'DOME', "Minnesota is the toughest pass defense on QBs and blitzes 72%, so Young's throws come out fast to McMillan (40+ in 9 of 11). Young's 200+ is only about a fair price here."),
    ('HOU', 'PIT', 'HOU −2.5', '37.5', '8:20 PM ET', 'RAIN · GUSTS 30', "Pittsburgh starts Mason Rudolph. Collins carries Houston's passing game; in this wind only 40+ holds, Moderate only."),
    ('CIN', 'CLE', 'CIN −7', '40.5', '1:00 PM ET', 'RAIN · GUSTS 36', "No legs: Burrow is questionable (ankle), Higgins returns, and this is the windiest game of the day."),
    ('SF', 'NYG', 'SF −7.5', '46.5', '1:00 PM ET', '50°F · DRY', "No legs: Purdy flew in late and is expected to start, but Evans and Watkins return and break every receiver's record; the model has Purdy under the price."),
    ('LAC', 'TB', 'TB −5.5', '41.5', '1:00 PM ET', '82°F · SUNNY', "No legs: Herbert cleared the protocol and starts, but no Chargers or Bucs line passes every check except trivial rungs."),
]
FLAG = {'Trey McBride': 'NEW QB'}

e = html.escape
dec = lambda a: 1 + a / 100 if a > 0 else 1 + 100 / abs(a)
def amer(a): return f"+{int(a)}" if a > 0 else f"−{int(abs(a))}"
def rung(r): return f"{int(r.threshold + 0.5)}+ {WORD[r.market]}"
def flag(p): return f' <span class="flag">{FLAG[p]}</span>' if p in FLAG else ''
def last5(r): return ' · '.join(str(r.last5).split('(')[0].split())

CREST = ('<path d="M10 6 H90 V58 C90 84 70 98 50 106 C30 98 10 84 10 58 Z" fill="#13213b" stroke="#ffcf3f" stroke-width="5"/>'
         '<polygon points="50,24 28,70 72,70" fill="#f2f5fa"/><polygon points="50,24 50,70 72,70" fill="#c9d4e4"/>'
         '<rect x="22" y="80" width="56" height="5" fill="#ffcf3f"/>'
         '<text class="wm" x="108" y="74" font-size="74" fill="#f2f5fa">PRISM</text>'
         '<text x="110" y="98" font-size="17" fill="#ffcf3f" letter-spacing="5" font-weight="700">FOOTBALL MODEL</text>')
TOTAL_PAGES = 6
def run(n): return (f'<div class="run"><svg viewBox="0 0 330 110">{CREST}</svg>'
                    f'<div class="t">SUNDAY SLATE<br>WEEK 13 · SUN DEC 6</div></div>')
def foot(n, extra=''): return (f'<div class="foot"><span>PRISM · PLAYER ROLE &amp; INDIVIDUAL SITUATION MODEL{extra}</span>'
                               f'<span>{n} / {TOTAL_PAGES}</span></div>')

def ticket(t):
    g = C[C.ticket == t]
    p = math.prod(dec(a) for a in g.price_american)
    ngames = g.game.nunique()
    exact = ngames == len(g)
    sub = ('FOUR DIFFERENT GAMES · FANDUEL STANDARD PARLAY' if exact else
           (f'ABOUT {round(p):,} TO 1 · FANDUEL SETS THE FINAL' if t == 'LOTTERY' else 'ESTIMATE · FANDUEL SETS THE FINAL'))
    h = [f'<div class="seg"><div class="tier">{t}</div><div class="meta">{len(g)} LEGS · {ngames} GAMES</div>'
         f'<div class="odds"><div class="n">≈ +{(p - 1) * 100:,.0f}</div><div class="l">{sub}</div></div></div>']
    for i, r in enumerate(g.itertuples(), 1):
        h.append(f'<div class="lt"><div class="n">{i}</div><div class="body"><span class="nm">{e(r.player)}</span>{flag(r.player)}'
                 f'<span class="ps">{r.team} · {r.pos}</span><span class="gm">{r.game} {KO[r.game]}</span>'
                 f'<span class="cl">{rung(r)}</span></div><div class="px">{amer(r.price_american)}</div></div>')
    return '\n'.join(h)

def card(r, show_watch=True):
    w = f'<div class="rk">Watch: {e(r.watch)}</div>' if show_watch and isinstance(r.watch, str) and r.watch else ''
    return (f'<div class="tc"><h4>{e(r.player)}{flag(r.player)}</h4><div class="c">{rung(r)} · {amer(r.price_american)}</div>'
            f'<p>{e(r.football_reason)}</p><div class="f">LAST 5 · {last5(r)}</div>{w}</div>')

def earlier(r, t):
    order = ['SAFE', 'MODERATE', 'MEDIUM', 'HIGH']
    prev = order[:order.index(t)]
    return ((C.ticket.isin(prev)) & (C.player == r.player) & (C.market == r.market)).any()

def writeups(t):
    g = C[C.ticket == t]
    seen = [r for r in g.itertuples() if earlier(r, t)]
    new = [r for r in g.itertuples() if not earlier(r, t)]
    head = ''
    if seen:
        names = [f"{r.player} ({rung(r).lower()})" for r in seen]
        head = f'<div class="same">{e("; ".join(names).upper())}: SAME READ AS THE EARLIER TICKET.</div>'
    return '<div class="tele">' + head + ''.join(card(r) for r in new) + '</div>'

css = open('wk12_2026_thu_card_v6_broadcast.html', encoding='utf-8').read().split('<style>')[1].split('</style>')[0]
css += """
.bugs10{display:grid;grid-template-columns:repeat(2,1fr);gap:6px;margin:12px 0 8px}
.bug2{background:var(--panel);border-radius:4px;overflow:hidden;display:grid;grid-template-columns:1.2in 1fr}
.bug2 .sc{background:var(--panel2);padding:4px 8px;display:flex;flex-direction:column;justify-content:center}
.bug2 .tm{font-family:Teko,sans-serif;font-weight:600;font-size:15pt;line-height:1}
.bug2 .ln{font-family:'Barlow Condensed',sans-serif;font-weight:700;font-size:8pt;color:var(--gold);letter-spacing:.06em}
.bug2 .ko{font-family:'Barlow Condensed',sans-serif;font-weight:600;font-size:7.6pt;color:var(--muted);letter-spacing:.08em}
.bug2 .rd{padding:5px 8px;font-size:7.7pt;line-height:1.28;color:var(--body);align-self:center}
.bug2.off{opacity:.72}
.glance{display:grid;grid-template-columns:repeat(5,1fr);gap:7px;margin-top:6px}
.gl{background:var(--panel);border-radius:4px;padding:8px 10px;border-top:3px solid var(--gold)}
.gl .k{font-family:'Barlow Condensed',sans-serif;font-style:italic;font-weight:800;font-size:14pt;letter-spacing:.02em}
.gl .v{font-family:Teko,sans-serif;font-weight:700;font-size:20pt;line-height:1;color:var(--gold)}
.gl .s{font-family:'Barlow Condensed',sans-serif;font-weight:600;font-size:8.5pt;color:var(--muted);letter-spacing:.1em}
.h2{font-family:'Barlow Condensed',sans-serif;font-style:italic;font-weight:800;font-size:15pt;letter-spacing:.03em;margin:10px 0 2px}
.tight .lt{margin-bottom:4px}
.tight .tele{gap:6px;margin-top:8px}
.notes li{margin-bottom:3px}
.flag{display:inline-block;background:#f28c28;color:#0b1220;font-family:'Barlow Condensed',sans-serif;font-style:normal;
font-weight:800;font-size:7.5pt;letter-spacing:.08em;padding:1px 5px;border-radius:2px;margin:0 6px 0 4px;vertical-align:middle}
"""

pages = []
bugs = ''.join(f'<div class="bug2{" off" if rd.startswith("No legs") else ""}"><div class="sc"><div class="tm">{a} @ {h}</div>'
               f'<div class="ln">{fav} · O/U {tot}</div><div class="ko">{ko} · {e(v)}</div></div><div class="rd">{e(rd)}</div></div>'
               for a, h, fav, tot, ko, v, rd in BUGS)
gl = ''
for t in ['SAFE', 'MODERATE', 'MEDIUM', 'HIGH', 'LOTTERY']:
    g = C[C.ticket == t]; p = math.prod(dec(a) for a in g.price_american)
    gl += f'<div class="gl"><div class="k">{t}</div><div class="v">+{(p - 1) * 100:,.0f}</div><div class="s">{len(g)} LEGS · ESTIMATE</div></div>'
two = C[C.ticket != 'LOTTERY'].groupby('player').ticket.nunique()
two = ', '.join(two[two == 2].index)
notes = f"""<div class="notes"><h3>BEFORE YOU BET</h3><ul>
<li><b>Payouts are estimates.</b> SAFE is four different games, so FanDuel's standard parlay price should match if the lines have not moved. The other tickets have legs from the same game, which FanDuel prices together.</li>
<li><b>Prices were captured Saturday, Dec 5 at 7:20 PM ET.</b> If a line has moved, the price on your slip is the real one.</li>
<li><b>Every leg was audited one by one</b> (snaps, injury reports, QB, teammates in and out, every miss explained, model and matchup shown): see the leg diagnosis file. One leg is flagged NEW QB: McBride with Arizona's first-time starter Kedon Slovis (30+ in all 12 games with four QBs; the comparable game, Beck's first start, was 37).</li>
<li><b>On two tickets:</b> {e(two)}. The lottery does not count.</li>
<li><b>Check inactives:</b> about 11:30 AM for the 1:00 games, 2:35 PM for 4:05, 2:55 PM for 4:25, and 6:50 PM for Sunday night. Herbert has cleared and starts; Purdy flew in and is expected to play; Penix (MRI) is the open call, with Andy Dalton behind him. Only Bijan is in that game, and his carries held up with a backup QB.</li>
<li><b>Weather (National Weather Service, at kickoff):</b> 15-16 mph wind in Chicago, Nashville and Pittsburgh. Measured on 2022-25 games, receivers in that wind ran a median 77% of their normal yards and backs were unaffected, so those games carry only the lowest receiving rungs, on Moderate and Medium. Denver is calm with possible light snow; Foxborough is dry; four games are indoors.</li>
</ul></div>"""
pages.append(f'''<section class="page"><div class="mast"><svg class="crest" viewBox="0 0 330 110">{CREST}</svg>
<div class="titlebar"><div class="a">SUNDAY SLATE</div><div class="b">WEEK 13 · SUN DEC 6 2026 · FANDUEL LINES SAT 7:20 PM ET</div></div></div>
<div class="bugs10">{bugs}</div>
<div class="h2">THE CARD AT A GLANCE</div><div class="glance">{gl}</div>
{notes}{foot(1)}</section>''')
for n, t in [(2, 'SAFE'), (3, 'MODERATE'), (4, 'MEDIUM'), (5, 'HIGH')]:
    tight = ' tight' if len(C[C.ticket == t]) >= 6 else ''
    gap = 4 if tight else 12
    pages.append(f'<section class="page{tight}">{run(n)}<div style="height:{gap}px"></div>{ticket(t)}{writeups(t)}{foot(n)}</section>')
lot = C[C.ticket == 'LOTTERY']
def lot_reason(r):
    prev = C[(C.ticket != 'LOTTERY') & (C.player == r.player) & (C.market == r.market)].ticket.tolist()
    if prev:
        return f"Same read as {' and '.join(t.title() for t in prev)}, at his ceiling: model {r.model_proj:g}, main line {r.main_line:g}."
    return r.football_reason
lot_tele = '<div class="tele">' + ''.join(
    f'<div class="tc"><h4>{e(r.player)}</h4><div class="c">{rung(r)} · {amer(r.price_american)}</div><p>{e(lot_reason(r))}</p>'
    f'<div class="f">LAST 5 · {last5(r)}</div></div>' for r in lot.itertuples()) + '</div>'
lot_intro = ('<p class="intro">Hits only if four games go to plan: Buffalo controls New England, Miami chases Denver, '
             'Chicago and Jacksonville trade throws, Detroit\'s offense runs in the dome. Every leg is plus money with our '
             'projection above the main line; none over +500.</p>')
pages.append(f'<section class="page tight">{run(6)}<div style="height:4px"></div>{ticket("LOTTERY")}{lot_intro}{lot_tele}'
             f'{foot(6, " · BET ONLY WHAT YOU&#39;RE FINE LOSING")}</section>')

doc = (f'<!doctype html><html><head><meta charset="utf-8"><title>PRISM Week 13 Sunday Card</title>'
       f'<link rel="stylesheet" href="fonts.css"><style>{css}</style></head><body>\n' + '\n'.join(pages) + '\n</body></html>')
open(OUT, 'w', encoding='utf-8').write(doc)
print('wrote', OUT)
