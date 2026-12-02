"""Render the week-13 Thursday card (KC @ LA) into the Broadcast print layout.

Reads data/research/cards/wk13_2026_thu_kc_lar_card_v1.csv (tickets, prices, reasons, watch notes,
flags) and the last-five values in LAST5 (nflverse weekly stats), so the PDF is generated from the
card file rather than retyped. Run from this folder, then: node render_pdf.js <html> <pdf>.
"""
import html, math
import pandas as pd

CARD = '../wk13_2026_thu_kc_lar_card_v1.csv'
OUT = 'wk13_2026_thu_kc_lar_card_v1_broadcast.html'
C = pd.read_csv(CARD)
TIERS = ['SAFE', 'MODERATE', 'HIGH']
LAST5 = {  # oldest first
    ('Travis Kelce', 'rec_yards'): '67 · 72 · 30 · 74 · 71',
    ('Kenneth Walker III', 'rush_yards'): '177 · 128 · 36 · 69 · 102 (before the injury)',
    ('Kenneth Walker III', 'rec_yards'): '2 · 11 · 21 · 15 · 41 (before the injury)',
    ('Blake Corum', 'rush_yards'): '93 · 73 · 58 · 100 · 184',
    ('Matthew Stafford', 'pass_yards'): '195 · 157 · 228 · 249 · 140',
    ('Rashee Rice', 'rec_yards'): '53 · 49 · 82 · 53 · 19',
    ('Tyler Higbee', 'rec_yards'): '14 · 14 · 13 · 17 · 14',
    ('Patrick Mahomes', 'rush_yards'): '6 · 8 · 15 · 0 · 2',
}
WORD = {'rec_yards': 'REC YDS', 'rush_yards': 'RUSH YDS', 'pass_yards': 'PASS YDS', 'receptions': 'CATCHES'}
FLAG = {'Blake Corum': 'ROLE CHANGE', 'Kenneth Walker III': 'FIRST GAME BACK'}

e = html.escape
dec = lambda a: 1 + a / 100 if a > 0 else 1 + 100 / abs(a)
def amer(a): return f"+{int(a)}" if a > 0 else f"−{int(abs(a))}"
def rung(r):
    if r.side == 'UNDER':
        return f"UNDER {r.threshold:g} {WORD[r.market]}"
    return f"{int(r.threshold + 0.5)}+ {WORD[r.market]}"
def flag(p): return f' <span class="flag">{FLAG[p]}</span>' if p in FLAG else ''

CREST = ('<path d="M10 6 H90 V58 C90 84 70 98 50 106 C30 98 10 84 10 58 Z" fill="#13213b" stroke="#ffcf3f" stroke-width="5"/>'
         '<polygon points="50,24 28,70 72,70" fill="#f2f5fa"/><polygon points="50,24 50,70 72,70" fill="#c9d4e4"/>'
         '<rect x="22" y="80" width="56" height="5" fill="#ffcf3f"/>'
         '<text class="wm" x="108" y="74" font-size="74" fill="#f2f5fa">PRISM</text>'
         '<text x="110" y="98" font-size="17" fill="#ffcf3f" letter-spacing="5" font-weight="700">FOOTBALL MODEL</text>')
TOTAL = 4
def run(): return (f'<div class="run"><svg viewBox="0 0 330 110">{CREST}</svg>'
                   f'<div class="t">THURSDAY NIGHT<br>WEEK 13 · KC @ LA · THU DEC 3</div></div>')
def foot(n, extra=''): return (f'<div class="foot"><span>PRISM · PLAYER ROLE &amp; INDIVIDUAL SITUATION MODEL{extra}</span>'
                               f'<span>{n} / {TOTAL}</span></div>')
def odds(t):
    g = C[C.tier == t]
    return math.prod(dec(a) for a in g.price_american)

def ticket(t):
    g = C[C.tier == t]
    h = [f'<div class="seg"><div class="tier">{t}</div><div class="meta">{len(g)} LEGS · ONE GAME</div>'
         f'<div class="odds"><div class="n">≈ +{(odds(t) - 1) * 100:,.0f}</div><div class="l">ESTIMATE · FANDUEL SETS THE FINAL</div></div></div>']
    for i, r in enumerate(g.itertuples(), 1):
        h.append(f'<div class="lt"><div class="n">{i}</div><div class="body"><span class="nm">{e(r.player)}</span>{flag(r.player)}'
                 f'<span class="ps">{r.team} · {r.pos}</span><span class="gm">KC @ LA 8:15</span>'
                 f'<span class="cl">{rung(r)}</span></div><div class="px">{amer(r.price_american)}</div></div>')
    return '\n'.join(h)

def card(r):
    w = f'<div class="rk">Watch: {e(r.watch)}</div>' if isinstance(r.watch, str) and r.watch else ''
    return (f'<div class="tc"><h4>{e(r.player)}{flag(r.player)}</h4><div class="c">{rung(r)} · {amer(r.price_american)}</div>'
            f'<p>{e(r.football_reason)}</p><div class="f">LAST 5 · {LAST5[(r.player, r.market)]}</div>{w}</div>')

def writeups(t):
    g = C[C.tier == t]
    earlier = C[C.tier.isin(TIERS[:TIERS.index(t)])]
    key = lambda r: (r.player, r.market, r.side, r.threshold)
    seen = {key(r) for r in earlier.itertuples()}
    same = [r.player for r in g.itertuples() if key(r) in seen]
    new = [r for r in g.itertuples() if key(r) not in seen]
    note = ''
    if same:
        txt = same[0] if len(same) == 1 else ', '.join(same[:-1]) + ' and ' + same[-1]
        note = f'<div class="same">{e(txt.upper())}: SAME LINE AND READ AS AN EARLIER TICKET.</div>'
    return '<div class="tele">' + note + ''.join(card(r) for r in new) + '</div>'

css = open('wk12_2026_thu_card_v6_broadcast.html', encoding='utf-8').read().split('<style>')[1].split('</style>')[0]
css += """
.flag{display:inline-block;margin-left:6px;padding:1px 6px;border-radius:3px;background:var(--gold);color:#13213b;
 font-family:'Barlow Condensed',sans-serif;font-weight:800;font-size:7.5pt;letter-spacing:.08em;vertical-align:middle}
.bigbug{background:var(--panel);border-radius:4px;overflow:hidden;display:grid;grid-template-columns:1.9in 1fr;margin:14px 0 10px}
.bigbug .sc{background:var(--panel2);padding:10px 12px;display:flex;flex-direction:column;justify-content:center}
.bigbug .tm{font-family:Teko,sans-serif;font-weight:600;font-size:26pt;line-height:1}
.bigbug .ln{font-family:'Barlow Condensed',sans-serif;font-weight:700;font-size:10pt;color:var(--gold);letter-spacing:.06em}
.bigbug .ko{font-family:'Barlow Condensed',sans-serif;font-weight:600;font-size:9pt;color:var(--muted);letter-spacing:.08em}
.bigbug .rd{padding:10px 14px;font-size:9pt;line-height:1.4;color:var(--body)}
.bigbug .rd b{color:var(--ink,#f2f5fa)}
.glance{display:grid;grid-template-columns:repeat(3,1fr);gap:8px;margin-top:6px}
.gl{background:var(--panel);border-radius:4px;padding:8px 10px;border-top:3px solid var(--gold)}
.gl .k{font-family:'Barlow Condensed',sans-serif;font-style:italic;font-weight:800;font-size:14pt;letter-spacing:.02em}
.gl .v{font-family:Teko,sans-serif;font-weight:700;font-size:22pt;line-height:1;color:var(--gold)}
.gl .s{font-family:'Barlow Condensed',sans-serif;font-weight:600;font-size:8.5pt;color:var(--muted);letter-spacing:.1em}
.h2{font-family:'Barlow Condensed',sans-serif;font-style:italic;font-weight:800;font-size:15pt;letter-spacing:.03em;margin:12px 0 2px}
"""

read = ("<b>Kansas City's line is hurting.</b> Right guard Trey Smith is out, and two more linemen are limited, "
        "against the Rams' front. Expect Mahomes to get the ball out fast: Kelce, Rice and throws to the backs. "
        "Kenneth Walker III is back from a groin injury, so Emmett Johnson goes back to a backup role.<br>"
        "<b>The Rams are without Puka Nacua and Davante Adams.</b> The offense runs through Blake Corum, "
        "who has taken over the backfield, while Higbee's role has shrunk. "
        "Both defenses are among the toughest on receivers. A low total (42.5) says a grind.")
gl = ''.join(f'<div class="gl"><div class="k">{t}</div><div class="v">+{(odds(t) - 1) * 100:,.0f}</div>'
             f'<div class="s">{len(C[C.tier == t])} LEGS · ESTIMATE</div></div>' for t in TIERS)
notes = """<div class="notes"><h3>BEFORE YOU BET</h3><ul>
<li><b>The payouts are estimates.</b> All legs are from one game, so FanDuel prices them together as a same-game parlay. The number on your slip will differ; if SAFE comes back under +150, a leg needs swapping.</li>
<li><b>Prices were captured Wednesday, Dec 2 at 12:20 PM ET.</b> If a line has moved, the price on your slip is the real one.</li>
<li><b>Two flagged legs.</b> <b>Corum, ROLE CHANGE:</b> he was the backup early in the season and is now the lead back, so his season record was not used. <b>Walker, FIRST GAME BACK:</b> a full week of practice and no injury tag, but his workload could be managed.</li>
<li><b>The tickets share players.</b> Kelce, Walker and Stafford are on SAFE and MODERATE; Corum and Rice on SAFE and HIGH; Higbee on MODERATE and HIGH. No player is on more than two.</li>
<li><b>Check inactives about 6:45 PM ET Thursday.</b> Indoors at SoFi, so weather is not a factor.</li>
</ul></div>"""
pages = [f'''<section class="page"><div class="mast"><svg class="crest" viewBox="0 0 330 110">{CREST}</svg>
<div class="titlebar"><div class="a">THURSDAY NIGHT</div><div class="b">WEEK 13 · THU DEC 3 2026 · FANDUEL LINES WED 12:20 PM ET</div></div></div>
<div class="bigbug"><div class="sc"><div class="tm">KC @ LA</div><div class="ln">KC −2.5 · O/U 42.5</div>
<div class="ko">8:15 PM ET · SOFI · INDOORS</div></div><div class="rd">{read}</div></div>
<div class="h2">THE CARD AT A GLANCE</div><div class="glance">{gl}</div>
{notes}{foot(1)}</section>''']
for n, t in [(2, 'SAFE'), (3, 'MODERATE'), (4, 'HIGH')]:
    extra = " · BET ONLY WHAT YOU'RE FINE LOSING" if t == 'HIGH' else ''
    pages.append(f'<section class="page">{run()}<div style="height:12px"></div>{ticket(t)}{writeups(t)}{foot(n, extra)}</section>')
doc = (f'<!doctype html><html><head><meta charset="utf-8"><title>PRISM Week 13 Thursday Card</title>'
       f'<link rel="stylesheet" href="fonts.css"><style>{css}</style></head><body>\n' + '\n'.join(pages) + '\n</body></html>')
open(OUT, 'w', encoding='utf-8').write(doc)
print('wrote', OUT)
