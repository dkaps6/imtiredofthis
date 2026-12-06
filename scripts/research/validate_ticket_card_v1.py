#!/usr/bin/env python3
"""Check a drafted ticket card against the operator's binding construction rules.

Source of the rules: WEEK8_USER_BINDING_TICKET_PAYOUT_AND_CONSTRUCTION_OVERRIDE
(with its 2026-11-13 SAFE-floor addendum), the lottery rejection record, and
MODEL_BACKED_ALT_LINE_PARLAY_CONSTRUCTION_V1. This script decides nothing about
which bets are good. It only refuses a card that breaks a rule the operator has
already stated, so the rule does not depend on anyone remembering it.

Input CSV, one row per leg:
  ticket, tier, player, market, side, threshold, price_american, book,
  football_reason, state_label, price_basis
  tier        SAFE | MODERATE | MEDIUM | HIGH | LOTTERY | MOONSHOT
  price_basis quote (a real book parlay quote) | naive_product (legs multiplied)
  state_label HEALTHY_FULL | INJURY_LIMITED | PARTIAL_GAME | DNP_INACTIVE |
              RETURN_FROM_INJURY | UNRESOLVED_CONTEXT
Optional per-leg column `model_prob`: our stated probability that the leg hits. When
present, a leg whose probability does not exceed its price's breakeven is refused on
EVERY tier -- HIGH and LOTTERY lower the combined probability through leg count, they
do not lower the standard each leg must meet.
Optional per-ticket column `status` = UNSOLVED for a LOTTERY that cannot be built.

Rule 25 (operator, 2026-12-02, YOUR_RULES_PLAIN_ENGLISH.md), as narrowed by him the same day
("It's causing issues"): an OVER leg priced -149 to +500 needs the model projection at or above
the main line, on every tier including the LOTTERY. That is rule 26's plus check, which reports
it. A minus-money leg (-150 or shorter) is NOT refused for a model-under conflict: the player's
own floor, his snap role and the football read decide (weeks 9-12: such legs that passed the
floor ran +1.0% vs -3.8% for model-agreeing ones). Every leg still needs `main_line` and
`model_proj`. An `operator_override` naming "rule 25" or "rule 26" records his own call.

Rule 26 (operator, 2026-12-02): every OVER leg on EVERY ticket, LOTTERY included, passes the
check for its price (scripts/research/leg_checks_v1.py): price -150 or shorter needs the
player's own floor + a steady snap role; -149 to +500 needs the model to agree, a steady role and
a rung within 25% of the projection; WR/TE catch counts and anything over +500 fail. Each leg
needs `pos`, `own_n`, `own_rate`, `own_last5`, `role_ok` (the builder fills them). An
`operator_override` naming "rule 26" downgrades a failure to a warning. UNDER legs have no
measured check yet and are warned. The football read is still required on top (rule 24).
A leg whose `role_change` column names a real role change (starter ahead of him out, promoted,
new QB) skips the floor and snap-role parts and is always flagged as a ROLE CHANGE warning.

Rule 27 (operator, 2026-12-03): no QB rushing yards legs, over or under, on any tier. An
`operator_override` naming "rule 27" records his own call as a warning.

Rule 28 (operator, 2026-12-04): a deep-dive dossier for every player before any play. Every leg
needs `dossier` = the path of the game's dossier file from scripts/research/player_dossier_v1.py.
Every RED flag that file raised for the player must be answered in the leg's `red_flag_answer`
(how the football read gets past it); an unanswered RED flag refuses the card.

Rule 29 (operator, 2026-12-04): tiers are ordered SAFE < MODERATE < MEDIUM < HIGH < LOTTERY. When
the same player, market and side appear on two tiers, the safer tier must hold the safer number:
an OVER's threshold on the safer tier may not be higher, an UNDER's may not be lower.

Two-ticket limit: a PLAYER may be on at most two tickets; the LOTTERY does not count (operator's
waiver, 2026-11-26, rule 14). A GAME is not capped (operator, 2026-12-02): another validated
player from the same game may be used.

Exit code 1 if any ERROR is raised. WARNINGs never fail the run but are printed.
"""
from __future__ import annotations
import argparse, os, sys
import pandas as pd

from scripts.research.leg_checks_v1 import check as leg_check

SAFE_FLOOR_AMERICAN = 150            # strictly over, per the 2026-11-13 addendum
LOTTERY_MIN_AMERICAN = 24900         # 250x gross on the stake (override + rejection record)
MAX_REGULAR_TICKETS_PER_PLAYER = 2   # five regular tickets; MOONSHOT is separate
REGULAR = {"SAFE", "MODERATE", "MEDIUM", "HIGH", "LOTTERY"}
BAD_STATES = {"DNP_INACTIVE", "RETURN_FROM_INJURY", "UNRESOLVED_CONTEXT", "PARTIAL_GAME"}
# Fail closed (AGENTS.md anomaly gate): an inactive player, or one whose context is
# unresolved (e.g. first game with a new team), cannot carry a leg at all.
REFUSED_STATES = {"DNP_INACTIVE", "UNRESOLVED_CONTEXT"}
NEED = ["ticket", "tier", "player", "market", "side", "threshold", "price_american",
        "book", "football_reason", "state_label", "price_basis"]
RULE25_NEED = ["main_line", "model_proj"]
RULE26_NEED = ["pos", "own_n", "own_rate", "own_last5", "role_ok"]
# The operator waived the two-ticket limit for the lottery on 2026-11-26 (rule 14).
CAP_TIERS = REGULAR - {"LOTTERY"}


def _nk(name) -> str:
    """Name key across sources (board "Joe Milton", dossier "Joe Milton III"): a RED flag must
    never be missed because of a suffix or punctuation."""
    import re
    s = re.sub(r"[^a-z ]", "", str(name).lower().replace("-", " "))
    return " ".join(w for w in s.split() if w not in {"jr", "sr", "ii", "iii", "iv", "v"})


def _blank(v) -> bool:
    return v is None or (isinstance(v, float) and pd.isna(v)) or str(v).strip().lower() in {"", "nan", "none"}


def rule25(t, tier, r, E, W) -> None:
    """Rule 25 inputs must be present. The conflict itself is judged by rule 26's plus check
    (legs priced -149 to +500); minus-money legs are not refused for it (operator, 2026-12-02)."""
    mp, ml = getattr(r, "model_proj", None), getattr(r, "main_line", None)
    if _blank(mp) or _blank(ml):
        E(t, f"{r.player} {r.market}: rule 25 cannot be checked, main_line or model_proj is missing")
        return
    mp, ml = float(mp), float(ml)
    if r.side == "UNDER" and mp > ml:
        W(t, f"{r.player} {r.market} UNDER while the model projects {mp:.1f} above the main line {ml:g} "
             "(the mirror of rule 25; not his rule, flagged only)")


def rule26(t, tier, r, E, W) -> None:
    """Every leg passes the check for its price (operator, 2026-12-02)."""
    g = lambda c: getattr(r, c, None)
    status, why = leg_check(r.price_american, g("pos"), r.market, r.side, g("threshold"), g("model_proj"),
                            g("main_line"), g("own_n"), g("own_rate"), g("own_last5"), g("role_ok"),
                            g("role_change"))
    if status == "PASS":
        return
    if status == "ROLE_CHANGE":
        W(t, f"FLAG {r.player} {r.market}: {why} (rule 26 role-change exception; tracked separately)")
        return
    msg = f"{r.player} {r.market} {r.side} {float(r.price_american):+.0f}: {why} (rule 26 leg check)"
    if status == "NOT_COVERED":
        W(t, msg)
    elif any(x in str(g("operator_override") or "").lower() for x in ("rule 26", "rule 25")):
        W(t, msg + "; played on the operator's recorded override")
    else:
        E(t, msg)


def rule28(t, r, E, cache) -> None:
    """Dossier on file, and every RED flag for this player answered (operator, 2026-12-04)."""
    path = str(getattr(r, "dossier", "") or "").strip()
    if _blank(path):
        E(t, f"{r.player}: no dossier (rule 28: deep-dive research on every player before any play)")
        return
    flags_path = path.replace("_dossier_v1.md", "_flags_v1.csv")
    if not os.path.exists(path) or not os.path.exists(flags_path):
        E(t, f"{r.player}: dossier {path} or its flags file is missing (rule 28)")
        return
    if flags_path not in cache:
        cache[flags_path] = pd.read_csv(flags_path)
    f = cache[flags_path]
    red = f[(f.player.map(_nk) == _nk(r.player)) & (f.flag == "RED")] if len(f) else f
    if len(red) and _blank(getattr(r, "red_flag_answer", None)):
        E(t, f"{r.player}: {len(red)} RED flag(s) in his dossier not answered (rule 28): "
             + " | ".join(red.detail.astype(str)))


def dec(a: float) -> float:
    a = float(a)
    return 1 + a / 100 if a > 0 else 1 + 100 / -a


def amer(d: float) -> int:
    return int(round((d - 1) * 100)) if d >= 2 else int(round(-100 / (d - 1)))


def validate(df: pd.DataFrame, safe_floor: float = SAFE_FLOOR_AMERICAN) -> list[tuple[str, str, str]]:
    out: list[tuple[str, str, str]] = []
    E = lambda t, m: out.append(("ERROR", str(t), m))
    W = lambda t, m: out.append(("WARNING", str(t), m))
    miss = [c for c in NEED if c not in df.columns]
    if miss:
        return [("ERROR", "-", f"missing columns {miss}")]
    d = df.copy()
    d["tier"] = d.tier.astype(str).str.upper().str.strip()
    d["side"] = d.side.astype(str).str.upper().str.strip()
    d["market"] = d.market.astype(str).str.lower().str.strip()
    miss25 = [c for c in RULE25_NEED if c not in d.columns]
    if miss25:
        E("-", f"rule 25 cannot be checked: the card has no {miss25} column(s); every leg needs both")
    miss26 = [c for c in RULE26_NEED if c not in d.columns]
    if miss26:
        E("-", f"rule 26 leg checks cannot run: the card has no {miss26} column(s); "
               "fill them with scripts/research/leg_checks_v1.py")
    cache: dict = {}
    for t, g in d.groupby("ticket", sort=False):
        tier = g.tier.iloc[0]
        if g.tier.nunique() > 1:
            E(t, "ticket carries more than one tier"); continue
        books = set(g.book.astype(str).str.lower().str.strip())
        if len(books) != 1 or "" in books or "nan" in books:
            E(t, f"legs must all be priced at ONE book to be placeable; found {sorted(books)}")
        if g.player.duplicated().any():
            E(t, "same player twice on one ticket")
        prod = 1.0
        for p in g.price_american:
            prod *= dec(p)
        odds = amer(prod)
        basis = set(g.price_basis.astype(str).str.lower().str.strip())
        if basis != {"quote"}:
            W(t, f"combined {odds:+d} is {'/'.join(sorted(basis))}, not a verified book quote; "
                 "state it as an estimate, never as the price")
        if tier == "SAFE" and not odds > safe_floor:
            E(t, f"SAFE combined odds {odds:+d} is not over +{safe_floor:g}")
        unsolved = "status" in g.columns and g.status.astype(str).str.upper().eq("UNSOLVED").any()
        if tier == "LOTTERY" and not unsolved and odds < LOTTERY_MIN_AMERICAN:
            E(t, f"LOTTERY combined {odds:+d} is under +{LOTTERY_MIN_AMERICAN} (250x); "
                 "build it properly or mark it UNSOLVED, do not rebrand a smaller ticket")
        if (g.market == "receptions").all():
            E(t, "ticket is made only of reception lines")
        for r in g.itertuples():
            mp = getattr(r, "model_prob", None)
            if str(getattr(r, "edge_basis", "model")) == "cushion":
                # Nov 9 rule: the model-backed edge is the rung sitting >= 1.5x under the
                # projection (week-9 measured +EV band), not a per-leg probability.
                cu = float(getattr(r, "cushion", 0) or 0)
                if cu < 1.5:
                    E(t, f"{r.player} {r.market}: cushion {cu:.2f} is under 1.5x the projection")
            elif str(getattr(r, "edge_basis", "model")) == "history":
                # Edge from the player's own history; the model must clear the line
                # (checked by the builder). Validate the stated history here.
                h, n = (int(x) for x in str(getattr(r, "own", "0/0")).split("/"))
                if not n or h / n <= 1 / dec(r.price_american):
                    E(t, f"{r.player} {r.market}: own history {h}/{n} does not exceed breakeven "
                         f"{1 / dec(r.price_american):.3f}; every leg needs an edge")
            elif mp is None or pd.isna(mp):
                if "model_prob" in g.columns and tier in {"HIGH", "LOTTERY"}:
                    W(t, f"{r.player} {r.market}: no model probability stated on a {tier} leg")
            elif float(mp) <= 1 / dec(r.price_american):
                E(t, f"{r.player} {r.market}: model probability {float(mp):.3f} does not exceed "
                     f"breakeven {1 / dec(r.price_american):.3f}; every leg needs an edge, "
                     "including on HIGH and LOTTERY")
            if not str(r.football_reason).strip() or str(r.football_reason).strip().lower() == "nan":
                E(t, f"{r.player} {r.market}: no football reason stated")
            state = str(r.state_label).strip().upper()
            if state in REFUSED_STATES:
                E(t, f"{r.player}: state {r.state_label} is refused; an unresolved or inactive "
                     "player cannot carry a leg (anomaly gate)")
            elif state in BAD_STATES:
                W(t, f"{r.player}: state {r.state_label} cannot be affirmative evidence (anomaly gate)")
            if r.market in {"rush_yards", "rush_rec_yards"} and r.side == "UNDER":
                W(t, f"{r.player} {r.market} UNDER is in the known-systematic RB under family; "
                     "needs an explicit football exception")
            if not miss25:
                rule25(t, tier, r, E, W)
            if not miss26:
                rule26(t, tier, r, E, W)
            rule28(t, r, E, cache)
            if str(getattr(r, "pos", "")).strip().upper() == "QB" and r.market == "rush_yards":
                msg = f"{r.player} rush_yards {r.side}: no QB rushing yards legs, over or under (rule 27)"
                if "rule 27" in str(getattr(r, "operator_override", "") or "").lower():
                    W(t, msg + "; played on the operator's recorded override")
                else:
                    E(t, msg)
    order = {"SAFE": 0, "MODERATE": 1, "MEDIUM": 2, "HIGH": 3, "LOTTERY": 4, "MOONSHOT": 5}
    d["_o"] = d.tier.map(order)
    for (pl, mk, sd), g in d[d._o.notna()].groupby(["player", "market", "side"]):
        g = g.sort_values("_o")
        for i in range(len(g)):
            for j in range(i + 1, len(g)):
                a, b = g.iloc[i], g.iloc[j]
                if a._o == b._o:
                    continue
                bad = float(a.threshold) > float(b.threshold) if sd == "OVER" else float(a.threshold) < float(b.threshold)
                if bad:
                    E("-", f"{pl} {mk} {sd}: {a.tier} has {a.threshold:g} but the riskier {b.tier} has {b.threshold:g}; "
                           "the safer ticket must hold the safer number (rule 29)")
    reg = d[d.tier.isin(CAP_TIERS)]
    cnt = reg.groupby("player").ticket.nunique()
    for p, n in cnt[cnt > MAX_REGULAR_TICKETS_PER_PLAYER].items():
        E("-", f"{p} appears on {n} regular tickets (limit {MAX_REGULAR_TICKETS_PER_PLAYER})")
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("card")
    ap.add_argument("--safe-floor", type=float, default=SAFE_FLOOR_AMERICAN)
    a = ap.parse_args()
    res = validate(pd.read_csv(a.card), a.safe_floor)
    for sev, t, m in res:
        print(f"{sev:8s} [{t}] {m}")
    errs = sum(1 for s, *_ in res if s == "ERROR")
    print(f"\n{errs} error(s), {len(res) - errs} warning(s)")
    return 1 if errs else 0


if __name__ == "__main__":
    sys.exit(main())
