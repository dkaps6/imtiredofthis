#!/usr/bin/env python3
"""Retrospective evidence-lineage diagnostic. No ranking, fitting, or production changes."""
import csv
import re
from collections import Counter
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data/research/ranking_audit"
DOC = ROOT / "docs/research"

def rows(path):
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))

def unique_index(items, keys):
    result = {}
    for row in items:
        key = tuple(row[k] for k in keys)
        if key in result:
            raise ValueError(f"Duplicate source key {key}")
        result[key] = row
    return result

def number(v):
    return float(v) if v not in ("", None) else None

def raw_share(text):
    match = re.search(r"(targets|carries|attempts) share season (\d+)%, last 3 (\d+)%", text)
    return match.groups() if match else ("", "", "")

def threshold_boundary(side, line):
    # Final board OVER integers are inclusive milestone display labels, e.g. 30+
    if side == "OVER" and line.is_integer():
        return line - .5
    return line

def build():
    final = rows(DATA / "2026_wk15_sunday_pregame_evidence_join.csv")
    morning = unique_index(rows(DOC / "PRISM_WK15_SUNDAY_PRE_INACTIVES_RANKED_BOARD_REV2_2026_12_20.csv"), ("player", "team", "market", "side"))
    dossier = unique_index(rows(DOC / "PRISM_WK15_SUNDAY_DOSSIER_REVIEW_2026_12_20.csv"), ("name", "team"))
    main = unique_index([r for r in rows(DATA / "2026_wk15_main_market_backtest.csv") if r["window"].startswith("Sunday")], ("player", "team", "market"))
    assert len(final) == 24 and [int(r["rank"]) for r in final] == list(range(1, 25))
    assert len(dossier) == 185 and len(morning) == 23
    result = []
    for f in final:
        key = (f["player"], f["team"], f["market"])
        d = dossier[key[:2]]
        a = main[key]
        q = morning.get((*key, f["direction"]), {})
        exact = f["same_exact_threshold"] == "True"
        line = float(f["line"])
        boundary = threshold_boundary(f["direction"], line)
        sign = 1 if f["direction"] == "OVER" else -1
        model, sd = float(a["proj"]), float(a["sd"])
        assert sd > 0 and float(f["actual"]) == float(a["actual"])
        assert (sign * (float(a["actual"]) - boundary) > 0) == (f["result"] == "W")
        if exact:
            assert q and abs(float(q["line"]) - boundary) < 1e-8
        share_kind, season_share, recent_share = raw_share(d["role_detail"])
        invalid = bool(season_share and (int(season_share) > 100 or int(recent_share) > 100))
        actual_ypt = float(a["actual"]) / float(a["targets"]) if f["market"] == "rec_yards" and number(a["targets"]) else ""
        actual_ypa = float(a["actual"]) / float(a["attempts"]) if f["market"] == "pass_yards" and number(a["attempts"]) else ""
        # Archive all evidence with a source timestamp; do not merge distinct snapshots into a fake final distribution.
        result.append(dict(
            rank=f["rank"], player=f["player"], team=f["team"], market=f["market"], direction=f["direction"],
            final_display_line=f["line"], integer_equivalent_boundary=boundary, final_quoted_odds=f["odds"],
            final_recorded_mean=f["model"], final_point_distance=round(sign*(float(f["model"])-boundary),6),
            morning_route=q.get("route",""), morning_exact_threshold=exact,
            morning_line=q.get("line",""), morning_last5_at_morning_line=q.get("last5",""),
            morning_historical_hits_if_exact=q.get("game_log_hits","") if exact else "",
            morning_historical_n_if_exact=q.get("game_log_rows","") if exact else "",
            morning_recent_hits_if_exact=q.get("last5_hits","") if exact else "",
            morning_raw_model_p_if_exact=q.get("raw_model_p","") if exact else "",
            history_scope="role-change numerator/denominator is mixed state; use narrative current-role sample" if q.get("route")=="ROLE_CHANGE" else "archived pregame counts; not calibrated probability" if exact else "no exact REV2 threshold counts",
            dossier_original_status=d["status"], dossier_role=d["role"], dossier_role_detail=d["role_detail"],
            roster_flag_text=d["red"], dossier_reason=d["reason"], share_kind=share_kind,
            season_share_raw_pct=season_share, last3_share_raw_pct=recent_share,
            share_validity="INCONSISTENT_PERCENT_GT_100; do not use" if invalid else "transcribed; not independently validated" if share_kind else "unavailable",
            morning_reason=q.get("reason",""), morning_updated_read=q.get("updated_read",""), morning_source=q.get("official_source",""),
            archived_main_line=a["line"], archived_main_mean=a["proj"], archived_main_sd=a["sd"],
            archived_main_snapshot=a["archived_at_utc"], archived_main_run=a["run"],
            archived_mean_matches_final=abs(float(f["model"])-model)<1e-8,
            archived_mean_sd_scaled_distance=round(sign*(model-boundary)/sd,6),
            archive_distance_note="same archive mean+SD; descriptive distance, not normal probability or final rung distribution",
            archived_qb_attempts_diagnostic=a["qb_pred_attempts"], archived_qb_ypa_diagnostic=a["qb_pred_ypa"],
            archived_main_source=a["archive_url"],
            actual_stat=a["actual"], actual_targets=a["targets"], actual_receptions=a["rec"],
            actual_carries=a["carries"], actual_pass_attempts=a["attempts"],
            actual_rec_yards_per_target=round(actual_ypt,6) if actual_ypt!="" else "",
            actual_pass_yards_per_attempt=round(actual_ypa,6) if actual_ypa!="" else "",
            actual_final_signed_distance=round(sign*(float(a["actual"])-boundary),6),
            result=f["result"], actual_source=a["gamebook_url"]))
    return result

def summarize(result):
    for label, subset in (("top seven",result[:7]),("remainder",result[7:]),("all",result)):
        print(label, len(subset), Counter((r["morning_route"],r["result"]) for r in subset))
        for desc, floor in (
            ("exact-rung floor", [r for r in subset if r["morning_route"]=="FLOOR" and r["morning_exact_threshold"]]),
            ("exact-rung receiving-yards floor", [r for r in subset if r["morning_route"]=="FLOOR" and r["morning_exact_threshold"] and r["market"]=="rec_yards"])):
            print(desc, len(floor), Counter(r["result"] for r in floor),
                  "historical mean", round(mean(float(r["morning_historical_hits_if_exact"])/float(r["morning_historical_n_if_exact"]) for r in floor),6),
                  "last5 mean", round(mean(float(r["morning_recent_hits_if_exact"])/5 for r in floor),6),
                  "5/5", Counter(r["result"] for r in floor if r["morning_recent_hits_if_exact"]=="5"),
                  "distance diagnostic mean",round(mean(r["archived_mean_sd_scaled_distance"] for r in floor),6))
    print("exact threshold joins:",sum(r["morning_exact_threshold"] for r in result))
    print("source matched means:",sum(r["archived_mean_matches_final"] for r in result))
    print("dossier status:",Counter(r["dossier_original_status"] for r in result))
    print("invalid share:",[(r["player"],r["season_share_raw_pct"],r["last3_share_raw_pct"]) for r in result if r["share_validity"].startswith("INCONSISTENT")])
    print("QB opportunity/efficiency diagnostics:")
    for r in result:
        if r["market"]=="pass_yards":
            print(r["rank"],r["player"],r["archived_qb_attempts_diagnostic"],r["actual_pass_attempts"],r["archived_qb_ypa_diagnostic"],r["actual_pass_yards_per_attempt"],r["result"])

if __name__ == "__main__":
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,required=False,help="Optional CSV output; default prints summary only.")
    args=parser.parse_args()
    result=build()
    summarize(result)
    if args.output:
        with args.output.open("w",newline="",encoding="utf-8") as handle:
            writer=csv.DictWriter(handle,fieldnames=list(result[0]))
            writer.writeheader()
            writer.writerows(result)
