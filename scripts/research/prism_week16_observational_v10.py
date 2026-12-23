"""Research-only W16 intake and prospective observation validation. No prices or model edits.
python scripts/research/prism_week16_observational_v10.py --repo-root .
For local downloaded files: --scratch --repo-root . --out v10_output
The freeze validator does not establish that a cited source is truthful; human review is required.
"""
import argparse, csv, gzip, hashlib, io, json, math
from collections import Counter
from datetime import datetime
from pathlib import Path

BASE=Path('data/market_track_record/replay_inputs/2026_wk16')
AUDIT=Path('data/research/ranking_audit')
STEM='2026_wk16_'
EXPECTED_MANIFEST='40e722d43c9a0524f66bae88a9e5734b24a3a283'
FILES={
 'data/player_form_consensus.csv':'wk16_form_v10.csv',
 'data/team_week_map.csv':'wk16_team_week_map.csv',
 'data/injuries.csv':'wk16_injuries.csv',
 'data/injuries_source_status.json':'wk16_injuries_source_status.json',
 'data/weather_week.csv':'wk16_weather_week.csv',
 'data/qb_promoted_team_context.csv':'wk16_qb_promoted_team_context.csv',
}
# Strict pregame observation, not a new numerical model. Append revisions; do not overwrite.
PREGAME='observation_id,version,supersedes_id,v4_record_id,event_id,verified_kickoff_utc,kickoff_source,evidence_cutoff_utc,season,week,player_identity_key,player,team,opponent,market,scenario_id,scenario_type,scenario_description,scenario_evidence_state,team_plays_low,team_plays_base,team_plays_high,opportunity_unit,team_market_opportunity_low,team_market_opportunity_base,team_market_opportunity_high,team_mix_definition,team_mix_evidence,individual_market_share_low,individual_market_share_base,individual_market_share_high,share_denominator,player_market_opportunity_low,player_market_opportunity_base,player_market_opportunity_high,conversion_unit,conversion_low,conversion_base,conversion_high,availability_state,availability_evidence,role_state,role_evidence,matchup_environment_evidence,opponent_injuries_ol_qb_coaching_context,missing_or_contradictory_evidence,known_prior_anomaly,state_label,source_refs_and_published_times,source_latest_published_utc,base_snapshot_run,base_snapshot_blob,original_board_ref,original_disposition,original_line_record_ref,football_narrative'.split(',')
POSTGAME='observation_id,pregame_observation_id,pregame_version,event_id,player_identity_key,market,observed_as_of_utc,official_source,actual_participation_state,actual_team_offensive_plays,actual_team_market_opportunity,actual_player_market_opportunity,actual_share,actual_conversion,actual_market_outcome,realized_game_state,team_play_count_status,market_mix_status,individual_share_status,conversion_status,availability_status,observed_scenario_id,scenario_match,exposure_truncation,prior_anomaly_reconciliation,foreseeability_label,pregame_evidence_pointer,postgame_only_evidence,no_causal_claim_note,unresolved_evidence'.split(',')
SOURCE_STATUS={
'data/player_form_consensus.csv':'SOURCE_ONLY_NO_ROLE_CERTIFICATION',
'data/team_week_map.csv':'MATCHUP_JOIN_OK_KICKOFF_UNVERIFIED',
'data/injuries.csv':'NO_OFFICIAL_REPORT_NOT_HEALTHY',
'data/injuries_source_status.json':'NO_OFFICIAL_REPORT',
'data/weather_week.csv':'FORECAST_SNAPSHOT_KICKOFF_AND_FRESHNESS_UNVERIFIED',
'data/qb_promoted_team_context.csv':'STRICTLY_PRIOR_WEEK_METADATA_NOT_FULL_VALIDATION'}
def readcsv(raw): return list(csv.DictReader(io.StringIO(raw.decode('utf-8-sig'))))
def write(path,fields,rows):
    with path.open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields,lineterminator='\n');w.writeheader();w.writerows(rows)
def dt(v):
    d=datetime.fromisoformat(v.replace('Z','+00:00'))
    if d.tzinfo is None: raise ValueError('time zone required')
    return d
def assert_freeze(rows):
    """Checks populated research observations; blank template is not a freeze."""
    if not rows: raise ValueError('no populated pregame observations')
    seen={}; heads={}
    for r in rows:
        for k in ('observation_id','version','event_id','verified_kickoff_utc','kickoff_source',
                  'evidence_cutoff_utc','player_identity_key','player','team','opponent','market',
                  'scenario_id','scenario_type','scenario_evidence_state','source_refs_and_published_times',
                  'source_latest_published_utc','availability_state','role_state','football_narrative'):
            if not r.get(k): raise ValueError(f'missing {k}')
        if r['observation_id'] in seen: raise ValueError('duplicate observation_id')
        if str(r.get('season'))!='2026' or str(r.get('week'))!='16': raise ValueError('wrong season/week')
        source,cutoff,kick=map(dt,(r['source_latest_published_utc'],r['evidence_cutoff_utc'],r['verified_kickoff_utc']))
        if not source<=cutoff<kick: raise ValueError('source/cutoff/kickoff chronology invalid')
        if r['scenario_type'] not in {'BASE','ALTERNATE'}: raise ValueError('scenario type')
        if r['scenario_evidence_state'] not in {'SUPPORTED','CONDITIONAL','UNRESOLVED'}: raise ValueError('evidence state')
        if r['scenario_evidence_state']=='UNRESOLVED' and not r.get('missing_or_contradictory_evidence'):
            raise ValueError('unresolved evidence requires reason')
        for p in ('team_plays','team_market_opportunity','individual_market_share','player_market_opportunity','conversion'):
            v=[r.get(f'{p}_{q}','') for q in ('low','base','high')]
            if any(v) and not all(v): raise ValueError(f'partial range {p}')
            if all(v):
                a,b,c=map(float,v)
                if not all(math.isfinite(n) for n in (a,b,c)) or not 0<=a<=b<=c or (p=='individual_market_share' and c>1): raise ValueError(f'invalid range {p}')
        if any(r.get(f'individual_market_share_{z}') for z in ('low','base','high')) and not r.get('share_denominator'): raise ValueError('share denominator missing')
        if any(r.get(f'conversion_{z}') for z in ('low','base','high')) and not r.get('conversion_unit'): raise ValueError('conversion unit missing')
        key=tuple(r[k] for k in ('event_id','player_identity_key','market','scenario_id'))
        if key in heads and r.get('supersedes_id')!=heads[key]: raise ValueError('revision must extend latest record')
        if r.get('supersedes_id'):
            parent=seen.get(r['supersedes_id'])
            if parent is None: raise ValueError('supersedes missing or later')
            if int(r['version'])!=int(parent['version'])+1 or dt(parent['evidence_cutoff_utc'])>cutoff: raise ValueError('bad revision')
            if any(r[k]!=parent[k] for k in ('event_id','player_identity_key','market','scenario_id')): raise ValueError('revision key changed')
        elif int(r['version'])!=1: raise ValueError('initial version must be 1')
        seen[r['observation_id']]=r;heads[key]=r['observation_id']
    return len(seen)
def selftest():
    # Synthetic protocol-only assertions: not NFL predictions or observations.
    r=dict.fromkeys(PREGAME,'');r.update(observation_id='TEST1',version='1',event_id='TEST',
        verified_kickoff_utc='2026-12-25T01:00:00+00:00',kickoff_source='TEST schedule',evidence_cutoff_utc='2026-12-24T20:00:00+00:00',
        season='2026',week='16',player_identity_key='TEST',player='TEST',team='AAA',opponent='BBB',market='TEST_MARKET',
        scenario_id='BASE_TEST',scenario_type='BASE',scenario_evidence_state='UNRESOLVED',missing_or_contradictory_evidence='test gap',
        source_refs_and_published_times='TEST reference',source_latest_published_utc='2026-12-24T19:00:00+00:00',
        availability_state='UNVERIFIED',role_state='UNVERIFIED',football_narrative='Synthetic only')
    assert assert_freeze([r])==1
    for changes in [dict(source_latest_published_utc='2026-12-25T01:00:00+00:00'),dict(evidence_cutoff_utc=r['verified_kickoff_utc']),dict(team_plays_low='30'),dict(individual_market_share_low='0.2',individual_market_share_base='0.4',individual_market_share_high='1.1'),dict(missing_or_contradictory_evidence=''),dict(source_refs_and_published_times=''),dict(version='2'),dict(conversion_low='0',conversion_base='1',conversion_high='inf')]:
        try: assert_freeze([r|changes]);raise AssertionError(f'test failed: {changes}')
        except ValueError: pass
    r2=r|dict(observation_id='TEST2',version='2',supersedes_id='TEST1')
    assert assert_freeze([r,r2])==2
    for bad in ([r,r],[r2],[r,r2|dict(market='OTHER')],[r,r|dict(observation_id='TEST3')],[r,r2,r2|dict(observation_id='TEST3')]):
        try: assert_freeze(bad);raise AssertionError('revision test failed')
        except ValueError: pass
    print('15 synthetic protocol assertions passed (1 valid row + 8 invalid + 1 valid revision + 5 invalid)')
def main():
    p=argparse.ArgumentParser();p.add_argument('--repo-root',type=Path,default=Path('.'));p.add_argument('--scratch',action='store_true');p.add_argument('--out',type=Path);p.add_argument('--validate-freeze',type=Path);p.add_argument('--selftest',action='store_true');a=p.parse_args()
    if a.selftest: selftest();return
    if a.validate_freeze:
        b=a.validate_freeze.read_bytes();print(json.dumps(dict(validated_observation_rows=assert_freeze(readcsv(b)),sha256=hashlib.sha256(b).hexdigest(),warning='Structural validation only; source truth and full cohort coverage require human verification'),sort_keys=True));return
    root=a.repo_root;out=a.out or root/AUDIT;out.mkdir(parents=True,exist_ok=True)
    manifest_raw=(root/('wk16_manifest_v10.json' if a.scratch else BASE/'manifest.json')).read_bytes()
    if not a.scratch:
        assert hashlib.sha1(b'blob '+str(len(manifest_raw)).encode()+b'\0'+manifest_raw).hexdigest()==EXPECTED_MANIFEST
    m=json.loads(manifest_raw)
    assert m['source_run_id']=='51207874146' and m['week']=='16' and m['complete'] is False
    sources=[];raw={}
    for name,local in FILES.items():
        meta=m['files'][name]
        b=(root/local).read_bytes() if a.scratch else gzip.decompress((root/BASE/meta['archived_as']).read_bytes())
        assert hashlib.sha256(b).hexdigest()==meta['sha256_raw'],name
        raw[name]=b
        sources.append(dict(source_file=name,archived_path=str(BASE/meta['archived_as']),source_run_id=m['source_run_id'],source_git_sha=m['source_git_sha'],raw_sha256=meta['sha256_raw'],raw_bytes=len(b),status=SOURCE_STATUS[name]))
    for name in m['required_missing']:
        sources.append(dict(source_file=name,archived_path='',source_run_id=m['source_run_id'],source_git_sha=m['source_git_sha'],raw_sha256='',raw_bytes='',status='MISSING_REQUIRED_REPLAY_ARTIFACT'))
    write(out/(STEM+'source_coverage_v10.csv'),list(sources[0]),sources)
    form=readcsv(raw['data/player_form_consensus.csv']);schedule=[r for r in readcsv(raw['data/team_week_map.csv']) if (r['season'],r['week'])==('2026','16')]
    weather=readcsv(raw['data/weather_week.csv']);qb=readcsv(raw['data/qb_promoted_team_context.csv'])
    inj=json.loads(raw['data/injuries_source_status.json']);assert inj['state']=='no_official_report' and not readcsv(raw['data/injuries.csv'])
    assert len(form)==573 and len(schedule)==32 and len(weather)==16 and len(qb)==32
    team={r['team']:r for r in schedule};wx={r['game_id']:r for r in weather};q={r['team']:r for r in qb}
    assert len(team)==len(q)==32 and len(wx)==16 and all(team[r['opponent']]['opponent']==r['team'] for r in schedule)
    assert all((r['season'],r['week'])==('2026','16') and r['opponent']==team[r['team']]['opponent'] for r in form)
    assert len({r['player_identity_key'] for r in form})==573
    players=[]
    for r in sorted(form,key=lambda v:(v['team'],v['player_identity_key'])):
        s=team[r['team']]
        fields='player_identity_key player team opponent position role depth_role current_games tgt_share_current rush_share_current rush_share_last3 rb_carry_recency_status identity_confidence identity_resolution'.split()
        rec={k:r[k] for k in fields};rec['game_id']=s['game_id'];rec['role_label_agreement']='MATCH' if r['role']==r['depth_role'] else 'DIFFERENT_LABELS_RECONCILE';rec['availability_state']='NO_OFFICIAL_REPORT_UNVERIFIED';rec['history_state']='NO_CURRENT_GAMES' if float(r['current_games'])==0 else 'RAW_FORM_NOT_GAME_STATE_CERTIFIED';rec['readiness']='INTAKE_ONLY'
        players.append(rec)
    write(out/(STEM+'player_universe_intake_v10.csv'),list(players[0]),players)
    games=[]
    for gid in sorted(wx):
        r=wx[gid];s=[v for v in schedule if v['game_id']==gid];assert len(s)==2
        assert {v['team'] for v in s}=={r['home_team'],r['away_team']}
        t=dt(s[0]['kickoff_utc']);assert all(dt(v['kickoff_utc'])==t for v in s) and dt(r['kickoff_utc'])==t
        games.append(dict(game_id=gid,away_team=r['away_team'],home_team=r['home_team'],archived_kickoff_utc=s[0]['kickoff_utc'],weather_kickoff_utc=r['kickoff_utc'],kickoff_status='MIDNIGHT_UTC_UNVERIFIED' if t.hour==t.minute==0 else 'UNVERIFIED',player_rows=sum(v['game_id']==gid for v in players),forecast_ok=r['forecast_ok'],indoor=r['indoor'],historical_qb_context_latest_week_away=q[r['away_team']]['qb_context_latest_week'],historical_qb_context_latest_week_home=q[r['home_team']]['qb_context_latest_week'],availability='NO_OFFICIAL_REPORT',readiness='INTAKE_ONLY'))
    write(out/(STEM+'game_intake_v10.csv'),list(games[0]),games)
    write(out/(STEM+'scenario_pregame_template_v10.csv'),PREGAME,[])
    write(out/(STEM+'scenario_postgame_template_v10.csv'),POSTGAME,[])
    selftest()
    print(len(players),'players',len(games),'games',Counter(r['role_label_agreement'] for r in players),Counter(r['history_state'] for r in players))
if __name__=='__main__':main()
