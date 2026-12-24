"""PRISM V8 research-only reproducible numerical downstream audit.

Given committed V8 pregame candidate joins and official-stat extraction, reproduce
descriptive profile, opportunity sequence, exact-rung, paired decomposition, source
form history and four-record sanity check. This does NOT recreate the upstream PDF
transcription, promise pregame provenance, rank lines or change production rules.
Run from repository root: python scripts/research/prism_week13_opportunity_v8.py
  --out /tmp/prism_v8_replay
Optional --form-dir points to verified wk10..13_form_v4.csv extracted copies.
"""
import argparse,csv,re,statistics as stats,math,gzip
from collections import defaultdict
from pathlib import Path
ap=argparse.ArgumentParser()
ap.add_argument('--repo',type=Path,default=Path('.'))
ap.add_argument('--input-dir',type=Path)
ap.add_argument('--form-dir',type=Path)
ap.add_argument('--out',type=Path,required=True)
args=ap.parse_args()
OUT=args.out;OUT.mkdir(parents=True,exist_ok=True)
base=args.input_dir or args.repo/'data/research/ranking_audit'
def read(p):
 with open(p,newline='') as f:return list(csv.DictReader(f))
def key(r):return r['player'],r['team'],r['market']
def write(n,rs):
 with open(OUT/n,'w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rs[0]),lineterminator='\n');w.writeheader();w.writerows(rs)
lines=read(base/'2026_wk13_eligible_pregame_source_join_v8.csv')
facts=read(base/'2026_wk12_wk13_opportunity_facts_v8.csv')
for f in facts:
 for k in ('week','actual','volume','team_volume','snaps','snap_pct'):
  f[k]=int(f[k]) if f[k] else None
fmap={(r['week'],*key(r)):r for r in facts};assert len(fmap)==116
gmap=defaultdict(list)
for r in lines:gmap[key(r)].append(r)
groups=[]
for k,rs in gmap.items():
 assert len({(r['last5'],r['volume5'],r['model_proj'],r['main_line'],r['opponent'],r['actual']) for r in rs})==1,k
 r=rs[0];groups.append(dict(player=r['player'],team=r['team'],market=r['market'],opponent=r['opponent'],last5=r['last5'],volume5=r['volume5'],model=r['model_proj'],main=r['main_line'],actual=r['actual'],selected=sum(x['selected_exact']=='true' for x in rs)))
assert len(groups)==58 and len(lines)==197
# All 58 player-market groups; 197 source rows including one cross-type duplicate.
def n(x):return float(x)
def kline(r):return (r['event_id'],r['player'],r['team'],r['market'],r['side'],float(r['threshold']),float(r['price']))
dedup={kline(r):r for r in lines};assert len(dedup)==196
bykey=defaultdict(list)
for r in dedup.values():bykey[key(r)].append(r)
def mean(a):return stats.mean(a) if a else None
def roundv(a):return round(a,6) if a is not None else None
def seq(g):
 return [int(x) for x in g['volume5'].split()[1:]], [int(x) for x in g['last5'].split('  (')[0].split()]
profiles=[];series=[];rungs=[];pairs=[]
for g in groups:
 p,t,m=key(g); a,b=fmap[12,p,t,m],fmap[13,p,t,m];v,y=seq(g); v0=mean(v); y0=mean(y); e0=sum(y)/sum(v) if sum(v) else None; e1=b['actual']/b['volume'] if b['volume'] else None
 hist_eff=[yy/vv for vv,yy in zip(v,y) if vv>0]
 # Symmetric midpoint arithmetic, not forecast or causal attribution.
 delta_v=(b['volume']-v0)*(e0+e1)/2 if e0 is not None and e1 is not None else None
 delta_e=(e1-e0)*(v0+b['volume'])/2 if e0 is not None and e1 is not None else None
 if delta_v is not None:assert abs(delta_v+delta_e-(b['actual']-y0))<1e-7
 grp=bykey[key(g)];sel=[r for r in grp if r['selected_exact']=='true'];cohort='SELECTED_GROUP' if sel else 'UNUSED_GROUP'
 pf=dict(player=p,team=t,market=m,opponent=g['opponent'],group=cohort,eligible_exact_lines=len(grp),selected_exact_lines=len(sel),all_eligible_hit_rate=roundv(mean([r['result']=='WIN' for r in grp])),selected_hit_rate=roundv(mean([r['result']=='WIN' for r in sel])),prior_sequence=g['last5'],prior_volume_sequence=g['volume5'],latest_record_week=int(re.search(r'-(\d+)\)$',g['last5']).group(1)),prior_mean_volume=v0,prior_min_volume=min(v),prior_max_volume=max(v),prior_volume_cv=roundv(stats.pstdev(v)/v0 if v0 else None),prior_mean_result=y0,prior_min_result=min(y),prior_max_result=max(y),prior_pooled_result_per_opportunity=roundv(e0),prior_min_nonzero_volume_conversion=roundv(min(hist_eff) if hist_eff else None),actual_w13=b['actual'],volume_w13=b['volume'],team_volume_w13=b['team_volume'],snap_pct_w13=b['snap_pct'],actual_conversion_w13=roundv(e1),actual_volume_below_prior_min=b['volume']<min(v),actual_volume_below_prior_mean=b['volume']<v0,actual_conversion_below_prior_min=e1<min(hist_eff) if e1 is not None and hist_eff else None,actual_result_below_prior_min=b['actual']<min(y),actual_minus_prior_mean=roundv(b['actual']-y0),descriptive_volume_component=roundv(delta_v),descriptive_conversion_component=roundv(delta_e),model_proj_w13=g['model'],main_line_w13=g['main'],prior_scope_warning='W12 played zero omitted from archived stats-row history; do not treat as most recent played games' if p=='Darnell Washington' else 'Archived player-stats records, not certified complete played-game sequence; exact individual week labels absent except latest record',source_w13=b['source'])
 profiles.append(pf)
 for i,(vv,yy) in enumerate(zip(v,y),1):series.append(dict(player=p,team=t,market=m,group=cohort,record_order_old_to_new=i,archive_week_range=re.search(r'\(wks (.+)\)',g['last5']).group(1),week=pf['latest_record_week'] if i==5 else '',volume=vv,result=yy,result_per_opportunity=roundv(yy/vv if vv else None),source='wk13_2026_sun_candidates_v1.csv'))
 for r in grp:
  th=float(r['threshold']); rawhit=sum(yy>th for yy in y)
  # Sensitivity only: replace oldest archived record with confirmed W12 zero for Darnell; not claiming no other omitted games.
  sens=sum(yy>th for yy in y[1:]+[0]) if p=='Darnell Washington' else None
  rungs.append(dict(player=p,team=t,market=m,event_id=r['event_id'],group=cohort,selected_exact=r['selected_exact'],threshold=th,price=r['price'],line_type=r['line_type'],prior_raw_5_hits=rawhit,archived_own_last5=r['own_last5'],archived_own_n=r['own_n'],archived_own_rate=r['own_rate'],archived_ctx_record=r['ctx_record'],sensitivity_raw5_hits_with_verified_w12_zero=sens,actual=b['actual'],result=r['result'],prior_min_volume=min(v),prior_mean_volume=v0,w13_volume=b['volume'],volume_below_prior_min=b['volume']<min(v),model_proj=r['model_proj'],main_line=r['main_line'],model_minus_threshold=roundv(float(r['model_proj'])-th),source_row=r['source_row']))
 av,bv=a['volume'],b['volume']; ae=a['actual']/av if av else None;be=b['actual']/bv if bv else None
 # Three factors in Shapley average over all six orders to remove arbitrary decomposition order.
 import itertools
 terms=None
 if ae is not None and be is not None and a['team_volume'] and b['team_volume']:
  A=[a['team_volume'],av/a['team_volume'],ae]; B=[b['team_volume'],bv/b['team_volume'],be];terms=[0,0,0]
  for order in itertools.permutations(range(3)):
   z=A.copy()
   for j in order:
    orig=math.prod(z);z[j]=B[j];terms[j]+=(math.prod(z)-orig)/6
  assert abs(sum(terms)-(b['actual']-a['actual']))<1e-7
 pairs.append(dict(player=p,team=t,market=m,group=cohort,w12_team_volume=a['team_volume'],w13_team_volume=b['team_volume'],w12_volume=av,w13_volume=bv,w12_share=roundv(av/a['team_volume'] if a['team_volume'] else None),w13_share=roundv(bv/b['team_volume'] if b['team_volume'] else None),w12_conversion=roundv(ae),w13_conversion=roundv(be),w12_snap_pct=a['snap_pct'],w13_snap_pct=b['snap_pct'],w12_actual=a['actual'],w13_actual=b['actual'],actual_change=b['actual']-a['actual'],team_volume_component=roundv(terms[0]) if terms else None,individual_share_component=roundv(terms[1]) if terms else None,conversion_component=roundv(terms[2]) if terms else None,interpretation='DESCRIPTIVE_NOT_CAUSAL' if terms else 'WITHHELD_ZERO_OPPORTUNITY_OR_MISSING_DENOMINATOR'))
write('2026_wk13_named_opportunity_profiles_v8.csv',profiles)
write('2026_wk13_prior_opportunity_sequence_v8.csv',series)
write('2026_wk13_exact_line_opportunity_join_v8.csv',rungs)
write('2026_wk12_wk13_opportunity_decomposition_v8.csv',pairs)
# Use previously verified source-form scope. These are cumulative metrics, never label them per-game shares.
import hashlib
meta={10:('43891730307','3137c280e6c8d9f7ec5c4efee134040e5219baee4d4a2d1f039e87e564bc6e3e'),11:('45024058278','b414244d30c6de62686b8edfd376c9ab778a9a577402f93c75f3a8b1930ac718'),12:('46266674189','b6d4c33edc84f6dd1fb8fd31c0efcb03a1b25c47261fd9429c66492bdb58a2c9'),13:('47587456987','d6fe727b9c6905f4dc5206bc3746af2a805724ad11282dce667dcde419b21bcc')}
chron=[]
fields=['player_identity_key','identity_confidence','position','role','depth_role','current_games','tgt_share_current','rush_share_current','rush_share_last3','route_rate_current','ypt_current','ypc_current','ypa_current','receptions_per_target_current','prior_team_changed']
for w,(run,sha) in meta.items():
 path=(args.form_dir / f'wk{w}_form_v4.csv') if args.form_dir else (args.repo / f'data/market_track_record/replay_inputs/2026_wk{w:02d}/player_form_consensus.csv.gz');data=path.read_bytes() if args.form_dir else gzip.decompress(path.read_bytes());assert hashlib.sha256(data).hexdigest()==sha
 src=list(csv.DictReader(data.decode('utf-8-sig').splitlines()));lookup={(r['player'],r['team']):r for r in src};assert len(lookup)==len(src)
 scope={r['team'] for r in src}
 for g in groups:
  p,t,m=key(g);r=lookup.get((p,t))
  chron.append(dict(week=w,player=p,team=t,market=m,form_run=run,form_sha256=sha,form_scope_players=len(src),form_scope_teams=len(scope),source_state='MATCHED_SCOPE' if r else ('TEAM_NOT_CAPTURED' if t not in scope else 'PLAYER_NOT_CAPTURED'),**{f:r.get(f,'') if r else '' for f in fields}))
write('2026_wk10_wk13_cohort_form_chronology_v8.csv',chron)
# Summary by group and market, no new rule.
for cohort in ('SELECTED_GROUP','UNUSED_GROUP'):
 a=[r for r in profiles if r['group']==cohort];print(cohort,len(a), 'volume below min',sum(r['actual_volume_below_prior_min'] for r in a),'below mean',sum(r['actual_volume_below_prior_mean'] for r in a),'conv below min',sum(r['actual_conversion_below_prior_min'] is True for r in a),'conv unknown',sum(r['actual_conversion_below_prior_min'] is None for r in a),'actual below prior min',sum(r['actual_result_below_prior_min'] for r in a),'mean volume CV',mean([r['prior_volume_cv'] for r in a]))
 for m in ('rec_yards','rush_yards','pass_yards','receptions'):
  z=[r for r in a if r['market']==m];print(' ',m,len(z),sum(r['actual_volume_below_prior_min'] for r in z),sum(r['actual_conversion_below_prior_min'] is True for r in z),sum(r['actual_result_below_prior_min'] for r in z))
print('form coverage',[(w,sum(r['source_state']=='MATCHED_SCOPE' for r in chron if r['week']==w)) for w in meta])
print('decomposition complete',sum(r['team_volume_component'] is not None for r in pairs))
# Historical paired sanity check: W12 last archived record (verified) against preceding four;
# W13 against the four most recent archived records. Same horizon, chosen cohort defined at W13.
# Darnell W12 absent in archive is excluded from paired comparison, not treated as nonparticipant.
control=[]
for g in groups:
 if not g['last5'].endswith('-12)'):continue
 p,t,m=key(g);v,y=seq(g);a,b=fmap[12,p,t,m],fmap[13,p,t,m]
 assert (a['volume'],a['actual'])==(v[-1],y[-1])
 for w,act,vprev,yprev in [(12,a,v[:4],y[:4]),(13,b,v[1:],y[1:])]:
  ev=[yy/vv for vv,yy in zip(vprev,yprev) if vv]
  e=act['actual']/act['volume'] if act['volume'] else None
  control.append(dict(week=w,player=p,team=t,market=m,group='SELECTED_GROUP' if g['selected'] else 'UNUSED_GROUP',prior_four_volume=' '.join(map(str,vprev)),prior_four_output=' '.join(map(str,yprev)),actual_volume=act['volume'],actual_output=act['actual'],volume_below_prior_four_min=act['volume']<min(vprev),output_below_prior_four_min=act['actual']<min(yprev),conversion_below_prior_four_min=e<min(ev) if e is not None and ev else None,source=act['source']))
write('2026_wk12_wk13_four_record_floor_sanity_v8.csv',control)
for w in (12,13):
 for g in ('SELECTED_GROUP','UNUSED_GROUP'):
  z=[r for r in control if r['week']==w and r['group']==g];print('CONTROL',w,g,len(z),sum(r['volume_below_prior_four_min'] for r in z),sum(r['output_below_prior_four_min'] for r in z),sum(r['conversion_below_prior_four_min'] is True for r in z))
  a=[r for r in z if r['market']=='rush_yards'];print(' RUSH',len(a),sum(r['volume_below_prior_four_min'] for r in a),[(r['player'],r['prior_four_volume'],r['actual_volume']) for r in a])
print('zero denom withheld',[(r['player'],r['market'],r['w12_volume'],r['w13_volume']) for r in pairs if r['team_volume_component'] is None])
