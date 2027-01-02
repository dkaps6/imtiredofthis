"""Prospective W17 evidence overlay; no forecast probability, scoring/ranking, or changed PRISM."""
from pathlib import Path
import pandas as pd, numpy as np
root=Path(__file__).resolve().parent.parent
p=root/'w17intake'
def read(x):return pd.read_csv(root/x,low_memory=False)
q=read('w17intake/named_review_completed.csv')
m=read('w17intake/market_reconciliation.csv')
h=read('w17intake/named_recent_history_enriched.csv')
early=read('v87/out/identity_roster.csv')
late=read('v83/out/full_official_field.csv')
e=early[early.identity_gate.eq('JERSEY_SHORT_CORROBORATED')].rename(columns={'identity_key':'player_key','offense_snap_count':'snaps','offense_snap_denominator':'team_snaps','canonical_short':'official_short'})
l=late[late.identity_gate.eq('JERSEY_SHORT_CORROBORATED')&late.official_snap_gate.eq('OFFENSE_FIRST_GROUP_DENOMINATOR')].rename(columns={'official_snaps':'snaps','official_team_snaps':'team_snaps'})
l['official_short']=l.player_key.str.split(':').str[-1]
idcols=['week','game','team','player_key','official_short','snaps','team_snaps']
ids=pd.concat([e[idcols],l[idcols]],ignore_index=True).drop_duplicates()
# Only one identity for an official short within a team/game. Never infer alias.
k=['week','game','team','official_short']; ids=ids[~ids.duplicated(k,keep=False)]
p0=read('v87/out/official_counts_internal.csv'); p1=read('v80/out/official_reconciliation.csv')
op=pd.concat([p0,p1],ignore_index=True)
pas=op[op.kind.eq('pass')].merge(ids,on=k,how='left',validate='many_to_one')
# Official passing stats are box totals only; delta !=0 blocks event sequence, not official box.
assert not pas.dropna(subset=['player_key']).duplicated(['week','team','player_key']).any()
for x in ['v87','v86']:
 pass
ob=pd.concat([read('v87/out/official_conversion_reference.csv'),read('v86/out/official_conversion_reference.csv')],ignore_index=True)
gates=pd.concat([read('v87/out/named_conversion_gate.csv'),read('v86/out/named_conversion_gate.csv')],ignore_index=True)
assert not ob.duplicated(['week','team','player_key','market']).any()
ob=ob.merge(gates[['week','team','player_key','market','gate']],on=['week','team','player_key','market'],validate='one_to_one')
ctx=read('v88/out/named_game_context.csv')
seg=read('v88/out/named_segment_ledger.csv')
teamseg=read('v88/out/team_segments.csv')
earning=read('v84/out/full_named_earning_field.csv')
earning=earning[earning.source_gate.eq('QUALIFIED_SOURCE_ACCESS_AND_OFFICIAL_TARGETS')]
state=read('v85/out/full_historical_identity_state.csv')
# Current QB1 alternatives are explicitly conditional, not official inactives.
qb={}
for row in q[q.position.eq('QB')].itertuples():
 if pd.notna(row.history_player_key):qb[row.team]=row.history_player_key
qb['NYJ']='UNRESOLVED_GENO_OR_KLUBNIK'; qb['PIT']='UNLINKED_ALLAR';qb['PHI']='UNRESOLVED_MCKEE_OR_PAYTON';qb['NE']='QUESTIONABLE_DEVITO';qb['NYG']='NYG:19:J.Winston'
# Team passing attempts identify same/other/mixed actual passer, not recipient assignment.
qb_hist={}
for (w,t),d in pas.groupby(['week','team']):
 d=d[d.official_count.gt(0)]
 if len(d)==1 and pd.notna(d.player_key.iloc[0]):qb_hist[w,t]=(d.player_key.iloc[0],int(d.official_count.iloc[0]),int(d.official_count.sum()))
 elif len(d)>1:
  z=d.sort_values('official_count',ascending=False).iloc[0]
  qb_hist[w,t]=('MIXED:'+str(z.player_key),int(z.official_count),int(d.official_count.sum()))
def v(d,col):return d[col].iloc[0] if len(d)==1 else np.nan
records=[]
for r in q.drop_duplicates('case_id').itertuples():
 key=r.history_player_key
 if pd.isna(key):continue
 opp=r.game.split('@')[1 if r.game.startswith(r.team+'@') else 0]
 for w in range(1,17):
  o=ob[ob.week.eq(w)&ob.player_key.eq(key)&ob.team.eq(r.team)]
  a=pas[pas.week.eq(w)&pas.player_key.eq(key)&pas.team.eq(r.team)]
  j=ids[ids.week.eq(w)&ids.player_key.eq(key)&ids.team.eq(r.team)]
  c=ctx[ctx.week.eq(w)&ctx.player_key.eq(key)&ctx.team.eq(r.team)]
  s=state[state.week.eq(w)&state.player_key.eq(key)&state.team.eq(r.team)]
  route=earning[earning.week.eq(w)&earning.player_key.eq(key)&earning.team.eq(r.team)]
  native=route[route.source.eq('ROTOWIRE_ROUTES')]
  pff=route[route.source.eq('PFF_RECEIVING')]
  if len(o)+len(a)+len(j)+len(c)+len(s)+len(route)==0:continue
  ru=o[o.market.eq('rush')];ta=o[o.market.eq('target')]
  # Explicitly retain missing markets. Official conversion reference may omit zero-opportunity records.
  g=next((str(x) for x in [v(j,'game'),v(o.iloc[:1],'game'),v(a,'game'),v(c,'game')] if pd.notna(x)), '')
  current_opp=opp in g.split('-')
  keys=qb_hist.get((w,r.team),('UNKNOWN',np.nan,np.nan))
  snap=v(j,'snaps')
  if pd.isna(snap):snap=v(c,'postgame_offense_snaps')
  snaptotal=v(j,'team_snaps')
  shares=seg[seg.week.eq(w)&seg.team.eq(r.team)&seg.player_key.eq(key)]
  pooled=teamseg[teamseg.week.eq(w)&teamseg.team.eq(r.team)]
  paths='|'.join(pooled.state.astype(str)) if len(pooled) else ''
  opportunities={}
  for market in ['rush','target','pass']:
   for st in ['within8','lead8plus','trail8plus']:
    z=shares[shares.market.eq(market)&shares.state.eq(st)]
    opportunities[f'{market}_{st}']=f'{int(z["count"].sum())}/{int(z.pool.sum())}' if len(z) and z.pool.sum()>0 else ''
  records.append(dict(case_id=r.case_id,game=r.game,player=r.player,team=r.team,player_key=key,week=w,historical_game=g,same_opponent=current_opp,official_snaps=snap,official_team_snaps=snaptotal,prior_status=v(s,'actual_state'),archived_pregame_role=v(c,'archived_pregame_role'),actual_single_or_mixed_qb=keys[0],actual_lead_attempts=keys[1],actual_total_attempts=keys[2],current_qb_context=qb.get(r.team,'UNKNOWN'),same_single_qb=keys[0]==qb.get(r.team,'UNKNOWN') and keys[0]!='UNKNOWN',rush_att=v(ru,'official_count'),rush_yds=v(ru,'official_yards'),targets=v(ta,'official_count'),rec_yds=v(ta,'official_yards'),receptions=v(ta,'official_catches'),pass_att=v(a,'official_count'),pass_yds=v(a,'official_yards'),rush_event_gate=v(ru,'gate'),target_event_gate=v(ta,'gate'),qualified_native_routes=v(native,'access'),native_source_snaps=v(native,'source_snaps'),qualified_native_target_earning=v(native,'target_earning'),qualified_pff_access=v(pff,'access'),source_snap=v(c,'source'),official_box_source=v(o.iloc[:1],'source'),route_source=v(native,'source_url'),observed_team_state_path=paths,**opportunities))
d=pd.DataFrame(records)
d['rush_rec_yds']=d.rush_yds+d.rec_yds # both explicit; never assume missing=0
# Filter box outcomes known confirmed inactive if contradictory; do not put inactive games in hit denominator.
d['box_eligibility']=np.where(d.prior_status.eq('CONFIRMED_NOT_ACTIVE'),'CONFLICT_OR_INACTIVE_EXCLUDE','EXPLICIT_RECORDED_BOX_FIELD_ONLY')
d.to_csv(p/'named_season_threshold_receipts.csv',index=False)
d0=d[~d.prior_status.eq('CONFIRMED_NOT_ACTIVE')]
marketmap={'player_rush_yds':'rush_yds','player_reception_yds':'rec_yds','player_receptions':'receptions','player_pass_yds':'pass_yds','player_rush_reception_yds':'rush_rec_yds'}
lookup=q.drop_duplicates('case_id').set_index('case_id')
def evidence(z,line,side):
 vals=z['value']
 if not len(vals):return (0,0,0,0,'')
 hits=int((vals>line).sum() if side=='OVER' else (vals<line).sum())
 pushes=int((vals==line).sum())
 return len(vals),hits,len(vals)-hits-pushes,pushes,'|'.join(f'W{int(w)}:{val:g}' for w,val in zip(z.week,vals))
result=[]
for row in m.itertuples():
 pr=lookup.loc[row.case_id]; field=marketmap[row.base_market]
 zz=d0[d0.case_id.eq(row.case_id)].copy()
 z=zz[zz[field].notna()].copy();z['value']=z[field]
 # All cases in actual snapshot, regardless of model or initial candidate strength.
 sides=[('OVER',row.over_odds),('UNDER',row.under_odds)] if row.line_kind=='MAIN' else [(row.side,row.price_american)]
 for side,price in sides:
  allc=evidence(z,row.line,side);recent=evidence(z[z.week.ge(12)],row.line,side);opp=evidence(z[z.same_opponent],row.line,side);sameqb=evidence(z[z.same_single_qb],row.line,side)
  req='PENDING_NAMED_MECHANISM_AND_LINE_REVIEW'
  if 'QUARANTINE' in row.review_status:req='HOLD_ID_OR_MODEL_QUARANTINE'
  if row.base_market=='player_rush_yds' and pr.position=='QB':req='EXCLUDED_QB_RUSH_STANDING_RULE'
  result.append(dict(game=row.game,player=row.player,case_id=row.case_id,line_kind=row.line_kind,market=row.base_market,line=row.line,side=side,price_american=price,break_even=abs(price)/(abs(price)+100) if price<0 else 100/(100+price),prism_baseline=row.prism_baseline,scope=row.baseline_status,season_n=allc[0],season_met=allc[1],season_missed=allc[2],season_push=allc[3],recent_n=recent[0],recent_met=recent[1],recent_missed=recent[2],recent_push=recent[3],recent_values=recent[4],same_opp_n=opp[0],same_opp_met=opp[1],same_qb_n=sameqb[0],same_qb_met=sameqb[1],line_review=req,not_probability='OBSERVED_RECORDED_GAMES_ONLY_NOT_PREDICTIVE'))
out=pd.DataFrame(result)
assert len(out)==3733
assert not out.duplicated(['game','player','line_kind','market','line','side']).any()
out.to_csv(p/'exact_line_evidence.csv',index=False)
print('season player-game receipts',len(d),'cases',d.case_id.nunique(),'qualified native routes',int(d.qualified_native_routes.notna().sum()),'PFF',int(d.qualified_pff_access.notna().sum()))
print('exact line sides',len(out),'any explicit outcome',sum(out.season_n.gt(0)),'recent explicit outcome',sum(out.recent_n.gt(0)))
print(out.groupby('line_review').size().to_string())
print('complete cases with actual outcome',out[out.season_n.gt(0)].case_id.nunique())
print('same qb',sum(out.same_qb_n.gt(0)),'opponent',sum(out.same_opp_n.gt(0)))
print('season source counts/rush_rec',d[['rush_yds','rec_yds','receptions','pass_yds','rush_rec_yds']].count().to_dict())
print('two sided exact duplicates',out.duplicated(['game','player','line_kind','market','line','side']).sum())
