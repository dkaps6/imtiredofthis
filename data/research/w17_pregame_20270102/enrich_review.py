import pandas as pd,numpy as np, re, unicodedata
from pathlib import Path
p=Path('w17intake'); r=lambda x:pd.read_csv(x,low_memory=False)
D=r(p/'named_recent_history_first_pass.csv'); P=r(p/'named_profile_first_pass.csv'); I=r(p/'named_intake_audit.csv')
G=r('v88/out/team_game_sequence_gates.csv'); H=r('v83/out/full_official_field.csv'); O=r('v80/out/official_reconciliation.csv'); E=r('v88/out/source_event_receipts.csv'); S=r('v88/out/team_segments.csv'); L=r('v88/out/named_segment_ledger.csv')
def norm(x):return re.sub('[^a-z0-9]','',unicodedata.normalize('NFKD',str(x)).lower())
def suf(x):return norm(re.sub(r'\s+(Jr\.?|Sr\.?|II|III|IV|V)$','',str(x),flags=re.I))
O['n']=O.player.map(suf)
for col in ['verified_snap_source','official_stat_sources','pass_pair_detail','pass_pair_total_mismatch']:D[col]=''
for j,row in D.iterrows():
 h=H[H.week.eq(row.week)&H.team.eq(row.team)&H.player_key.eq(row.history_player_key)&H.identity_gate.eq('JERSEY_SHORT_CORROBORATED')&H.official_snap_gate.eq('OFFENSE_FIRST_GROUP_DENOMINATOR')]
 if len(h)==1 and pd.notna(h.official_snaps.iloc[0]) and pd.notna(h.official_team_snaps.iloc[0]):
  if pd.isna(row.snap_count):
   D.loc[j,'snap_count']=h.official_snaps.iloc[0];D.loc[j,'snap_pct']=round(100*h.official_snaps.iloc[0]/h.official_team_snaps.iloc[0]);D.loc[j,'verified_snap_source']='V83_OFFICIAL_SNAP_DENOMINATOR'
  else:D.loc[j,'verified_snap_source']='V88_GAME_CONTEXT'
 elif pd.notna(row.snap_count):D.loc[j,'verified_snap_source']='V88_GAME_CONTEXT'
 notes=[]
 for k in ['rush','target','pass']:
  c=O[O.week.eq(row.week)&O.team.eq(row.team)&O.n.eq(suf(row.player))&O.kind.eq(k)]
  if len(c)==1:
   if pd.isna(row[k+'_opportunities']):
    D.loc[j,k+'_opportunities']=c.official_count.iloc[0];D.loc[j,k+'_yards']=c.official_yards.iloc[0];notes.append(k+':V80_OFFICIAL_BOX_ONLY_DELTA_'+str(c.delta.iloc[0]))
   elif row[k+'_opportunities']!=c.official_count.iloc[0] or pd.notna(row[k+'_yards']) and row[k+'_yards']!=c.official_yards.iloc[0]:
    notes.append(k+':SOURCE_CONFLICT_NO_OVERRIDE')
   else:notes.append(k+':V80_CORROBORATED')
  elif pd.notna(row[k+'_opportunities']):notes.append(k+':V86_V87_OR_V88')
 D.loc[j,'official_stat_sources']='|'.join(notes)
 pair=E[E.week.eq(row.week)&E.team.eq(row.team)&E.target_key.eq(row.history_player_key)&E.kind.eq('pass')]
 if len(pair):
  D.loc[j,'pass_pair_detail']='|'.join(f'{q}:{len(d)}' for q,d in pair.groupby('actor_key',dropna=False))
  if pd.notna(D.loc[j,'target_opportunities']) and len(pair)!=D.loc[j,'target_opportunities']:D.loc[j,'pass_pair_total_mismatch']='YES'
# Historical player-level state share and comparable recent opponents: explicitly conditional on exact gamebook score sequence.
S2=S[['week','game','team','state','segment_id','team_target_pool','team_other_rush_pool','nonspike_pass_attempts']].copy()
P['prior_opponent_observations']=''; P['recent_qb_target_observations']=''; P['history_missing_state_semantics']='No segment value means unverified, NOT zero.'
for j,i in P.iterrows():
 if pd.isna(i.history_player_key) or pd.isna(i.team):continue
 team=i.team; opp=i.game.split('@')[1 if i.game.startswith(team+'@') else 0]
 g=G[G.team.eq(team)&G.game.map(lambda x:set(str(x).split('-'))=={team,opp})]
 x=L[L.player_key.eq(i.history_player_key)&L.week.isin(g.week)&L.team.eq(team)]
 obs=[]
 for (w,market,state),z in x.groupby(['week','market','state']):
  if z.pool.sum()>0:obs.append(f'W{w} {market}:{state} {int(z["count"].sum())}/{int(z.pool.sum())}')
 P.loc[j,'prior_opponent_observations']='; '.join(obs)
 d=D[D.game.eq(i.game)&D.player.eq(i.player)]
 P.loc[j,'recent_qb_target_observations']='; '.join(f'W{int(z.week)} {z.pass_pair_detail}' for z in d.itertuples() if z.pass_pair_detail and z.pass_pair_total_mismatch!='YES')
D.to_csv(p/'named_recent_history_enriched.csv',index=False);P.to_csv(p/'named_profile_enriched.csv',index=False)
print('enriched snaps',D.snap_count.notna().sum(),'vs',r(p/'named_recent_history_first_pass.csv').snap_count.notna().sum())
print('box rows filled',D.official_stat_sources.str.contains('BOX_ONLY').sum(),'source conflicts',D.official_stat_sources.str.contains('CONFLICT').sum())
print('same opponent',P.prior_opponent_observations.ne('').sum(),'QB pairs',P.recent_qb_target_observations.ne('').sum())
print('all historically missing, no stats in recent windows:')
print(D.groupby(['game','player'])[['snap_count','target_opportunities','rush_opportunities','pass_opportunities']].count().sum(axis=1).loc[lambda z:z==0].to_string())
