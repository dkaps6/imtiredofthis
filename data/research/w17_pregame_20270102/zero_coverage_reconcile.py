"""Restore verified no-opportunity outcomes; missing is never zero without complete named team mass + positive offense participation."""
from pathlib import Path
import pandas as pd, numpy as np
root=Path(__file__).resolve().parent.parent;p=root/'w17intake'
d=pd.read_csv(p/'named_season_threshold_receipts.csv',low_memory=False)
raw=pd.concat([pd.read_csv(root/f'v{x}/out/team_conversion_gate.csv') for x in [86,87]],ignore_index=True)
g=raw[raw.all_named_conversion_gate.eq(1)&raw.official_count.eq(raw.original_team_count)&raw.named_rows.eq(raw.exact_named_rows)]
valid=set(zip(g.week,g.team,g.market))
s=pd.read_csv(root/'v85/out/full_historical_identity_state.csv')
assert not s.duplicated(['week','team','player_key']).any()
st=s.set_index(['week','team','player_key'])
d['target_zero_proof']='';d['rush_zero_proof']=''
for j,r in d.iterrows():
 if not pd.notna(r.official_snaps) or r.official_snaps<=0 or r.prior_status=='CONFIRMED_NOT_ACTIVE':continue
 for market,countcol,valuecol,label in [('target','targets','rec_yds','target_zero_proof'),('rush','rush_att','rush_yds','rush_zero_proof')]:
  if pd.notna(r[countcol]):continue
  reason=''
  if (r.week,r.team,market) in valid:reason='EXACT_ALL_NAMED_OFFICIAL_TEAM_MASS_PLUS_POSITIVE_OFFENSE_SNAPS'
  elif (r.week,r.team,r.player_key) in st.index:
   a=st.loc[(r.week,r.team,r.player_key)];sc='exact_current_targets' if market=='target' else 'exact_current_carries'
   if a.actual_state=='POSITIVE_OFFICIAL_OFFENSE_SNAPS' and a[sc]==0:reason='V85_EXACT_NAMED_ZERO_PLUS_POSITIVE_OFFENSE_SNAPS'
  if reason:
   d.loc[j,[countcol,valuecol]]=0
   if market=='target':d.loc[j,'receptions']=0
   d.loc[j,label]=reason
d['rush_rec_yds']=d.rush_yds+d.rec_yds
d.to_csv(p/'named_season_threshold_receipts_reconciled.csv',index=False)
orig=pd.read_csv(p/'exact_line_evidence.csv',low_memory=False);out=orig.copy()
mapping={'player_rush_yds':'rush_yds','player_reception_yds':'rec_yds','player_receptions':'receptions','player_pass_yds':'pass_yds','player_rush_reception_yds':'rush_rec_yds'}
d=d[~d.prior_status.eq('CONFIRMED_NOT_ACTIVE')]
groups={k:z for k,z in d.groupby('case_id')}
# Reconcile each exact line from all explicit box receipts; four lists retained for context.
for (case,market),ss in out.groupby(['case_id','market']):
 if case not in groups:continue
 field=mapping[market];z=groups[case];z=z[z[field].notna()]
 for label,z0 in [('season',z),('recent',z[z.week.ge(12)]),('same_opp',z[z.same_opponent]),('same_qb',z[z.same_single_qb])]:
  a=z0[field].to_numpy(float);lines=ss.line.to_numpy(float);over=ss.side.eq('OVER').to_numpy()
  delta=a[:,None]-lines[None,:]
  wins=np.where(over[None,:],delta>0,delta<0).sum(axis=0)
  pushes=(delta==0).sum(axis=0)
  out.loc[ss.index,label+'_n']=len(a);out.loc[ss.index,label+'_met']=wins
  if label in ('season','recent'):
   out.loc[ss.index,label+'_missed']=len(a)-wins-pushes;out.loc[ss.index,label+'_push']=pushes
  if label=='recent':out.loc[ss.index,'recent_values']='|'.join(f'W{int(w)}:{v:g}' for w,v in zip(z0.week,a))
out['not_probability']='OBSERVED_EXPLICIT_OUTCOMES_INCL_VERIFIED_ZERO_NOT_PREDICTIVE'
out.to_csv(p/'exact_line_evidence_reconciled.csv',index=False)
print('Restored zeros',sum(d.target_zero_proof.ne('')),sum(d.rush_zero_proof.ne('')))
print('affected line denominators',sum(out.season_n.ne(orig.season_n)),sum(out.recent_n.ne(orig.recent_n)))
print('coverage',len(out),sum(out.season_n.gt(0)),sum(out.recent_n.gt(0)))
print('confirmed zeros/explicit box fields:',d[['rush_yds','rec_yds','receptions','pass_yds','rush_rec_yds']].count().to_dict())
print('combined known',d.rush_rec_yds.notna().sum())
print('changed examples')
print(out[(out.player.isin(['Jack Bech','Courtland Sutton','Braelon Allen','Cade Otton','Caleb Douglas','Pat Bryant','RJ Harvey']))&out.line_kind.eq('MAIN')&out.side.eq('OVER')][['game','player','market','line','price_american','season_n','season_met','recent_n','recent_met','recent_values']].to_string(index=False))
