"""Apply manually authored named market bands/anchors to each exact archived quote.
Not a predictive model; band decisions are analyst judgments, not position cutoffs.
Rows outside support band are weak, not forecasts of a miss.
"""
from pathlib import Path
import pandas as pd
p=Path(__file__).resolve().parent
e=pd.read_csv(p/'exact_line_evidence_reconciled.csv')
n=pd.read_csv(p/'named_review_completed.csv').set_index(['game','player'])
r=pd.read_csv(p/'remaining_manual_grades.psv',sep='|').set_index(['game','player'])
keys={'player_reception_yds':'RY','player_receptions':'REC','player_rush_reception_yds':'COMBO','player_rush_yds':'RU','player_pass_yds':'PA'}
grades={'A+','A','A-','B+','B','B-','C+','C','C-','D+','D','D-','F','HOLD'}
missing=set(); unknown=set(); unused=set()
d=e[~e.game.isin(['NO@ATL','BUF@MIA'])].copy()
for (game,player),row in r.iterrows():
 sub=d[(d.game==game)&(d.player==player)]
 rules={z.split(':')[0]:z.split(':')[1:] for z in row.market_rules.split(';')}
 for k,v in rules.items():
  if k=='ALL' or len(v)==1: continue
  for a in v[2].split(','):
   if not a: continue
   l,g=a.split('=')
   if sub[(sub.market.map(keys)==k)&(sub.line==float(l))&(sub.side=='OVER')].empty:
    unused.add((game,player,k,l,g))
def resolve(x):
 row=r.loc[(x.game,x.player)]
 named=n.loc[(x.game,x.player)]
 rules={z.split(':')[0]:z.split(':')[1:] for z in row.market_rules.split(';')}
 k=keys.get(x.market)
 if k is None: unknown.add(x.market)
 v=rules.get(k,rules.get('ALL'))
 if k=='RU' and named.position=='QB': grade='F'; detail='Standing QB rushing exclusion.'
 elif v is None:
  missing.add((x.game,x.player,x.market)); grade='HOLD'; detail='No manual market decision; needs correction.'
 elif len(v)==1: grade=v[0]; detail='Named market hold/exclusion.'
 else:
  bounds,base,anchors,under=v
  overrides={float(z.split('=')[0]):z.split('=')[1] for z in anchors.split(',') if z}
  lo,hi=map(float,bounds.split('-'))
  if x.side=='UNDER': grade=under; detail='Named main under judgment.'
  elif x.line in overrides: grade=overrides[x.line]; detail='Explicit named exact threshold anchor.'
  elif x.line < lo: grade='D+'; detail='Outside named assessment band on low-threshold side; no support for this exact price/threshold.'
  elif x.line > hi: grade='D'; detail='Above named supported threshold band; tail-dependent.'
  else: grade=base; detail='Within individually authored named market band; no stronger exact anchor.'
 # Scope quarantine takes precedence
 if 'QUARANTINE' in str(x.scope).upper() and grade!='F': grade='HOLD'; detail='Frozen model/identity scope quarantine.'
 assert grade in grades,(x.game,x.player,k,grade)
 return pd.Series({'preliminary_grade':grade,'support':row.additional_adjudication+' '+detail,'risk_and_condition':named.open_question,'state':'PRELIMINARY_FRIDAY_PRICE_NOT_FINAL','price_certification':'PENDING_REFRESH','availability_certification':'PENDING_SUNDAY_INACTIVES'})
d=pd.concat([d,d.apply(resolve,axis=1)],axis=1)
print('missing:',sorted(missing));print('unknown',sorted(unknown));print('unused anchors',sorted(unused))
assert not missing and not unknown and not unused
full=pd.concat([pd.read_csv(p/'NO_ATL_exact_line_adjudication.csv'),pd.read_csv(p/'BUF_MIA_exact_line_adjudication.csv'),d],ignore_index=True)
key=['game','player','line_kind','market','line','side','price_american']
assert len(full)==len(e)==3733 and not full.duplicated(key).any()
assert set(map(tuple,full[key].to_numpy()))==set(map(tuple,e[key].to_numpy()))
assert len(full[['game','player']].drop_duplicates())==170
assert full.preliminary_grade.isin(grades).all()
for game,g in full.groupby('game'):
 print(game,len(g),g.player.nunique(),g.preliminary_grade.value_counts().to_dict())
print('TOTAL',full.preliminary_grade.value_counts().to_dict())
full.to_csv(p/'FULL_SLATE_DETAIL_LOCAL.csv',index=False)
cols=['game','player','case_id','market','line_kind','line','side','price_american','break_even','prism_baseline','scope','season_n','season_met','season_missed','season_push','recent_n','recent_met','recent_missed','recent_push','recent_values','same_opp_n','same_opp_met','same_qb_n','same_qb_met','preliminary_grade','state']
full[cols].to_csv(p/'FULL_SLATE_PRELIMINARY_GRADE_BOARD.csv',index=False,float_format='%.5f')
full[full.preliminary_grade.str.startswith(('A','B'))][cols+['support','risk_and_condition']].to_csv(p/'FULL_SLATE_AB_EVIDENCE_ROWS.csv',index=False,float_format='%.5f')
