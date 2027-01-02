"""Apply pre-written named judgment to each exact captured quote, not a predictive scoring algorithm."""
from pathlib import Path
import pandas as pd
p=Path(__file__).resolve().parent
data=pd.read_csv(p/'exact_line_evidence_reconciled.csv')
for game,rulefile,outfile,expected in [('NO@ATL','no_atl_adjudication.psv','NO_ATL_exact_line_adjudication.csv',334),('BUF@MIA','buf_mia_adjudication.psv','BUF_MIA_exact_line_adjudication.csv',263)]:
 m=data[data.game.eq(game)].copy();r=pd.read_csv(p/rulefile,sep='|')
 def resolve(x):
  t=r[(r.player.eq(x.player))&(r.market.isin([x.market,'ALL']))]
  assert len(t)==1,(x.player,x.market)
  t=t.iloc[0];rules=t.over_grades if x.side=='OVER' else t.under_grades
  if rules in ('HOLD','F'):g=rules
  else:
   grades={float(item.split(':')[0]):item.split(':')[1] for item in rules.split(',')}
   assert x.line in grades,(x.player,x.market,x.side,x.line)
   g=grades[x.line]
  return pd.Series({'preliminary_grade':g,'support':t.support,'risk_and_condition':t.risk_and_condition})
 m=pd.concat([m,m.apply(resolve,axis=1)],axis=1)
 m['state']='PRELIMINARY_FRIDAY_PRICE_NOT_FINAL';m['price_certification']='PENDING_REFRESH';m['availability_certification']='PENDING_SUNDAY_INACTIVES'
 assert len(m)==expected and set(m.player)==set(r.player)
 assert m.preliminary_grade.isin(['A+','A','A-','B+','B','B-','C+','C','C-','D+','D','D-','F','HOLD']).all()
 m.to_csv(p/outfile,index=False)
 print(game,len(m),m.preliminary_grade.value_counts().to_dict())
