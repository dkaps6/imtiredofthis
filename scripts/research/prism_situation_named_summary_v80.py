#!/usr/bin/env python3
"""Supplementary named-player heterogeneity and QB-to-recipient target allocations.
Input: V80 serialized artifacts (no odds, raw gamebook prose, or production changes).
"""
import csv,sys,collections as C
from pathlib import Path
D=Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).parent/'out'
def read(f):return list(csv.DictReader(open(D/f)))
def write(f,rows):
 with open(D/f,'w',newline='') as h:
  w=csv.DictWriter(h,list(rows[0]));w.writeheader();w.writerows(rows)
R=[r for w in range(14,17) for r in read(f'forecast_outcomes_w{w}.csv') if r['status']=='GRADED']
named=[]
for method,baseline in [('composite_opponent','baseline'),('composite_oracle','oracle_baseline'),('down_oracle','oracle_baseline'),('score_oracle','oracle_baseline')]:
 groups=C.defaultdict(list)
 for r in R:
  if r[method]!='':groups[r['team'],r['short'],r['kind']].append(r)
 for (t,n,k),rs in sorted(groups.items()):
  b=sum(abs(float(r[baseline])-int(r['actual_count'])) for r in rs)/len(rs)
  a=sum(abs(float(r[method])-int(r['actual_count'])) for r in rs)/len(rs)
  named.append(dict(team=t,short=n,kind=k,player=rs[-1]['player'],position=rs[-1]['position'],n=len(rs),method=method,mean_base_error=b,mean_method_error=a,delta=a-b,classification='BETTER' if a-b<-1e-9 else 'WORSE' if a-b>1e-9 else 'TIE'))
write('named_repeated_summary.csv',named)
gates={(r['week'],r['game'],r['team']):r for r in read('gates.csv')}
es=[r for w in range(11,17) for r in read(f'events_w{w}.csv')]
def canon(t,a):return 'Bi.Robinson' if t=='ATL' and a=='B.Robinson' else a
def full(t,a,n):return 'Bijan Robinson' if t=='ATL' and canon(t,a)=='Bi.Robinson' else 'Brian Robinson Jr.' if t=='ATL' and a=='Br.Robinson' else n
rs=C.defaultdict(list)
for e in es:
 k=(e['week'],e['game'],e['team']);g=gates[k]
 if g['target_valid']=='True' and g['pass_valid']=='True' and g['score_valid']=='True' and e['kind']=='pass':
  rs[k+(e['actor'],)].append(e)
pairs=[]
for (w,game,t,qb),ee in sorted(rs.items()):
 targets=[e for e in ee if e['target']]
 for name,nn in sorted(C.Counter(canon(t,e['target']) for e in targets).items()):
  sub=[e for e in targets if canon(t,e['target'])==name]
  pairs.append(dict(week=w,game=game,team=t,qb_short=qb,qb=ee[0]['actor_name'],qb_attempts=len(ee),qb_named_target_pool=len(targets),recipient_short=name,recipient=full(t,name,sub[0]['target_name']),position=sub[0]['target_position'],named_target_count=nn,named_target_share=nn/len(targets),early_down=sum(e['down_group']=='early' for e in sub),late_down=sum(e['down_group']=='late' for e in sub),two_minute=sum(e['two_minute']=='1' for e in sub),within8=sum(e['score_state']=='within8' for e in sub),lead9plus=sum(e['score_state']=='lead8plus' for e in sub),trail9plus=sum(e['score_state']=='trail8plus' for e in sub)))
write('qb_recipient_pairs.csv',pairs)
print('named comparisons',len(named),'QB-recipient pairs',len(pairs))
