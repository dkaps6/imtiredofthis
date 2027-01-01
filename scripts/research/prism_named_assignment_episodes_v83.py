"""Exact named adjacent-game assignment decomposition; independent QB official pass/sack audit."""
import csv,collections,math,pathlib,sys
root=pathlib.Path(sys.argv[1] if len(sys.argv)>1 else '.'); o=root/'v83/out'
def rd(p):return list(csv.DictReader(open(p)))
def wr(p,a):
 with open(o/p,'w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(a[0]),lineterminator='\n');w.writeheader();w.writerows(a)
def num(x):return float(x) if x!='' else math.nan
def tr(x):return x.lower()=='true'
def ratio(n,d):return n/d if d>0 else math.nan
def fmt(x):return x if math.isfinite(x) else ''
source=rd(o/'public_assignment_reconciled.csv')
idx={(int(z['week']),z['team'],z['player_key']):z for z in source if z['assignment_gate']=='QUALIFIED_EXACT_OFFICIAL_SNAP'}
g={(int(z['week']),z['team']):z for z in rd(root/'v80/out/gates.csv')}; sched=collections.defaultdict(list)
for w,t in g:sched[t].append(w)
for t in sched:sched[t].sort()
episodes=[]; qbs=[]
events=collections.Counter()
for z in rd(root/'v80/out/events.csv'):
 if z['kind']=='sack':events[int(z['week']),z['team'],z['actor']]+=1
for (w,t,k),z in sorted(idx.items()):
 if z['official_position']=='QB':
  ok=tr(g[w,t]['pass_valid']) and tr(g[w,t]['sack_valid']) and z['pass_count']!=''
  sacks=events[w,t,k.split(':')[-1]] if ok else math.nan
  attempts=num(z['pass_count']) if ok else math.nan
  qbs.append(dict(week=w,game=z['game'],team=t,player=z['official_player'],player_key=k,pff_offense=z['offense'],pff_pass=z['pass'],pff_rush=z['rush'],pff_receive=z['receive'],pff_pass_block=z['pass_block'],pff_run_block=z['run_block'],official_attempts=fmt(attempts),named_sacks=fmt(sacks),official_attempts_plus_sacks=fmt(attempts+sacks),source_pass_delta=fmt(num(z['pass'])-attempts-sacks),gate='EXACT_ATTEMPTS_PLUS_SACKS' if ok and num(z['pass'])==attempts+sacks else 'COUNT_SCOPE_DISAGREEMENT' if ok else 'OFFICIAL_PASS_OR_SACK_GATE_BLOCK',official_non_kneel_rush=z['rush_count'],source_url=z['url'],interpretation='PROVIDER QB RUN_BLOCK LABEL NOT PHYSICAL BLOCK PROOF'))
 before=[j for j in sched[t] if j<w]
 if not before:continue
 j=before[-1]; a=idx.get((j,t,k))
 if not a:continue
 for m,c,b in [('target','receive','pass_block'),('rush','rush','run_block')]:
  if z['official_position'] not in ('WR','TE','RB','FB','TE/FB','FB/TE'):continue
  x,y=num(a[c]),num(z[c]); A=x+num(a[b]); B=y+num(z[b]); r,s=ratio(x,A),ratio(y,B)
  if not (math.isfinite(r) and math.isfinite(s)):continue
  exposure=(B-A)*(r+s)/2; assignment=(s-r)*(A+B)/2
  assert abs(y-x-exposure-assignment)<1e-8
  opok=a[m+'_gate']==z[m+'_gate']=='QUALIFIED_OFFICIAL_OPPORTUNITY'
  ca,cb=(num(a[m+'_count']),num(z[m+'_count'])) if opok else (math.nan,math.nan)
  pa,pb=(num(a[m+'_pool']),num(z[m+'_pool'])) if opok else (math.nan,math.nan)
  episodes.append(dict(week=w,game=z['game'],previous_week=j,previous_game=a['game'],team=t,player=z['official_player'],player_key=k,position=z['official_position'],market=m,prior_snaps=a['offense'],current_snaps=z['offense'],prior_exposure=A,current_exposure=B,prior_assignment_count=x,current_assignment_count=y,prior_assignment_share=r,current_assignment_share=s,assignment_count_delta=y-x,exposure_effect=exposure,within_exposure_assignment_effect=assignment,prior_other_assignment=a[b],current_other_assignment=z[b],prior_opportunity=fmt(ca),current_opportunity=fmt(cb),prior_team_pool=fmt(pa),current_team_pool=fmt(pb),prior_official_opportunity_share=fmt(ratio(ca,pa)),current_official_opportunity_share=fmt(ratio(cb,pb)),prior_pregame_role=a['pregame_role'],current_pregame_role=z['pregame_role'],prior_report=a['pregame_injury_status'],current_report=z['pregame_injury_status'],prior_qb=a['qb_actual_lead'],current_qb=z['qb_actual_lead'],prior_source=a['url'],current_source=z['url'],limit='DESCRIPTIVE_SOURCE_CATEGORY_NOT_CAUSAL_OR_ROUTE_TYPE'))
wr('adjacent_named_assignment_episodes.csv',episodes);wr('qb_source_reconciliation.csv',qbs)
print('episodes',len(episodes),collections.Counter(x['market'] for x in episodes),'QB',len(qbs),collections.Counter(x['gate'] for x in qbs))
for row in episodes:
 if row['player'] in ('Hunter Henry','Sam Roush','Gunnar Helm','Colby Parkinson','Tyler Higbee','Kyren Williams','Blake Corum','Brevyn Spann-Ford','Tucker Kraft') and row['market']=='target':
  print(row['player'],row['previous_week'],row['week'],*[round(row[c],2) if isinstance(row[c],float) else row[c] for c in ['prior_snaps','current_snaps','prior_assignment_count','current_assignment_count','prior_other_assignment','current_other_assignment','exposure_effect','within_exposure_assignment_effect','prior_opportunity','current_opportunity']])
