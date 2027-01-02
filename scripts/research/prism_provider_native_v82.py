"""Separate provider-native diagnostic. Never combine provider and official snap totals."""
from pathlib import Path
import csv,itertools,collections,math,sys
root=Path(sys.argv[1] if len(sys.argv)>1 else '.');o=root/'v82/out'
def read(p):return list(csv.DictReader(open(p)))
def write(p,rows):
 with open(p,'w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def f(x):return float(x) if x!='' else math.nan
def product(x):return math.prod(x)
def shap(a,b):
 s=[0]*3
 for order in itertools.permutations(range(3)):
  q=a[:]
  for i in order:
   prev=product(q);q[i]=b[i];s[i]+=product(q)-prev
 return [x/6 for x in s]
d=read(o/'route_access_inventory.csv');g=read(root/'v81/out/source_gates.csv')
sched=collections.defaultdict(list)
for z in g:sched[z['team']].append(int(z['week']))
elig={}
for z in d:
 ps,rt,ta=map(f,[z['provider_snaps'],z['routes'],z['official_targets']])
 if z['gate'] in ('QUALIFIED','SNAP_DENOMINATOR_DISAGREES') and ps>0 and ps>=rt>=ta>=0:
  elig[(int(z['week']),z['team'],z['player_key'])]=z
rows=[];blocked=[]
for (w,t,k),z in elig.items():
 if w<13:continue
 prior=sorted(j for j in sched[t] if j<w)[-2:];h=[elig.get((j,t,k)) for j in prior]
 if len(h)!=2 or not all(h):
  blocked.append(dict(week=w,team=t,player=z['player'],player_key=k,reason='PRIOR_TEAM_GAMES_NOT_BOTH_PROVIDER_NATIVE_QUALIFIED'));continue
 snap=sum(f(x['provider_snaps']) for x in h);routes=sum(f(x['routes']) for x in h);tar=sum(f(x['official_targets']) for x in h)
 sn,rt,ta=map(f,[z['provider_snaps'],z['routes'],z['official_targets']])
 if not routes or not rt:
  blocked.append(dict(week=w,team=t,player=z['player'],player_key=k,reason='ZERO_ROUTES_RATE_UNDEFINED'));continue
 a=[snap/2,routes/snap,tar/routes];b=[sn,rt/sn,ta/rt];s=shap(a,b)
 assert abs(sum(s)-(ta-tar/2))<1e-8
 rows.append(dict(week=w,team=t,game=z['game'],player=z['player'],player_key=k,position=z['position'],prior_weeks='|'.join(map(str,prior)),prior_targets=tar/2,actual_targets=ta,prior_provider_snaps=a[0],actual_provider_snaps=b[0],prior_routes_per_provider_snap=a[1],actual_routes_per_provider_snap=b[1],prior_targets_per_route=a[2],actual_targets_per_route=b[2],provider_playtime_component=s[0],provider_route_access_component=s[1],target_rate_component=s[2],dominant_component=['provider_playtime','provider_route_access','target_rate'][max(range(3),key=lambda i:abs(s[i]))],current_cross_source_gate=z['gate'],prior_cross_source_gates='|'.join(x['gate'] for x in h),qb_lineage='SAME_QUALIFIED_LEAD_ALL_THREE' if z['qb_lead'] and all(x['qb_lead']==z['qb_lead'] for x in h) else 'QB_CHANGED_OR_UNRESOLVED',prior_qb=h[-1]['qb_lead'],actual_qb=z['qb_lead'],prior_team_targets=sum(f(x['team_targets']) for x in h)/2,actual_team_targets=f(z['team_targets']),v75_named_flag_dimensions=z['v75_named_flag_dimensions'],scope='PROVIDER_NATIVE_SNAP_AND_ROUTE_OFFICIAL_TARGETS_ONLY_NO_RUN_PASS_BLOCK_INFERENCE'))
write(o/'provider_native_named_replay.csv',rows);write(o/'provider_native_blocked.csv',blocked)
print('provider native',len(elig),'replay',len(rows),'blocked',len(blocked),'names',len(set(x['player_key'] for x in rows)),collections.Counter(z['dominant_component'] for z in rows),collections.Counter(z['qb_lineage'] for z in rows))
for z in rows:
 if z['week']==16 and z['player'] in ['Cade Otton','Tommy Tremble','Tetairoa McMillan','Breece Hall','Braelon Allen','Kyren Williams','Blake Corum','Hunter Henry','Ashton Jeanty','Trey McBride','Derrick Henry','Justice Hill','Tank Bigsby','AJ Dillon']:
  print(z)
