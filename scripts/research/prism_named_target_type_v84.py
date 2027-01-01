"""Source-verified intended target depth and direction tokens, not route types or coverage.
V80 parsed event identity and V81 pair/target exact counts retained; no generic QB depth model.
"""
import csv,json,re,collections,math,sys
from pathlib import Path
root=Path(sys.argv[1] if len(sys.argv)>1 else '.');o=root/'v84/out_extended'
def rd(p):return list(csv.DictReader(open(p)))
def wr(p,rows):
 with open(o/p,'w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n');w.writeheader();w.writerows(rows)
def tr(x):return x.lower()=='true'
gate={(int(z['week']),z['team']):z for z in rd(root/'v81/out/source_gates.csv')}
R=collections.defaultdict(list)
for z in rd(root/'v81/out/identity_roster.csv'):
 if z['identity_gate']=='JERSEY_SHORT_CORROBORATED':R[int(z['week']),z['team'],z['canonical_short']].append(z)
def canon(t,n):return 'Bi.Robinson' if t=='ATL' and n=='B.Robinson' else n
def ident(w,t,n):
 a=R[w,t,canon(t,n)];return a[0] if len(a)==1 else {}
raw={}
for p in (root/'v80/raw').glob('w*.json'):
 z=json.load(open(p));raw[int(z['week']),z['game']]=z
rows=[];pool=collections.Counter();pair=collections.Counter();types=collections.defaultdict(collections.Counter)
for w in range(11,17):
 for z in rd(root/f'v80/out/events_w{w}.csv'):
  if z['kind']!='pass' or not z['target']:continue
  t=z['team'];a=ident(w,t,z['actor']);b=ident(w,t,z['target'])
  if not (a and b and tr(gate[w,t]['target_gate']) and tr(gate[w,t]['pass_gate'])):continue
  pool[w,t]+=1;pair[w,t,a['identity_key'],b['identity_key']]+=1
  ds=raw[w,z['game']];line=ds['lines'].get(z['line'],'')
  # Only event's exact line plus definite wrapping continuation; don't read the next play.
  nxt=ds['lines'].get(str(int(z['line'])+1),'')
  if not re.search(r'\(\d*:\d{2}\)',nxt) and not re.match(r'^[1-4]-(?:\d+|Goal)-',nxt) and len(nxt)<200:line+=' '+nxt
  # Require raw QB and target exact tokens; V81 ATL aliases already separately corroborated.
  actor=re.escape(z['actor']);target=re.escape(z['target'])
  rx=actor+r'\s+pass(?:\s+incomplete)?\s+(short|deep)\s+(left|middle|right)\s+(?:to|intended for)\s+'+target+r'(?=\W|$)'
  m=re.search(rx,line,re.I)
  if m:dep,direction=m.group(1).lower(),m.group(2).lower();state='EXACT_SOURCE_TARGET_TYPE_TOKEN'
  else:dep,direction='unknown','unknown';state='SOURCE_TYPE_TOKEN_UNRESOLVED'
  types[w,t,b['identity_key']][dep+'_'+direction]+=1
  rows.append(dict(week=w,game=z['game'],team=t,qb_key=a['identity_key'],qb=a['player'],player_key=b['identity_key'],player=b['player'],quarter=z['quarter'],down=z['down'],score_state=z['score_state'],target_depth=dep,target_direction=direction,type_gate=state,source_line=z['line'],source_url=ds['url'],scope='INTENDED_PASS_DESCRIPTION_NOT_ROUTE_OR_COVERAGE'))
# independently compare per-team QB→receiver totals with exact V81 pair ledger. If discordance block whole team type inference.
ref=collections.Counter();qbad=set()
for w in range(11,17):
 for z in rd(root/f'v81/out/qb_pairs_w{w}.csv'):
  if z['context']!='all':continue
  if z['qualified']!='1':qbad.add((w,z['team']));continue
  ref[w,z['team'],z['qb_key'],z['receiver_key']]+=int(z['targets'])
mass={}
for wt,n in pool.items():
 rp={k:v for k,v in ref.items() if k[:2]==wt};ap={k:v for k,v in pair.items() if k[:2]==wt}
 mass[wt]=rp==ap and wt not in qbad
for z in rows:z['pair_mass_gate']='QUALIFIED_EXACT_V81_PAIR' if mass.get((z['week'],z['team'])) else 'PAIR_MASS_DISAGREEMENT'
wr('named_intended_target_types.csv',rows)
profiles=[]
cat=[d+'_'+s for d in ['short','deep'] for s in ['left','middle','right']]+['unknown_unknown']
for (w,t,k),c in sorted(types.items()):
 if not mass.get((w,t)):continue
 name=next(z['player'] for z in rows if z['week']==w and z['team']==t and z['player_key']==k)
 profiles.append(dict(week=w,team=t,player=name,player_key=k,targets=sum(c.values()),**{x:c[x] for x in cat},known_depth_direction=sum(c[x] for x in cat[:-1]),source_scope='TARGETED_PASS_TOKEN_NOT_ROUTE_OR_COVERAGE'))
wr('named_target_type_profiles.csv',profiles)
print('events exact pair ledger',sum(z['pair_mass_gate']=='QUALIFIED_EXACT_V81_PAIR' for z in rows),'team-games',sum(mass.values()),'type qualified',sum(z['pair_mass_gate']=='QUALIFIED_EXACT_V81_PAIR' and z['type_gate']=='EXACT_SOURCE_TARGET_TYPE_TOKEN' for z in rows),'named profiles',len(profiles))
for z in profiles:
 if z['week']==16 and z['player_key'] in ['LV:80:I.Thomas','SF:11:D.Robinson','SF:6:K.Allen','ATL:1:K.Pitts','ATL:3:J.Dotson']:
  print(z)
