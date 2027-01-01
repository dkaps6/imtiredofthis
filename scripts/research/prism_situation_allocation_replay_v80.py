#!/usr/bin/env python3
"""Frozen chronological named opportunity replay from reconciled official PBP.
Run after prism_situation_replay_v80.py; raw gamebook text is not redistributed.
Derived source ledger and official roster rows can be replayed without PDF extraction.
"""
from pathlib import Path
import csv, collections as C, math, statistics as S, json, re, sys
D=Path(__file__).parent
O=Path(sys.argv[1]) if len(sys.argv)>1 else D/'out'
def read(f):return list(csv.DictReader(open(O/f)))
def write(f,rows):
 if not rows:return
 with open(O/f,'w',newline='') as h:
  w=csv.DictWriter(h, list(dict.fromkeys(k for r in rows for k in r)));w.writeheader();w.writerows(rows)
def build_roster():
 import prism_situation_replay_v80 as p
 rows=[]
 for g in p.read_games():
  ls={int(k):v.replace('A.St. Brown','A.St.Brown') for k,v in g['lines'].items()}
  headers=[i for i,v in ls.items() if v.strip()=='Offense Defense Special Teams']
  if len(headers)!=2:continue
  for j,t in enumerate(g['game'].split('-')):
   st=headers[j]+1;en=headers[j+1] if j==0 else max(ls)+1
   seen=set()
   for i in range(st,en):
    v=ls.get(i,'')
    m=re.match(r'^('+p.P+r')\s+(QB|RB|FB|WR|TE|TE/FB|FB/TE)\s+(\d+)\s+(\d+)%',v)
    if m:
     a=m[1];n,pos=p.named(g,t,a)
     if a in seen:continue
     seen.add(a);rows.append(dict(week=g['week'],game=g['game'],team=t,short=a,player=n,position=m[2],source_line=i,participation='OFFENSE_OR_SPECIAL_TEAMS',provider_name_status='FULL_NAME' if n!=a else 'OFFICIAL_SHORT_ONLY'))
 return rows
def binof(e,axis):
 if axis=='down':return e['down_group']
 if axis=='score':return e['score_state']
 if axis=='two_minute':return e['two_minute']
 if axis=='composite':return e['down_group']+'|'+e['score_state']+'|'+e['two_minute']
 raise ValueError(axis)
AXES=('down','score','two_minute','composite')
K=('target','rush','pass')
def key(r):return int(r['week']),r['game'],r['team']
def good(g,kind):
 if g['score_valid']!='True':return False
 return g[kind+'_valid']=='True' and (kind!='target' or g['pass_valid']=='True')
def group(rows,fn):
 d=C.defaultdict(list)
 for r in rows:d[fn(r)].append(r)
 return d
# Official Atlanta jersey #7 B.Robinson (W12-14) = Bi.Robinson (W15);
# #15 Br.Robinson = Brian Robinson Jr. Official W16 club inactive notice corroborates distinction.
def canon(t,a):return 'Bi.Robinson' if t=='ATL' and a=='B.Robinson' else a
def name(e,k):return canon(e['team'],e['target'] if k=='target' else e['actor'])
def canon_identity(t,a,n,pos):
 if t=='ATL' and canon(t,a)=='Bi.Robinson':return 'Bijan Robinson','RB'
 if t=='ATL' and a=='Br.Robinson':return 'Brian Robinson Jr.','RB'
 return n,pos
def mean(x):return sum(x)/len(x) if x else None
def actual_keys(events,k):
 return {name(e,k) for e in events if name(e,k)}
def process():
 gates=read('gates.csv')
 if (O/'events.csv').exists():events=read('events.csv');roster=build_roster();write('roster.csv',roster)
 else:events=[e for w in range(11,17) for e in read(f'events_w{w}.csv')];roster=read('roster.csv')
 # Minimized derived events for reproducibility; no gamebook prose.
 evkeys=['week','game','team','line','quarter','clock_sec','down','distance','field_side','field_yard','score_diff','down_group','score_state','two_minute','kind','actor','target','subtype','actor_name','actor_position','target_name','target_position']
 for w in range(11,17):
  write(f'events_w{w}.csv',[{k:e[k] for k in evkeys} for e in events if int(e['week'])==w])
 # Full source-qualified roster universe + every actual named ball handler/target even if snap table omitted.
 rg=group(roster,key);eg=group(events,key);bykey={key(g):g for g in gates}
 ident={}
 for e in events:
  for kind in ['actor','target']:
   if e[kind]:ident[(key(e),canon(e['team'],e[kind]))]=canon_identity(e['team'],e[kind],e[kind+'_name'],e[kind+'_position'])
 for r in roster:
  ident[(key(r),canon(r['team'],r['short']))]=canon_identity(r['team'],r['short'],r['player'],r['position'])
 # All actual participation rows for each relevant pool, including zero named counts.
 pool={};counts={};ro={}
 for k,g in bykey.items():
  rr={canon(r['team'],r['short']):r for r in rg[k]};ro[k]=set(rr)
  for kind in K:
   ee=[e for e in eg[k] if (kind=='target' and e['kind']=='pass' and e['target']) or (kind=='rush' and e['kind']=='rush' and e['subtype']!='kneel') or (kind=='pass' and e['kind']=='pass')]
   pool[k,kind]=ee
   ac=C.Counter(name(e,kind) for e in ee)
   for n in sorted(set(rr)|set(ac)):
    pn,pos=ident.get((k,n),(n,'UNKNOWN'))
    if kind=='pass' and pos!='QB' and n not in ac:continue
    if kind=='target' and pos=='QB' and n not in ac:continue
    d=dict(week=k[0],game=k[1],team=k[2],kind=kind,player_short=n,player=pn,position=pos,source_roster=int(n in rr),pool_valid=good(g,kind),total_pool=len(ee),count=ac[n],share=round(ac[n]/len(ee),6) if ee else '')
    for axis in ('down','score','two_minute'):
     bins={'down':['early','late'],'score':['within8','lead8plus','trail8plus'],'two_minute':['0','1']}[axis]
     for b in bins:
      p=[e for e in ee if binof(e,axis)==b];d[axis+'_'+b+'_pool']=len(p);d[axis+'_'+b+'_count']=sum(name(e,kind)==n for e in p)
    for b in ['first_half','second_half','ot']:
     q=[e for e in ee if (int(e['quarter'])<=2 if b=='first_half' else 3<=int(e['quarter'])<=4 if b=='second_half' else int(e['quarter'])>=5)]
     d[b+'_pool']=len(q);d[b+'_count']=sum(name(e,kind)==n for e in q)
    counts[k,kind,n]=d
 write('player_situation_counts.csv',list(counts.values()))
 for w in range(11,17):write(f'player_situation_counts_w{w}.csv',[r for r in counts.values() if r['week']==w])
 # Clock-time freeze: for each current team-event, only earlier events for own or opponent. 
 # Exactly two most recent eligible games within last four calendar weeks; pool player mass conserved.
 F=[];G=[];sumcheck=[]
 for k,g in sorted(bykey.items()):
  w,game,t=k
  if w<14:continue
  opp=next(x for x in game.split('-') if x!=t)
  for kind in K:
   own=sorted([a for a in bykey if w-4<=a[0]<w and a[2]==t and good(bykey[a],kind)],reverse=True)[:2]
   other=sorted([a for a in bykey if w-4<=a[0]<w and a[2]!=opp and opp in a[1].split('-') and good(bykey[a],kind)],reverse=True)[:2]
   if len(own)!=2:continue
   hist=[e for a in own for e in pool[a,kind]]
   if not hist:continue
   de=[e for a in other for e in pool[a,kind]] if len(other)==2 else []
   # All named recipients from the prior two plus roster-qualified prior zero cases.
   universe=actual_keys(hist,kind)|{n for a in own for n in ro[a] if (a,kind,n) in counts}
   # Keep prior-only population, not current lineup. Current status is joined after freeze.
   base=C.Counter(name(e,kind) for e in hist);total=len(hist);team_mean=total/2
   for n in sorted(universe):
    sh=base[n]/total
    prior_seen=sum(n in ro[a] or n in actual_keys(pool[a,kind],kind) for a in own)
    pnm,pos=next((ident[(a,n)] for a in own if (a,n) in ident),(n,'UNKNOWN'))
    row=dict(week=w,game=game,team=t,opponent=opp,kind=kind,short=n,player=pnm,position=pos,own_prior=';'.join(str(a[0])+':'+a[1] for a in own),opponent_prior=';'.join(str(a[0])+':'+a[1]+':'+a[2] for a in other),prior_roster_observations=prior_seen,prior_count=base[n],prior_pool=total,baseline_share=sh,team_pool_mean=team_mean,baseline=sh*team_mean)
    for axis in AXES:
     bh=C.Counter(binof(e,axis) for e in hist);bd=C.Counter(binof(e,axis) for e in de)
     nh=C.Counter(binof(e,axis) for e in hist if name(e,kind)==n)
     allbins=sorted(set(bh)|set(bd))
     # beta-style 10-opportunity shrink toward named overall share; denominator conserved across names.
     sr={b:(nh[b]+10*sh)/(bh[b]+10) for b in allbins}
     pred=sum(sr[b]*(bh[b]/total) for b in allbins)*team_mean
     row[axis+'_own']=pred
     row[axis+'_opponent']=sum(sr[b]*(.5*bh[b]/total+.5*bd[b]/len(de)) for b in allbins)*team_mean if de else ''
     row[axis+'_shares_json']=json.dumps(sr,separators=(',',':'),sort_keys=True)
    F.append(row)
   rows=F[-len(universe):]
   # exact finite mass checks: forecast outputs must sum to team mean across all prior candidates.
   for measure in ['baseline']+[a+'_'+b for a in AXES for b in ('own','opponent')]:
    vals=[r[measure] for r in rows if r[measure]!='']
    if vals:sumcheck.append(dict(week=w,game=game,team=t,kind=kind,method=measure,team_mean=team_mean,forecast_mass=sum(vals),absolute_residual=abs(sum(vals)-team_mean)))
 write('forecast_frozen.csv',F);write('mass_checks.csv',sumcheck)
 for w in range(14,17):write(f'forecast_frozen_w{w}.csv',[r for r in F if r['week']==w])
 # Outcome join is isolated from forecast construction. Roster participation = explicit current gamebook role,
 # not pregame knowledge. Newly appearing names retained as no prior forecast rather than imputed.
 lookup={(r['week'],r['game'],r['team'],r['kind'],r['short']):r for r in F}
 all_cases=set(lookup)|{(k[0],k[1],k[2],kind,n) for k,kind,n in counts if k[0]>=14}
 for ck in sorted(all_cases):
  w,game,t,kind,n=ck;k=(w,game,t);g=bykey[k];d=counts.get((k,kind,n));f=lookup.get(ck);ee=pool[k,kind]
  if not good(g,kind):state='BLOCKED_CURRENT_POOL'
  elif not d:state='CONFIRMED_INACTIVE' if (w,t,n)==(16,'ATL','Bi.Robinson') else 'NO_CURRENT_PARTICIPATION_EVIDENCE'
  elif not f:state='NO_TWO_PRIOR_GAMES_OR_NEW_NAME'
  elif f['prior_roster_observations']<2:state='INSUFFICIENT_NAMED_PRIOR_PARTICIPATION'
  else:state='GRADED'
  r=dict(week=w,game=game,team=t,kind=kind,short=n,player=d['player'] if d else f['player'],position=d['position'] if d else f['position'],status=state,actual_count=d['count'] if d and good(g,kind) else '',actual_pool=len(ee) if good(g,kind) else '',baseline=f['baseline'] if f else '',prior_count=f['prior_count'] if f else '',prior_pool=f['prior_pool'] if f else '',prior_roster_observations=f['prior_roster_observations'] if f else '')
  if state=='GRADED':
   for axis in AXES:
    r[axis+'_own']=f[axis+'_own'];r[axis+'_opponent']=f[axis+'_opponent']
    sr=json.loads(f[axis+'_shares_json']);sh=f['baseline_share'];b=C.Counter(binof(e,axis) for e in ee)
    r[axis+'_oracle']=sum(sr.get(j,sh)*c for j,c in b.items())
   r['oracle_baseline']=f['baseline_share']*len(ee)
  G.append(r)
 write('forecast_outcomes.csv',G)
 for w in range(14,17):write(f'forecast_outcomes_w{w}.csv',[r for r in G if r['week']==w])
 decomposition=[]
 for r in G:
  if r['status']!='GRADED':continue
  f=lookup[(r['week'],r['game'],r['team'],r['kind'],r['short'])]
  prior_share=f['baseline_share'];prior_pool=f['team_pool_mean'];actual_pool=r['actual_pool'];actual_count=r['actual_count']
  volume_effect=(actual_pool-prior_pool)*prior_share
  allocation_effect=actual_count-actual_pool*prior_share
  decomposition.append(dict(week=r['week'],game=r['game'],team=r['team'],player=r['player'],short=r['short'],position=r['position'],kind=r['kind'],prior_pool_mean=prior_pool,prior_share=prior_share,actual_pool=actual_pool,actual_share=actual_count/actual_pool if actual_pool else '',baseline_count=f['baseline'],actual_count=actual_count,volume_effect=volume_effect,allocation_effect=allocation_effect,residual=actual_count-f['baseline']-volume_effect-allocation_effect,dominant='VOLUME' if abs(volume_effect)>abs(allocation_effect)+1e-9 else 'ALLOCATION' if abs(allocation_effect)>abs(volume_effect)+1e-9 else 'TIE'))
 write('decomposition.csv',decomposition)
 for w in range(14,17):write(f'decomposition_w{w}.csv',[r for r in decomposition if r['week']==w])
 # Comparisons paired on method availability, same named observations and actual count.
 summaries=[]
 for cat,subset in [('ALL',G),('NONZERO_PARTICIPATION',[r for r in G if r['status']=='GRADED' and (r['prior_count']>0 or r['actual_count']>0)])]+[(k+'_NONZERO',[r for r in G if r['kind']==k and r['status']=='GRADED' and (r['prior_count']>0 or r['actual_count']>0)]) for k in K]+[(k,[r for r in G if r['kind']==k]) for k in K]+[(k+'_'+p,[r for r in G if r['kind']==k and r['position']==p]) for k in K for p in ['QB','RB','WR','TE','FB','TE/FB']]:
  for axis in AXES:
   for typ in ('own','opponent','oracle'):
    method=axis+'_'+typ;basecol='oracle_baseline' if typ=='oracle' else 'baseline'
    q=[r for r in subset if r['status']=='GRADED' and r.get(method,'')!='']
    if not q:continue
    b=[abs(float(r[basecol])-r['actual_count']) for r in q];a=[abs(float(r[method])-r['actual_count']) for r in q]
    summaries.append(dict(scope=cat,method=method,n=len(q),baseline_mae=mean(b),method_mae=mean(a),delta=mean(a)-mean(b),closer=sum(x<y-1e-9 for x,y in zip(a,b)),worse=sum(x>y+1e-9 for x,y in zip(a,b)),tie=sum(abs(x-y)<=1e-9 for x,y in zip(a,b))))
 write('summary.csv',summaries)
 print('roster',len(roster),'player pool rows',len(counts),'prior freezes',len(F),'case states',C.Counter(r['status'] for r in G),'mass max',max(x['absolute_residual'] for x in sumcheck))
 for r in summaries:
  if r['scope'] in ['target','rush','pass'] and r['method'] in ['down_oracle','score_oracle','two_minute_oracle','composite_oracle','composite_opponent','composite_own']:print(r)
if __name__=='__main__':process()
