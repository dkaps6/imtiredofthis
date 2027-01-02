#!/usr/bin/env python3
"""Historical play-by-play allocation audit. Input: indexed official gamebook text per game.
No route, blocking, coverage, or designed-rush inference beyond explicit PBP events.
"""
import json,glob,re,collections,csv, pathlib, math, statistics
D=pathlib.Path(__file__).parent
P= r"[A-Za-z][A-Za-z0-9'’\-]*(?:\.[A-Za-z0-9'’\-]+)+"
DOWN=re.compile(r"(?<!\d)([1-4])-(\d+|Goal)-(?:([A-Z]{2,3}) (\d+)|(50))\s*\((\d*):(\d{2})\)")
RUSH=re.compile(r"("+P+r")\s+(left (?:end|tackle|guard)|right (?:end|tackle|guard)|up the middle|scrambles?\b|kneels?\b|FUMBLES \(Aborted\)|to [A-Z]{2,3} \d+ for|ran ob|pushed ob)")
PASS=re.compile(r"("+P+r")\s+(pass(?:es)?\b|spiked the ball|sacked\b)")
STATS={"rush":re.compile(r"("+P+r"|Total)\s+(\d+)\s+(-?\d+)\s+(-?\d+\.\d+)\s+(-?\d+)\s+(\d+)"),"pass":re.compile(r"("+P+r"|Total)\s+(\d+)\s+(\d+)\s+(-?\d+)\s+(\d+)/(-?\d+)\s+(\d+)\s+(-?\d+)\s+(\d+)\s+(?:\d+\.\d+|0)"),"target":re.compile(r"("+P+r"|Total)\s+(\d+)\s+(\d+)\s+(-?\d+)\s+(-?\d+\.\d+)\s+(-?\d+)\s+(\d+)")}
def norm(s):return re.sub(r"[^a-z0-9]","",s.lower())
def alias(n):
 n=re.sub(r"\s+(?:Jr\.?|Sr\.?|II|III|IV|V)$","",n,flags=re.I)
 a=n.split()
 return norm(a[0][0]+''.join(a[1:])) if len(a)>1 else norm(n)
def aliases(n):
 a=n.split('.');return [norm(n),norm(a[0][:1]+''.join(a[1:]))]
def sec(s):a,b=s.split(':');return int(a or 0)*60+int(b)
def write(name,rows):
 if not rows:return
 keys=list(dict.fromkeys(k for r in rows for k in r))
 with open(D/'out'/name,'w',newline='') as f:
  w=csv.DictWriter(f,keys);w.writeheader();w.writerows(rows)
def read_games():
 G=[json.load(open(f)) for f in glob.glob(str(D/'raw/w*.json'))]
 return sorted(G,key=lambda g:(g['week'],g['game']))
players=[x for f in glob.glob(str(D/'raw/players*.json')) for x in json.load(open(f))]
PL=collections.defaultdict(list)
for p in players:PL[(int(p['week']),p['team'])].append(p)
def candidates(g,t,a):
 return [p for p in PL[(g['week'],t)] if alias(p['player']) in aliases(a) or norm(p['player']) in aliases(a)]
def named(g,t,a):
 c=candidates(g,t,a)
 if not c:c=[p for (w,tm),ps in PL.items() if tm==t for p in ps if alias(p['player']) in aliases(a)]
 n={p['player'] for p in c}
 return (next(iter(n)),next(iter({p['position'] for p in c}))) if len(n)==1 else (a,'UNKNOWN')
def stats(g,l,events):
 teams=g['game'].split('-');section=None;expected={t:{k:{} for k in STATS} for t in teams};unassigned=[]
 first=next(i for i,v in l.items() if v.startswith('RUSHING ATT YDS AVG'))
 for i in range(first,first+90):
  v=l.get(i,'')
  if v.startswith('RUSHING ATT'):section='rush';continue
  if v.startswith('PASSING ATT'):section='pass';continue
  if v.startswith('PASS RECEIVING TAR'):section='target';continue
  if v.startswith('INTERCEPTIONS') or 'Final Individual Statistics' in v:break
  if not section:continue
  m=list(STATS[section].finditer(v))
  for j,a in enumerate(m):
   raw=a[1];count=int(a[2]);yd=int(a[3] if section=='rush' else a[4]); sack=int(a[5]) if section=='pass' else 0
   if len(m)==2:t=teams[j]
   elif len(m)==1:
    poss=[t for t in teams if candidates(g,t,raw) or any(e['team']==t and (e['actor']==raw or e['target']==raw) for e in events)]
    if len(poss)!=1:unassigned.append((section,raw,count));continue
    t=poss[0]
   else:unassigned.append((section,raw,count));continue
   expected[t][section][raw]=(count,yd,sack)
 return expected,unassigned
def parse(g):
 l={int(k):v.replace('A.St. Brown','A.St.Brown') for k,v in g['lines'].items()};teams=g['game'].split('-')
 title=l[0].split(' Start Time:')[0];clubs=title.split(' at ');assert len(clubs)==2,(g['game'],title)
 starts=[i for i,v in l.items() if 'Play By Play First Quarter' in v];s=starts[0]
 end=next((i for i,v in l.items() if i>s and 'Miscellaneous Statistics Report' in v),max(l))
 # scoring chronology from game summary; strict inequality handles scoring plays, with scoreboard as audit
 scoring=[];scorehead=next(i for i,v in l.items() if v.startswith('Team Qtr Time Play Description'))
 for i in range(scorehead+1,scorehead+45):
  v=l.get(i,'')
  if v.startswith('RUSHING ATT'): break
  a=re.match(r'^.+? (\d) (\d*:\d{2}) .+ (\d+) (\d+)(?:$|[A-Z][a-z])',v)
  if a:scoring.append((int(a[1]),sec(a[2]),int(a[3]),int(a[4])))
 # PDF text extraction occasionally puts the down/spot AFTER the clock and description.
 # Reassemble only an explicit detached down/spot paired with its preceding clock.
 detached=re.compile(r"^([1-4]-(?:\d+|Goal)-(?:[A-Z]{2,3} \d+|50))(?:\s+[RPX]\d+)?$")
 for i in range(s+1,end):
  v=l.get(i,'')
  inline=re.search(r"([1-4]-(?:\d+|Goal)-(?:[A-Z]{2,3} \d+|50))(?:\s+[RPX]\d+)?$",v)
  if inline and re.match(r"^\(\d*:\d{2}\)",v):
   l[i]=inline[1]+' '+v[:inline.start()]
 for i in range(s+1,end):
  m=detached.match(l.get(i,''))
  if not m:continue
  for j in range(i-1,max(s,i-10),-1):
   if DOWN.search(l.get(j,'')):break
   a=re.search(r"(?:^|Field|Stadium|Dome|Park)\s*(\(\d*:\d{2}\).*)",l.get(j,''))
   if a:
    l[j]=m[1]+' '+a[1];l[i]='';break
 q=1; team=None; scores=[0,0];events=[];unknown=[];score_errors=0;rawcode=None;current=None;score_seen=[]
 def finish():
  nonlocal current
  if not current:return
  a=current;current=None;body=' '.join(a.pop('parts'))
  # No-play can appear on a separate penalty line. A later, valid penalty is not a nullified play.
  if re.search(r'\bNo Play\b',body,re.I):return
  if re.search(r'(?:play|ruling) was REVERSED',body,re.I):
   z=re.search(r'(?:play|ruling) was REVERSED\.?\s*(.*)',body)
   if z:body=z[1]
  # do not interpret penalty text or descriptive tackler/return events as an initial play
  body=re.split(r'\bPENALTY\b',body,maxsplit=1,flags=re.I)[0]
  if re.search(r'(?:\bpunts?\s+\d+|\bfield goal is\b|\bextra point is\b)',body,re.I):return
  # separate punts/field goals; do not skip actual fake punts (which have pass/rush action)
  r=RUSH.search(body);p=PASS.search(body)
  if p and (not r or p.start()<r.start()):
   actor=p[1];act=p[2];kind='sack' if act=='sacked' else 'pass'
   target=''
   if kind=='pass' and act!='spiked the ball':
    t=re.search(r'(?:\bto|\bintended for)\s+('+P+r')',body[p.end():])
    if t:target=t[1]
   a.update(kind=kind,actor=actor,target=target,subtype='spike' if act=='spiked the ball' else 'attempt' if kind=='pass' else 'sack')
  elif r:
   actor=r[1];act=r[2]
   a.update(kind='rush',actor=actor,target='',subtype='kneel' if 'kneel' in act else 'scramble' if 'scramble' in act else 'aborted' if 'Aborted' in act else 'other_rush')
  else:
   if not re.search(r'(?: punts? | field goal|PENALTY| aborted|No Play| kneels |spiked the ball)',body,re.I):unknown.append((a['line'],body[:160]))
   return
  if not a['team']:unknown.append((a['line'],'NO_POSSESSION'));return
  # pre-play margin via score progression in chronological PBP; no final-score hindsight.
  a['score_diff']=a.pop('away_score')-a.pop('home_score')
  if a['team']==teams[1]:a['score_diff']=-a['score_diff']
  a['down_group']='early' if a['down']<=2 else 'late'
  a['score_state']='lead8plus' if a['score_diff']>=9 else 'trail8plus' if a['score_diff']<=-9 else 'within8'
  a['two_minute']=int(a['quarter'] in (2,4) and a['clock_sec']<=120)
  events.append(a)
 for i in range(s+1,end):
  v=l.get(i,'')
  m=re.search(r'Play By Play (First|Second|Third|Fourth|Overtime|OverTime|Fifth) (?:Quarter|Period)?',v,re.I)
  if m:
   finish();q={'first':1,'second':2,'third':3,'fourth':4,'overtime':5,'fifth':5}[m[1].lower()]
  for j,club in enumerate(clubs):
   if re.search(re.escape(club)+r' (?:at \d|continued\.)',v):
    finish();team=teams[j];break
  m=re.search(r'\b([A-Z]{2,3}) (\d+) ([A-Z]{2,3}) (\d+),\s*(?:\d+ plays?|Safety)',v)
  if m:
   finish();scores=[int(m[2]),int(m[4])];score_seen.append((q,scores[0],scores[1]));continue
  # Quarter summary checks also ensure scores on defensive/return-only scores are not omitted.
  if re.search(r'^(?:'+P+r' (?:kicks \d+|extra point)|TWO-POINT CONVERSION ATTEMPT|\(Kick formation\))',v,re.I):
   finish();continue
  if v.startswith('END OF QUARTER') or v.startswith('END OF GAME') or v.startswith('END OF OVERTIME'):
   finish();continue
  m=DOWN.search(v)
  if m:
   finish()
   current=dict(week=g['week'],game=g['game'],team=team,line=i,quarter=q,clock_sec=int(m[6] or 0)*60+int(m[7]),down=int(m[1]),distance=m[2],field_side=m[3] or 'MID',field_yard=int(m[4] or 50),away_score=scores[0],home_score=scores[1],parts=[v[m.end():]])
  elif re.match(r'^\(\d*:\d{2}\)',v):
   finish();unknown.append((i,'UNATTACHED_CLOCK'))
  elif current and not re.search(r'^(?:Timeout|Two-Minute Warning|\*\* Injury Update|\w+ \w+ (?:vs |at )|Score$|Time$|Poss$|First Downs$|R P X T$|Efficiencies$|3 Down 4 Down|[A-Z]{2,3} elects)',v):
   current['parts'].append(v)
 finish()
 # Compare score progression independently against scoring summary (ignore equal-clock score boundary).
 for a in events:
  before=[x for x in scoring if x[0]<a['quarter'] or (x[0]==a['quarter'] and x[1]>a['clock_sec'])]
  equal=[x for x in scoring if x[0]==a['quarter'] and x[1]==a['clock_sec']]
  sc=before[-1][2:] if before else (0,0)
  ds=[sc[0]-sc[1]]+[x[2]-x[3] for x in equal]
  if a['team']==teams[1]:ds=[-x for x in ds]
  if a['score_diff'] not in ds:score_errors+=1
 expected,unassigned=stats(g,l,events)
 gates=[];details=[]
 for t in teams:
  ev=[a for a in events if a['team']==t]
  actual={'rush':collections.Counter(a['actor'] for a in ev if a['kind']=='rush'),'pass':collections.Counter(a['actor'] for a in ev if a['kind']=='pass'),'target':collections.Counter(a['target'] for a in ev if a['kind']=='pass' and a['target'])}
  sacks=collections.Counter(a['actor'] for a in ev if a['kind']=='sack')
  gate=dict(week=g['week'],game=g['game'],team=t,source=g['url'],pbp_start=s,pbp_end=end-1,unknown_play_rows=len(unknown),score_errors=score_errors,scoring_summary_rows=len(scoring),score_end_ok=bool(scoring and tuple(scores)==scoring[-1][2:]) or (not scoring and scores==[0,0]),unassigned_stats=len(unassigned))
  for kind in ('rush','pass','target'):
   ex=expected[t][kind];tot=ex.get('Total',(-1,-1,-1))[0];ac=actual[kind];delta=0
   for raw in sorted(set(ex)|set(ac)):
    if raw=='Total':continue
    ec=ex.get(raw,(0,0,0))[0];acn=ac.get(raw,0);delta+=abs(ec-acn)
    n,pos=named(g,t,raw)
    details.append(dict(week=g['week'],game=g['game'],team=t,kind=kind,official_short=raw,player=n,position=pos,official_count=ec,parsed_count=acn,delta=acn-ec,official_yards=ex.get(raw,(0,0,0))[1]))
   gate[kind+'_official']=tot;gate[kind+'_parsed']=sum(ac.values());gate[kind+'_named_abs_delta']=delta
   gate[kind+'_valid']=tot>=0 and sum(ac.values())==tot and delta==0 and sum(v[0] for k,v in ex.items() if k!='Total')==tot
  gate['sack_official']=expected[t]['pass'].get('Total',(-1,-1,-1))[2];gate['sack_parsed']=sum(sacks.values());gate['sack_valid']=gate['sack_official']==gate['sack_parsed'] and all(expected[t]['pass'].get(k,(0,0,0))[2]==v for k,v in sacks.items())
  gate['score_valid']=bool(gate['score_end_ok'] and score_errors==0)
  gates.append(gate)
 for a in events:
  a['actor_name'],a['actor_position']=named(g,a['team'],a['actor'])
  a['target_name'],a['target_position']=named(g,a['team'],a['target']) if a['target'] else ('','')
  a['source']=g['url']
 return events,gates,details,[(g['week'],g['game'],*x) for x in unknown],unassigned
if __name__=='__main__':
 ev=[];gates=[];details=[];unk=[];err=[]
 for g in read_games():
  try:
   a,b,c,d,e=parse(g);ev+=a;gates+=b;details+=c;unk+=d
  except Exception as ex:
   err.append((g['week'],g['game'],repr(ex)))
 write('events.csv',ev);write('gates.csv',gates);write('official_reconciliation.csv',details)
 json.dump(unk,open(D/'out/unknown.json','w'));json.dump(err,open(D/'out/errors.json','w'))
 print('games',len(gates)//2,'events',len(ev),'errors',err)
 for k in ('rush','pass','target','sack','score'):print(k,sum(x[k+'_valid'] for x in gates),'/',len(gates))
 print('unknown plays',len(unk));print('first unknowns',unk[:20])
