#!/usr/bin/env python3
"""Source-qualify V80 event coordinates, official drives and source jersey/role identities.
Raw indexed gamebook source files are acquisition inputs, never written to evidence outputs.
"""
import csv,json,re,glob,collections as C,sys,pathlib,math
BASE=pathlib.Path(sys.argv[1]) if len(sys.argv)>1 else pathlib.Path(__file__).parent.parent/'v80'
O=pathlib.Path(sys.argv[2]) if len(sys.argv)>2 else pathlib.Path(__file__).parent/'out'
O.mkdir(exist_ok=True,parents=True)
def read(p):return list(csv.DictReader(open(p)))
def write(n,rows):
 if not rows:return
 with open(O/n,'w',newline='') as f:
  w=csv.DictWriter(f,list(dict.fromkeys(k for r in rows for k in r)));w.writeheader();w.writerows(rows)
def key(x):return int(x['week']),x['game'],x['team']
def sec(x):a,b=x.split(':');return int(a or 0)*60+int(b)
def canon(t,a):return 'Bi.Robinson' if t=='ATL' and a=='B.Robinson' else a
def norm(s):return re.sub(r"[^a-z0-9]","",s.lower())
def person(s):return norm(re.sub(r"\s+(Jr\.?|Sr\.?|II|III|IV|V)$","",s,flags=re.I))
P=r"[A-Za-z][A-Za-z0-9'’\-]*(?:\.[A-Za-z0-9'’\-]+)+"
RN=re.compile(r"([A-Z0-9][A-Z/0-9]{0,5})\s+(\d{1,2})\s+("+P+r")")
DOWN=re.compile(r"(?<!\d)([1-4])-(\d+|Goal)-(?:([A-Z]{2,3}) (\d+)|(50))\s*\((\d*):(\d{2})\)")
DR=re.compile(r"^(\d+)\s+(\d*:\d{2})\s+(\d*:\d{2})\s+(\d*:\d{2})\s+(.+?)\s+((?:[A-Z]{2,3} \d+)|50)\s+(\d+)\s+(-?\d+)\s+(-?\d+)\s+(-?\d+)\s+(\d+)\s+(\*\s*)?((?:[A-Z]{2,3} \d+)|50)\s+(.+)$")
POS={'QB','RB','FB','WR','TE','TE/FB','FB/TE','3QB','HB','WR/RS'}
G={key(r):r for r in read(BASE/'out/gates.csv')}
E=C.defaultdict(list)
for w in range(11,17):
 for r in read(BASE/'out'/f'events_w{w}.csv'):E[int(r['week']),r['game']].append(r)
R=C.defaultdict(list)
for r in read(BASE/'out/roster.csv'):R[key(r)].append(r)
provider=C.defaultdict(list)
for f in glob.glob(str(BASE/'raw/players*.json')):
 for a in json.load(open(f)):provider[int(a['week']),a['game'],a['team']].append(a)

def normalized(l,s,end):
 # Reproduce exact V80 coordinate reassembly before source verification.
 detached=re.compile(r"^([1-4]-(?:\d+|Goal)-(?:[A-Z]{2,3} \d+|50))(?:\s+[RPX]\d+)?$")
 for i in range(s+1,end+1):
  v=l.get(i,'')
  inline=re.search(r"([1-4]-(?:\d+|Goal)-(?:[A-Z]{2,3} \d+|50))(?:\s+[RPX]\d+)?$",v)
  if inline and re.match(r"^\(\d*:\d{2}\)",v):l[i]=inline[1]+' '+v[:inline.start()]
 for i in range(s+1,end+1):
  m=detached.match(l.get(i,''))
  if not m:continue
  for j in range(i-1,max(s,i-10),-1):
   if DOWN.search(l.get(j,'')):break
   a=re.search(r"(?:^|Field|Stadium|Dome|Park)\s*(\(\d*:\d{2}\).*)",l.get(j,''))
   if a:l[j]=m[1]+' '+a[1];l[i]='';break
 return l

def ident(g,l,teams,clubs):
 w,game=int(g['week']),g['game']
 i0=next(i for i,v in l.items() if 'Offense Defense Offense Defense' in v)
 isub=next(i for i,v in l.items() if 'Substitutions Substitutions' in v)
 idnp=next(i for i,v in l.items() if 'Did Not Play Did Not Play' in v)
 ina=next(i for i,v in l.items() if 'Not Active Not Active' in v)
 # Actual playtime sources are team-identified; numbers in starter columns independently team-identified.
 records={}
 def put(t,short,pos,num,line,how,starter):
  if pos not in POS and not (how in {'DEFENSE_STARTER_EVENT','DEFENSE_SUBSTITUTE_EVENT'} and any(e['team']==t and short in (e['actor'],e['target']) for e in E[w,game])):return
  pos={'HB':'RB','WR/RS':'WR','3QB':'QB'}.get(pos,pos)
  k=(t,short)
  rec=dict(week=w,game=game,team=t,short=short,position=pos,jersey=num,jersey_source_line=line,identity_proof=how,starter=starter)
  if k in records and records[k]['jersey']!=num:rec['identity_proof']='CONFLICT';rec['jersey']=''
  records[k]=rec
 for i in range(i0+1,isub):
  ms=list(RN.finditer(l.get(i,'')))
  if len(ms)==4:
   for j in [0,1,2,3]:put(teams[j//2],ms[j][3],ms[j][1],int(ms[j][2]),i,'STARTER_COLUMN' if j%2==0 else 'DEFENSE_STARTER_EVENT',1 if j%2==0 else 0)
 # Stitch numbered substitutes across line wraps. In most gamebooks team groups are sorted by jersey.
 sub=' '.join(l.get(i,'') for i in range(isub+1,idnp))
 ms=list(RN.finditer(sub))
 cuts=[j for j in range(1,len(ms)) if int(ms[j][2])<int(ms[j-1][2])]
 rsets={t:{r['short'] for r in R[w,game,t]} for t in teams}
 # Validate the proposed split against actual team-labelled snap rows.
 split_ok=len(cuts)==1 and 10<=cuts[0]<=40 and 10<=len(ms)-cuts[0]<=40
 for j,m in enumerate(ms):
  poss=[t for t in teams if m[3] in rsets[t]]
  if split_ok:
   t=teams[int(j>=cuts[0])]
   how='SUBSTITUTE_SORTED_SPLIT'
  elif len(poss)==1:t=poss[0];how='SUBSTITUTE_UNIQUE_PLAYTIME'
  else:continue
  # provenance line where name appears (number can be on preceding line)
  line=next((i for i in range(isub+1,idnp) if m[3] in l.get(i,'')),isub+1)
  if m[1] not in POS:how='DEFENSE_SUBSTITUTE_EVENT'
  put(t,m[3],m[1],int(m[2]),line,how,0)
 # current actual named roster: preserve missing jersey, identify offensive receiver groups only when
 # source order is offense-first and displayed snap percentage matches independently sourced offensive denominator.
 rows=[]
 for t in teams:
  rr=R[w,game,t]; headers=[i for i,v in l.items() if v.strip()=='Offense Defense Special Teams']
  start=headers[teams.index(t)]+1; stop=headers[1] if t==teams[0] else max(l)+1
  sm=re.compile(r"^("+P+r")\s+([A-Z/]+)\s+(\d+)\s+(\d+)%")
  source_off=[];seen_def=False;denoms=[]
  for i in range(start,stop):
   m=sm.match(l.get(i,''))
   if not m:continue
   if m[2] in {'DE','DT','NT','DL','LB','ILB','OLB','CB','DB','S','FS','SS','EDGE','SAF'}:seen_def=True
   if not seen_def:
    source_off.append((m[1],m[2],int(m[3]),int(m[4]),i))
    if m[2] in {'OL','LT','LG','RT','RG','C','G','T','QB'} and int(m[4])==100:denoms.append(int(m[3]))
  offden=denoms[0] if denoms and len(set(denoms))==1 else None
  of={m[0]:m for m in source_off}
  actual={r['short']:r for r in rr}
  allnames=set(actual)|{n for tt,n in records if tt==t}
  # source participation proven by recorded event even if parsing of snap table fails.
  for e in E[w,game]:
   if e['team']==t:allnames|={n for n in [e['actor'],e['target']] if n}
  for n in sorted(allnames):
   a=actual.get(n);source=records.get((t,n),dict(week=w,game=game,team=t,short=n,position=a['position'] if a else 'UNKNOWN',jersey='',jersey_source_line='',identity_proof='NO_JERSEY',starter=''))
   b=dict(source);b['canonical_short']=canon(t,n)
   en=next((e['actor_name'] if e['actor']==n else e['target_name'] for e in E[w,game] if e['team']==t and n in (e['actor'],e['target'])),n)
   b['player']=a['player'] if a else en
   if t=='ATL' and b['canonical_short']=='Bi.Robinson':b['player']='Bijan Robinson';b['position']='RB'
   if t=='ATL' and b['canonical_short']=='Br.Robinson':b['player']='Brian Robinson Jr.';b['position']='RB'
   if b['position'] not in POS and b['position']!='UNKNOWN':b['position']='UNKNOWN'
   if a and a['position'] in POS:b['position']={'HB':'RB','WR/RS':'WR','3QB':'QB'}.get(a['position'],a['position'])
   if t=='CAR' and n=='T.Etienne' and b['jersey']==23:b['player']='Trevor Etienne';b['position']='RB'
   if t=='NO' and n=='T.Etienne' and b['jersey']==3:b['player']='Travis Etienne';b['position']='RB'
   b['actual_playtime_row']=int(bool(a));b['playtime_source_line']=a['source_line'] if a else ''
   m=of.get(n);valid=bool(m and offden and abs(100*m[2]/offden-m[3])<=0.55 and m[2]<=offden)
   b['offense_snap_count']=m[2] if valid else '';b['offense_snap_pct']=m[3] if valid else '';b['offense_snap_denominator']=offden if valid else ''
   b['source_offense_snap_gate']='OFFENSE_FIRST_GROUP_DENOMINATOR' if valid else 'UNRESOLVED_OR_SPECIAL_TEAMS'
   # Official-state source joins only where archived named match unique.
   pc=[p for p in provider[w,game,t] if person(p['player'])==person(b['player'])]
   pp={str(p.get('official_state','')) for p in pc}
   b['archived_availability']=next(iter(pp)) if len(pp)==1 else ''
   b['archived_provider_offense_snaps']=pc[0]['offensive_snaps'] if len(pc)==1 else ''
   rows.append(b)
 return rows

def derive(g):
 w,game=int(g['week']),g['game'];teams=game.split('-')
 l={int(k):v.replace('A.St. Brown','A.St.Brown') for k,v in g['lines'].items()}
 clubs=l[0].split(' Start Time:')[0].split(' at ');assert len(clubs)==2
 s=int(G[w,game,teams[0]]['pbp_start']);end=int(G[w,game,teams[0]]['pbp_end'])
 zr=next(i for i,v in l.items() if 'RED ZONE EFFICIENCY' in v)
 gr=next(i for i,v in l.items() if 'GOAL TO GO EFFICIENCY' in v)
 rz=[(int(a),int(b)) for a,b in re.findall(r'(\d+)-(\d+)-\d+(?:\.\d+)?%',l[zr])]
 gt=[(int(a),int(b)) for a,b in re.findall(r'(\d+)-(\d+)-\d+(?:\.\d+)?%',l[gr])]
 assert len(rz)==2 and len(gt)==2
 chartend=next(i for i,v in l.items() if 'Ball Possession And Drive Chart' in v)
 chart=C.defaultdict(list);t=None
 for i in range(zr,chartend):
  v=l.get(i,'').strip()
  if v in clubs:t=teams[clubs.index(v)]
  m=DR.match(v)
  if m and t:
   chart[t].append(dict(week=w,game=game,team=t,drive_num=int(m[1]),chart_line=i,start_clock=sec(m[2]),end_clock=sec(m[3]),duration_sec=sec(m[4]),obtained=m[5],start_spot=m[6],chart_plays=int(m[7]),net_yards=int(m[10]),redzone_star=int(bool(m[12])),last_spot=m[13],result=m[14]))
 # Codes independently from scoreboard points, visit/home order, with kickoff drive start spots for cross-check.
 codepairs={tuple(m.groups()) for i,v in l.items() if s<=i<=end and (m:=re.search(r'\b([A-Z]{2,3}) \d+ ([A-Z]{2,3}) \d+,\s*(?:\d+ plays?|Safety)',v))}
 codes=next(iter(codepairs)) if len(codepairs)==1 else ('','')
 codemap=dict(zip(codes,teams)) if len(set(codes))==2 else {}
 # Official drive header times, quarter from source, order matches chart (including same-team consecutive drives).
 q=1;t=None;active=None;headers=C.defaultdict(list);spotrows={}
 l2=normalized(dict(l),s,end)
 for i in range(s+1,end+1):
  v=l2.get(i,'')
  qm=re.search(r'Play By Play (First|Second|Third|Fourth|Overtime|OverTime|Fifth) (?:Quarter|Period)?',v,re.I)
  if qm:q={'first':1,'second':2,'third':3,'fourth':4,'overtime':5,'fifth':5}[qm[1].lower()]
  for j,club in enumerate(clubs):
   ma=re.search(re.escape(club)+r' at (\d*:\d{2})',v)
   if ma:
    t=teams[j];active=dict(team=t,drive_num=len(headers[t])+1,header_line=i,quarter=q,header_clock=sec(ma[1]),rows=[])
    headers[t].append(active);break
  for j,club in enumerate(clubs):
   cm=re.search(re.escape(club)+r' continued\.',v)
   if cm and t!=teams[j]:
    t=teams[j];vnext=l2.get(i+1,'');qm2=re.search(re.escape(club)+r' Q([1-5])-([0-9]*:[0-9]{2})',vnext)
    if qm2:
     active=dict(team=t,drive_num=len(headers[t])+1,header_line=i+1,quarter=int(qm2[1]),header_clock=sec(qm2[2]),rows=[])
     headers[t].append(active)
    else:active=None
  m=DOWN.search(v)
  if m and active:
   dy=int(m[4] or 50);side=m[3] or 'MID';ytg=50 if side=='MID' else 100-dy if codemap.get(side)==t else dy if side in codemap else None
   got=bool(ytg is not None and m[2]!='Goal' and int(m[2])==ytg and ytg<50) or m[2]=='Goal'
   z=dict(team=t,drive_num=active['drive_num'],quarter=q,clock=60*int(m[6] or 0)+int(m[7]),down=int(m[1]),distance=m[2],field_side=side,field_yard=dy,ytg=ytg,gtg=got)
   active['rows'].append(z);spotrows[i]=z
 gates=[];drives=[];enriched=[];ids=ident(g,l,teams,clubs)
 for j,t in enumerate(teams):
  cc=chart[t];hh=headers[t];codes_ok=bool(codemap and set(codemap.values())==set(teams))
  # Independent chart check: kickoff start spots on own side in majority (no assume every kickoff own).
  ko=[d['start_spot'].split()[0] for d in cc if d['obtained']=='Kickoff' and ' ' in d['start_spot']]
  code_kickoff_ok=bool(ko and sum(x==codes[j] for x in ko)>len(ko)/2)
  exact=bool(cc and len(cc)==len(hh) and all(a['drive_num']==b['drive_num'] and a['start_clock']==b['header_clock'] for a,b in zip(cc,hh)))
  rz_star=sum(d['redzone_star'] for d in cc);rz_cross=rz_star==rz[j][1]
  rz_downs=sum(any(x['ytg'] is not None and x['ytg']<20 for x in h['rows']) for h in hh)
  gt_downs=sum(any(x['gtg'] for x in h['rows']) for h in hh)
  ev=[e for e in E[w,game] if e['team']==t];bad=0
  for e in ev:
   a=spotrows.get(int(e['line']));ok=bool(a and a['team']==t and a['quarter']==int(e['quarter']) and a['clock']==int(e['clock_sec']) and a['down']==int(e['down']) and a['distance']==e['distance'] and a['field_side']==e['field_side'] and a['field_yard']==int(e['field_yard']) and a['ytg'] is not None)
   if not ok:bad+=1
   ee=dict(e);ee['field_verified']=int(ok and codes_ok);ee['yards_to_goal']=a['ytg'] if ok else '';ee['goal_to_go']=int(a['gtg']) if ok else '';ee['drive_num']=a['drive_num'] if ok else '';ee['drive_verified']=int(ok and exact);enriched.append(ee)
  for i,h in enumerate(hh):
   d=cc[i] if exact else {}
   drives.append(dict(week=w,game=game,team=t,drive_num=h['drive_num'],header_line=h['header_line'],quarter=h['quarter'],header_clock=h['header_clock'],charted=int(exact),chart_line=d.get('chart_line',''),start_spot=d.get('start_spot',''),chart_plays=d.get('chart_plays',''),net_yards=d.get('net_yards',''),redzone_star=d.get('redzone_star',''),result=d.get('result',''),redzone_down_seen=int(any(x['ytg'] is not None and x['ytg']<20 for x in h['rows'])),goal_to_go_down_seen=int(any(x['gtg'] for x in h['rows'])),down_rows=len(h['rows'])))
  gates.append(dict(week=w,game=game,team=t,source=g['url'],source_code=codes[j],score_code_pairs=len(codepairs),kickoff_code_ok=int(code_kickoff_ok),coordinate_mismatches=bad,coordinate_gate=int(codes_ok and code_kickoff_ok and bad==0),chart_drives=len(cc),pbp_drives=len(hh),drive_clock_gate=int(exact),official_rz_td=rz[j][0],official_rz_drives=rz[j][1],chart_rz_star=rz_star,pbp_rz_down_drives=rz_downs,chart_rz_star_total_gate=int(rz_cross),chart_rz_gate=int(exact and rz_cross),rz_down_gate=int(exact and rz_downs==rz[j][1] and bad==0 and codes_ok and code_kickoff_ok),official_gtg_td=gt[j][0],official_gtg_drives=gt[j][1],pbp_gtg_down_drives=gt_downs,gtg_down_gate=int(exact and gt_downs==gt[j][1] and bad==0 and codes_ok and code_kickoff_ok),rz_stat_line=zr,gtg_stat_line=gr,rush_gate=G[w,game,t]['rush_valid'],pass_gate=G[w,game,t]['pass_valid'],target_gate=G[w,game,t]['target_valid']))
 return gates,drives,enriched,ids

games=sorted([json.load(open(f)) for f in glob.glob(str(BASE/'raw/w*.json'))],key=lambda g:(int(g['week']),g['game']))
gates=[];drives=[];events=[];ids=[];errors=[]
for g in games:
 try:
  a,b,c,d=derive(g);gates+=a;drives+=b;events+=c;ids+=d
 except Exception as ex:errors.append((g['week'],g['game'],repr(ex)))
# Validate source code mappings across independently chart-corroborated games.
verified=C.defaultdict(set)
for r in gates:
 if r['kickoff_code_ok'] and r['score_code_pairs']==1:verified[r['source_code']].add(r['team'])
for r in gates:
 r['repeated_code_gate']=int(verified.get(r['source_code'])=={r['team']})
 r['coordinate_gate']=int(r['score_code_pairs']==1 and r['repeated_code_gate'] and r['coordinate_mismatches']==0)
 r['rz_down_gate']=int(r['drive_clock_gate'] and r['pbp_rz_down_drives']==r['official_rz_drives'] and r['coordinate_gate'])
 r['gtg_down_gate']=int(r['drive_clock_gate'] and r['pbp_gtg_down_drives']==r['official_gtg_drives'] and r['coordinate_gate'])
gg={key(r):r for r in gates}
for e in events:e['field_verified']*=gg[key(e)]['repeated_code_gate']
# Explicit canonical jersey key: same team+number+stable source surname and initial; check name conflicts across weeks.
# Source names differ by extra letters (Bijan/Brian), so canonical shortened name retained separately.
groups=C.defaultdict(list)
for r in ids:
 if r['jersey']!='':groups[r['team'],r['jersey'],r['canonical_short']].append(r)
collisions=C.defaultdict(set)
for r in ids:
 if r['jersey']!='':collisions[(r['week'],r['game'],r['team'],r['jersey'])].add(r['canonical_short'])
for r in ids:
 a=groups.get((r['team'],r['jersey'],r['canonical_short']),[])
 full={person(x['player']) for x in a if x['player']!=x['short']}
 r['identity_gate']='JERSEY_SHORT_CORROBORATED' if a and len(full)<=1 and r['identity_proof']!='CONFLICT' and len(collisions[(r['week'],r['game'],r['team'],r['jersey'])])==1 else 'IDENTITY_UNRESOLVED'
 r['identity_key']=f"{r['team']}:{r['jersey']}:{r['canonical_short']}" if r['identity_gate']=='JERSEY_SHORT_CORROBORATED' else ''
 r['same_jersey_short_observations']=len(a)
write('source_gates.csv',gates);write('drives.csv',drives);write('identity_roster.csv',ids)
# Compact coordinate/drive overlay only: V80 exact event ledger remains canonical.
write('event_coordinates.csv',[{k:e[k] for k in ['week','game','team','line','field_verified','yards_to_goal','goal_to_go','drive_num','drive_verified']} for e in events])
json.dump(errors,open(O/'source_errors.json','w'))
print('games',len(gates)//2,'errors',errors,'drives',len(drives),'events',len(events),'identities',len(ids))
for k in ('coordinate_gate','drive_clock_gate','chart_rz_gate','rz_down_gate','gtg_down_gate'):print(k,sum(r[k] for r in gates),'/',len(gates))
print(C.Counter(r['identity_gate'] for r in ids));print(C.Counter(r['source_offense_snap_gate'] for r in ids))
