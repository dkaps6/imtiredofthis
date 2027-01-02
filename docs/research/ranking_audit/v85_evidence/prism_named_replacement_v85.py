"""V85 full-field named replacement evidence, no rankings, production modifications, or bets.
Usage: python v85/prism_named_replacement_v85.py [prepare|freeze|grade|all] [workspace_root]
"""
import csv,json,glob,re,collections,math,statistics,hashlib,sys,unicodedata
from pathlib import Path
r=Path(sys.argv[2] if len(sys.argv)>2 else '.');o=r/'v85/out';o.mkdir(exist_ok=True)
mode=sys.argv[1] if len(sys.argv)>1 else 'all'
def rd(p):return list(csv.DictReader(open(p,encoding='utf-8-sig')))
def wr(p,a):
 if not a:raise ValueError('empty '+p)
 with open(o/p,'w',newline='',encoding='utf8') as f:
  w=csv.DictWriter(f,fieldnames=list(a[0]),lineterminator='\n');w.writeheader();w.writerows(a)
def n(x):
 try:return float(x)
 except (TypeError,ValueError):return math.nan
def v(x):return math.isfinite(x)
def f(x):return x if v(x) else ''
def d(a,b):return a/b if v(a) and v(b) and b>0 else math.nan
def tr(x):return str(x).lower() in ('true','1')
def norm(s):
 s=unicodedata.normalize('NFKD',str(s)).lower();s=re.sub(r'\b(jr|sr|iii|ii|iv)\.?$','',s).strip();return re.sub('[^a-z0-9]','',s)
SCOPE={'RB','WR','TE','FB','TE/FB','FB/TE'}
POS=SCOPE|{'QB'}
G={(int(z['week']),z['team']):z for z in rd(r/'v81/out/source_gates.csv')}
sched=collections.defaultdict(list)
for w,t in G:sched[t].append(w)
for t in sched:sched[t].sort()
R={(int(z['week']),z['team'],z['identity_key']):z for z in rd(r/'v81/out/identity_roster.csv') if z['identity_gate']=='JERSEY_SHORT_CORROBORATED'}
V83={(int(z['week']),z['team'],z['player_key']):z for z in rd(r/'v83/out/full_official_field.csv')}
keys=collections.defaultdict(set);history=collections.defaultdict(list);idmap=collections.defaultdict(set)
for (w,t,k),z in R.items():
 keys[t].add(k);history[t,k].append((w,z));idmap[t,z['jersey'],z['canonical_short']].add(k)
for x in history.values():x.sort(key=lambda q:q[0])
def prev(w,t):return [j for j in sched[t] if j<w]
def pname(w,t,k):
 a=[z['player'] for j,z in history[t,k] if j<w];return a[-1] if a else ''
def ppos(w,t,k):
 a=[z['position'] for j,z in history[t,k] if j<w];return a[-1] if a else ''
def name_at(w,t,k):return R.get((w,t,k),{}).get('player') or pname(w+1,t,k) or k.split(':')[-1]
# Exact official pool and named count. Positive/zero named ledger only; zero on unlisted identities only if exact official gamebook inactive.
C={};pool={};by=collections.defaultdict(dict);ctx={}
for w in range(11,17):
 for z in rd(r/f'v81/out/named_context_w{w}.csv'):
  m=z['market'];t=z['team'];k=z['player_key'];c,b=n(z['all']),n(z['all_pool'])
  if m in ('target','rush') and tr(G[w,t][m+'_gate']) and z['identity_gate']=='JERSEY_SHORT_CORROBORATED' and v(c) and v(b) and b>0:
   C[w,t,m,k]=c;pool[w,t,m]=b;by[w,t,m][k]=c;ctx[w,t,m,k]=z
# Exact pair and dominant actual QB context.
Q={(int(z['week']),z['team']):z['dominant_qb'] for z in rd(r/'v84/out_extended/qb_pair_mass.csv') if tr(z['receiver_mass_exact'])}
typeprof={(int(z['week']),z['team'],z['player_key']):z for z in rd(r/'v84/out_extended/named_target_type_profiles.csv')}
# 90 gamebooks: official inactive list order is away/home with jersey reset; no IR assumptions.
REG=re.compile(r"([A-Z0-9][A-Z/0-9]{0,5})\s+(\d{1,2})\s+([A-Za-z][A-Za-z0-9'’\-]*(?:\.[A-Za-z0-9'’\-]+)+)")
inactive={};irows=[];igames=[]
for path in sorted((r/'v80/raw').glob('w*.json')):
 z=json.load(open(path));w=int(z['week']);game=z['game'];teams=game.split('-');L={int(k):q for k,q in z['lines'].items()}
 a=[j for j,x in L.items() if 'Not Active Not Active' in x]
 if len(a)!=1:
  igames.append(dict(week=w,game=game,entries=0,split_gate='HEADER_UNRESOLVED',known_identity=0,identity_conflicts=0,source=z['url']));continue
 a=a[0];end=next((j for j in range(a+1,a+25) if 'Team Qtr Time Play Description' in L.get(j,'')),None)
 if not end:
  igames.append(dict(week=w,game=game,entries=0,split_gate='END_UNRESOLVED',known_identity=0,identity_conflicts=0,source=z['url']));continue
 ms=list(REG.finditer(' '.join(L.get(j,'') for j in range(a+1,end))))
 nums=[int(x[2]) for x in ms];cuts=[j for j in range(1,len(nums)) if nums[j]<nums[j-1]]
 split=len(cuts)==1 and 1<=cuts[0]<len(ms)
 local=[];conflicts=0
 for idx,x in enumerate(ms):
  p,no,short=x[1],x[2],x[3];t=teams[int(idx>=cuts[0])] if split else ''
  kk=idmap[t,no,short] if t else set()
  k=next(iter(kk)) if len(kk)==1 else ''
  other=teams[1-teams.index(t)] if t else ''
  # Independent prior-or-later actual jersey/name evidence is postgame identity validation only.
  # If current participant has offense/target evidence conflict fail; no inactivity imputation.
  contrad=bool(k and ((w,t,k) in R and (n(R[w,t,k]['offense_snap_count'])>0 or any(C.get((w,t,m,k),0)>0 for m in ('target','rush')))))
  if not k and t and idmap[other,no,short]:contrad=True
  if contrad:conflicts+=1
  ln=next((j for j in range(a+1,end) if short in L.get(j,'')),a)
  local.append(dict(week=w,game=game,team=t,source_pos=p,jersey=no,short=short,player_key=k,player=name_at(w,t,k) if k else '',gate='KNOWN_TEAM_JERSEY_SHORT' if k and not contrad else 'CONFLICT' if contrad else 'UNRESOLVED_FULL_IDENTITY',source_line=ln,source_url=z['url'],prior_identity=int(bool(k and pname(w,t,k)))))
 status='UNIQUE_JERSEY_RESET_NO_IDENTITY_CONFLICT' if split and not conflicts else 'SPLIT_OR_IDENTITY_CONFLICT'
 igames.append(dict(week=w,game=game,entries=len(ms),split_gate=status,known_identity=sum(bool(x['player_key']) for x in local),identity_conflicts=conflicts,source=z['url']))
 for x in local:
  x['split_gate']=status
  if status=='UNIQUE_JERSEY_RESET_NO_IDENTITY_CONFLICT' and x['gate']=='KNOWN_TEAM_JERSEY_SHORT':inactive[w,x['team'],x['player_key']]=x
  irows.append(x)
def count(w,t,m,k):
 if (w,t,m) not in pool:return math.nan
 if (w,t,m,k) in C:return C[w,t,m,k]
 if (w,t,k) in inactive:return 0.
 return math.nan
def snaps(w,t,k):return n(R.get((w,t,k),{}).get('offense_snap_count'))
def present(w,t,k):return v(snaps(w,t,k)) and snaps(w,t,k)>0
def observed_state(w,t,k):
 if (w,t,k) in inactive:return 'CONFIRMED_NOT_ACTIVE'
 if present(w,t,k):return 'POSITIVE_OFFICIAL_OFFENSE_SNAPS'
 return 'PARTICIPATION_UNRESOLVED'
def total(w,t,m,kset):
 a=[count(w,t,m,k) for k in kset]
 return sum(a) if all(v(x) for x in a) else math.nan
def rate(ww,t,m,k):
 if not ww:return math.nan
 aa=[count(j,t,m,k) for j in ww];bb=[pool.get((j,t,m),math.nan) for j in ww]
 return d(sum(aa),sum(bb)) if all(v(x) for x in aa+bb) else math.nan
# Archived source before kickoff; verify existing V69 hashes plus manifest V10.
times={(int(z['week']),z['team']):z for z in rd(r/'v84/out_extended/timestamp_reconciliation.csv')}
hz={(z['source_run'],z['file']):z['sha256'] for z in rd(r/'v83/out/v69_input_hashes.csv')}
vm=json.load(open(r/'v84/inputs/v10_role_archive/manifest.json'));hz['51207874146','form.csv']=vm['files']['data/player_form_consensus.csv']['sha256_raw'];hz['51207874146','inj.csv']=vm['files']['data/injuries.csv']['sha256_raw']
def path(run,fn):return r/'v84/inputs/v10_role_archive'/fn if run=='51207874146' else r/'v69'/run/fn
F=collections.defaultdict(list);I=collections.defaultdict(list);T={}
for run in sorted(set(z['source_run'] for z in times.values())):
 assert all(hashlib.sha256(path(run,fn).read_bytes()).hexdigest()==hz[run,fn] for fn in ('form.csv','inj.csv'))
 for z in rd(path(run,'form.csv')):
  wt=int(z['week']),z['team']
  if z['season']=='2026' and wt in times and times[wt]['source_run']==run and z['opponent']==next(x for x in G[wt]['game'].split('-') if x!=wt[1]):F[wt+(norm(z['player']),)].append(z)
 for z in rd(path(run,'inj.csv')):
  wt=int(z['week']),z['team']
  if z['season']=='2026' and wt in times and times[wt]['source_run']==run:I[wt+(norm(z['player']),)].append(z)
def role_report(w,t,k,prior=True):
 name=pname(w,t,k) if prior else name_at(w,t,k)
 nm=norm(name);a=F[w,t,nm];rr=a[0]['role'] if len(a)==1 else ''
 h=I[w,t,nm];rn=times[w,t]['source_run']
 if rn=='51207874146':return rr,'HEADER_ONLY_INJURY_ARCHIVE','','',''
 if not h:return rr,'NO_NAMED_REPORT_NOT_CLEARANCE','','',''
 h=[x for x in h if x['report_date'] and x['report_date'][:10]<=times[w,t]['artifact_created_utc'][:10]]
 if not h:return rr,'REPORT_DATE_UNRESOLVED','','',''
 date=max(x['report_date'] for x in h);h=[x for x in h if x['report_date']==date]
 so='|'.join(sorted({x['status'] for x in h if x['status']}|{x['designation'] for x in h if x['designation']}));pr='|'.join(sorted({x['practice_status'] for x in h if x['practice_status']}))
 st=so.lower()
 if re.search(r'\bout\b|\binactive\b|injured reserve',st):q='OUT'
 elif 'doubtful' in st:q='DOUBTFUL'
 elif 'questionable' in st or 'limited' in pr.lower() or 'did not participate' in pr.lower():q='LIMITED_OR_QUESTIONABLE'
 elif 'full participation' in pr.lower() and not so:q='FULL_PRACTICE_ONLY'
 else:q='OTHER_OR_UNCLEAR'
 return rr,q,so,pr,date
prior_keys={(w,t):sorted(k for k in keys[t] if pname(w,t,k)) for w,t in G}
def expected_qb(w,t):
 a=[x[0]['player'] for key,x in F.items() if key[:2]==(w,t) and len(x)==1 and x[0]['role']=='QB1']; 
 if len(a)!=1:return ''
 b=[k for k in prior_keys[w,t] if ppos(w,t,k)=='QB' and norm(pname(w,t,k))==norm(a[0])]
 return b[0] if len(b)==1 else ''
# Reconstruct source-native positive route exposure with separately proven official zero.
# Prior RotoWire exact-pair gate preserved; recovered alternative scope only.
RW=rd(r/'v82/out/route_access_inventory.csv');raw=collections.defaultdict(list)
for p in (r/'v82/inputs').glob('*route_target_reconciliation*'):
 for z in rd(p):raw[int(z['week']),z['team'],norm(z['player'])].append(z)
recover=[];zero={};old={}
for z in RW:
 w,t=int(z['week']),z['team'];k=z['player_key'];a=n(z['routes']);ss=n(z['provider_snaps']);os=n(z['official_snaps']); c=count(w,t,'target',k) if k else math.nan
 if z['gate'] in ('QUALIFIED','SNAP_DENOMINATOR_DISAGREES') and v(c) and v(a) and a>0 and c>0 and c<=a:old[w,t,k]=(a,c,z)
 if not k or z['position'] not in SCOPE or c!=0 or not v(os) or os<=0:continue
 # Exact name/team/week in original archive AND source url, native snaps/routes on both rows.
 match=[x for x in raw[w,t,norm(z['player'])] if x['source_url']==z['source_url'] and n(x['routes'])==a and n(x['offensive_snaps'])==ss] if v(a) else []
 orig=match[0] if len(match)==1 else {}
 good=bool(orig) and tr(orig.get('route_valid','')) and tr(orig.get('exact_named_route_target_pair','')) and n(orig.get('official_targets'))==0 and orig.get('targets_reported','')=='' and v(ss) and 0<a<=ss and (w,t,k) in R and C.get((w,t,'target',k))==0
 gate='RECOVERED_NATIVE_ROUTE_OFFICIAL_ZERO' if good else 'SOURCE_OR_IDENTITY_BLOCK'
 rr=dict(week=w,team=t,player=z['player'],player_key=k,position=z['position'],original_v82_gate=z['gate'],routes=f(a),provider_snaps=f(ss),official_snaps=f(os),provider_target_field=z['provider_targets'],official_targets=c,source_line=orig.get('source_line',''),original_route_valid=orig.get('route_valid',''),original_exact_pair=orig.get('exact_named_route_target_pair',''),original_official_targets=orig.get('official_targets',''),original_source_matches=len(match),source_url=z['source_url'],official_source=z['official_source'],snap_scope='EXACT_OFFICIAL' if ss==os else 'NATIVE_ONLY',gate=gate)
 recover.append(rr)
 if good:zero[w,t,k]=(a,0.,z)
PFF={(int(z['week']),z['team'],z['player_key']):z for z in rd(r/'v83/out/public_assignment_reconciled.csv') if z['assignment_gate']=='QUALIFIED_EXACT_OFFICIAL_SNAP'}
def access(w,t,k,m):
 a=PFF.get((w,t,k),{});c=count(w,t,m,k)
 if m=='target':
  b=old.get((w,t,k)) or zero.get((w,t,k))
  return (f(n(a.get('receive'))) if a and a.get('target_gate')=='QUALIFIED_OFFICIAL_OPPORTUNITY' and n(a['target_count'])==c else '',b[0] if b else '', 'RECOVERED_OFFICIAL_ZERO' if (w,t,k) in zero else 'PRIOR_RW_QUALIFIED' if b else '')
 return (f(n(a.get('rush'))) if a and a.get('rush_gate')=='QUALIFIED_OFFICIAL_OPPORTUNITY' and n(a['rush_count'])==c else '', '', '')
# Direct target-type overlap prior only, no position rate.
TYPES=['short_left','short_middle','short_right','deep_left','deep_middle','deep_right']
def types(ww,t,k):
 a=collections.Counter();tot=0
 for j in ww:
  c=count(j,t,'target',k);z=typeprof.get((j,t,k))
  if not v(c):return None
  if c==0:continue
  if not z or n(z['targets'])!=c or n(z['known_depth_direction'])!=c:return None
  for typ in TYPES:a[typ]+=int(z[typ])
  tot+=int(c)
 return [a[x]/tot for x in TYPES] if tot else None
def overlap(a,b):return sum(min(x,y) for x,y in zip(a,b)) if a and b else math.nan
def group_types(ww,t,anchors):
 x=collections.Counter();tot=0
 for j in ww:
  for k in anchors:
   c=count(j,t,'target',k);z=typeprof.get((j,t,k))
   if not v(c):return None
   if c==0:continue
   if not z or n(z['targets'])!=c or n(z['known_depth_direction'])!=c:return None
   tot+=int(c)
   for typ in TYPES:x[typ]+=int(z[typ])
 return [x[k]/tot for k in TYPES] if tot else None
# Primary and all-field role reports for every historical known identity, including unqualified sources.
if mode in ('prepare','all'):
 wr('official_inactive_entries.csv',irows);wr('inactive_game_gates.csv',igames);wr('zero_route_recovery.csv',recover)
 roles=[]
 for w,t in sorted(G):
  for k in prior_keys[w,t]:
   rr,h,so,pr,date=role_report(w,t,k);name=pname(w,t,k)
   roles.append(dict(week=w,game=G[w,t]['game'],team=t,player=name,player_key=k,position=ppos(w,t,k),pregame_role=rr,pregame_report=h,status=so,practice=pr,report_date=date,run=times[w,t]['source_run'],artifact_created=times[w,t]['artifact_created_utc'],actual_start=times[w,t]['actual_start_utc'],actual_state=observed_state(w,t,k),actual_inactive_source=inactive.get((w,t,k),{}).get('source_url',''),actual_offense_snaps=f(snaps(w,t,k)),exact_current_targets=f(count(w,t,'target',k)),exact_current_carries=f(count(w,t,'rush',k))))
 wr('full_historical_identity_state.csv',roles)
 print('games',collections.Counter(z['split_gate'] for z in igames),'inactive entries',len(irows),'identity qualified',len(inactive),'skills',sum(z['source_pos'] in POS for z in inactive.values()))
 print('zero routes',len(recover),len(zero),'strict exact official snaps',sum(z['gate']=='RECOVERED_NATIVE_ROUTE_OFFICIAL_ZERO' and z['snap_scope']=='EXACT_OFFICIAL' for z in recover),'native original positives',len(old))
# Freeze only prior-present or prior-absent evidence and CURRENT archived report, never current actual roster or inactive list.
if mode in ('freeze','all'):
 frozen=[];cases=[];blocked=[];returnrows=[]
 for w,t in sorted(G):
  if w<13:continue
  pp=prev(w,t);ww=pp[-2:];h4=pp[-4:]
  if len(ww)<2:continue
  exp=expected_qb(w,t)
  # Named current report OUT (doubtful separately retained as scenario), any exact positive opportunities in last four.
  for m in ('target','rush'):
   if any((j,t,m) not in pool for j in ww):continue
   candidates=[k for k in prior_keys[w,t] if ppos(w,t,k) in SCOPE]
   reported=[]
   for k in prior_keys[w,t]:
    if ppos(w,t,k) not in POS:continue
    ro,st,so,pr,da=role_report(w,t,k)
    if st not in ('OUT','DOUBTFUL'):continue
    known=[count(j,t,m,k) for j in h4];positive=sum(x for x in known if v(x))
    # QB absence belongs in QB lineage for receiving, do not treat his own tiny target pool as receiver role.
    if ppos(w,t,k)=='QB':continue
    reported.append((k,st,positive,ro,da))
   anchors=[k for k,st,c,ro,da in reported if st=='OUT' and c>0]
   doubts=[k for k,st,c,ro,da in reported if st=='DOUBTFUL' and c>0]
   if anchors or doubts:
    cases.append(dict(week=w,game=G[w,t]['game'],team=t,market=m,anchor_keys='|'.join(anchors),anchor_names='|'.join(pname(w,t,k) for k in anchors),doubtful_keys='|'.join(doubts),doubtful_names='|'.join(pname(w,t,k) for k in doubts),all_reported_peer_anchors='|'.join(k+':'+st+':'+str(c) for k,st,c,_,_ in reported),prior_weeks='|'.join(map(str,ww)),expected_qb=exp,artifact_run=times[w,t]['source_run']))
   if not anchors:continue # doubtful is not automatic absence scenario forecast
   atype=group_types(ww,t,anchors) if m=='target' else None
   comparable=[j for j in h4 if all((j,t,k) in inactive for k in anchors) and (j,t,m) in pool]
   presentgames=[j for j in h4 if all(present(j,t,k) for k in anchors) and (j,t,m) in pool]
   anchor_base=total(ww[0],t,m,anchors)+total(ww[1],t,m,anchors)
   for k in candidates:
    if k in anchors:continue
    ro,hs,so,pr,da=role_report(w,t,k)
    a=rate(ww,t,m,k)
    if not v(a):
     blocked.append(dict(week=w,team=t,market=m,player=pname(w,t,k),player_key=k,anchor_keys='|'.join(anchors),reason='PRIOR_TWO_NAMED_COUNT_OR_TEAM_POOL_UNAVAILABLE',pregame_role=ro,pregame_report=hs));continue
    # use past official positive offense snaps as grade-compatible participation (not presumed full health)
    ab=[j for j in comparable if present(j,t,k) and v(count(j,t,m,k))]
    prg=[j for j in presentgames if present(j,t,k) and v(count(j,t,m,k))]
    # strict role and expected QB, all current anchor inactive historical, nonadverse own prior report; latest two prior same regime.
    st=[j for j in ab if exp and Q.get((j,t))==exp and ro and role_report(j,t,k,False)[0]==ro and hs not in ('OUT','DOUBTFUL','LIMITED_OR_QUESTIONABLE','OTHER_OR_UNCLEAR','REPORT_DATE_UNRESOLVED','HEADER_ONLY_INJURY_ARCHIVE') and role_report(j,t,k,False)[1] not in ('OUT','DOUBTFUL','LIMITED_OR_QUESTIONABLE','OTHER_OR_UNCLEAR','REPORT_DATE_UNRESOLVED','HEADER_ONLY_INJURY_ARCHIVE')]
    # two-history minimum primary; one-history exploratory distinct; never automatically applied to production.
    ab1=ab[-2:];st2=st[-2:]
    frozen.append(dict(week=w,team=t,game=G[w,t]['game'],market=m,player=pname(w,t,k),player_key=k,position=ppos(w,t,k),anchor_keys='|'.join(anchors),anchor_names='|'.join(pname(w,t,j) for j in anchors),doubtful_keys='|'.join(doubts),expected_qb=exp,pregame_role=ro,pregame_report=hs,source_run=times[w,t]['source_run'],prior_weeks='|'.join(map(str,ww)),prior_count_older=count(ww[0],t,m,k),prior_count_latest=count(ww[1],t,m,k),prior_pool_older=pool[ww[0],t,m],prior_pool_latest=pool[ww[1],t,m],baseline_share=a,anchor_baseline_share=f(d(anchor_base,sum(pool[j,t,m] for j in ww))),historical_same_absence_weeks='|'.join(map(str,ab)),historical_same_absence_n=len(ab),historical_present_weeks='|'.join(map(str,prg)),historical_present_n=len(prg),history_absent_share=f(rate(ab1,t,m,k)),history_present_share=f(rate(prg[-2:],t,m,k)),one_or_two_match_share=rate(ab1,t,m,k) if ab1 else a,two_match_share=rate(ab1,t,m,k) if len(ab1)==2 else a,strict_same_role_qb_weeks='|'.join(map(str,st)),strict_n=len(st),strict_two_share=rate(st2,t,m,k) if len(st2)==2 else a,prior_pass_type_overlap=f(overlap(types(ww,t,k),atype)) if m=='target' else '',prior_flags='|'.join(sorted(set(y for j in ww for y in V83.get((j,t,k),{}).get('prior_flag_dimensions','').split('|') if y))),limit='RETROSPECTIVE_PRIOR_ONLY_OUT_SCENARIO_NO_AUTOMATIC_TRANSFER'))
   # Return tests separately below.
  # All named same-team current full-practice after prior official inactive: no actual return used at freeze.
  for a in prior_keys[w,t]:
   if ppos(w,t,a) not in SCOPE or (ww[-1],t,a) not in inactive:continue
   rr,hs,*_=role_report(w,t,a)
   if hs!='FULL_PRACTICE_ONLY' or not rr:continue
   for m in ('target','rush'):
    if not any(v(count(j,t,m,a)) and count(j,t,m,a)>0 for j in h4):continue
    for k in prior_keys[w,t]:
     if k==a or ppos(w,t,k) not in SCOPE:continue
     bas=rate(ww,t,m,k)
     if not v(bas):continue
     ab=[j for j in h4 if (j,t,a) in inactive and present(j,t,k) and v(count(j,t,m,k))]
     prg=[j for j in h4 if present(j,t,a) and present(j,t,k) and v(count(j,t,m,k))]
     if not ab or not prg:continue
     returnrows.append(dict(week=w,team=t,game=G[w,t]['game'],market=m,player=pname(w,t,k),player_key=k,return_key=a,return_player=pname(w,t,a),return_archived_role=rr,return_report=hs,prior_weeks='|'.join(map(str,ww)),prior_absent_weeks='|'.join(map(str,ab)),prior_present_weeks='|'.join(map(str,prg)),baseline_share=bas,prior_absent_share=rate(ab[-2:],t,m,k),prior_present_share=rate(prg[-2:],t,m,k),limit='FULL_PRACTICE_NOT_CONFIRMED_ACTUAL_RETURN'))
 wr('frozen_vacancy_cases.csv',cases);wr('frozen_named_replacements.csv',frozen);wr('prior_blocks.csv',blocked)
 if returnrows:wr('frozen_return_cases.csv',returnrows)
 print('cases',len(cases),'frozen',len(frozen),'blocked',len(blocked),'one+',sum(x['historical_same_absence_n']>0 for x in frozen),'two+',sum(x['historical_same_absence_n']>=2 for x in frozen),'strict two+',sum(x['strict_n']>=2 for x in frozen),'return',len(returnrows),'sha',hashlib.sha256((o/'frozen_named_replacements.csv').read_bytes()).hexdigest())
# Independent grade and finite mass forensic, no automatic marginal reallocation.
if mode in ('grade','all'):
 rows=rd(o/'frozen_named_replacements.csv');grades=[];unknown=[]
 for z in rows:
  w,t,m,k=int(z['week']),z['team'],z['market'],z['player_key'];a=z['anchor_keys'].split('|');c=count(w,t,m,k);b=pool.get((w,t,m),math.nan);s=d(c,b)
  if not v(s):
   unknown.append(dict(week=w,team=t,market=m,player=z['player'],player_key=k,anchor_keys=z['anchor_keys'],reason='CURRENT_EXACT_NAMED_COUNT_OR_POOL_BLOCK'));continue
  ww=[int(x) for x in z['prior_weeks'].split('|')];pff,rw,rs=access(w,t,k,m);pa=[access(j,t,k,m) for j in ww]
  # prior own snap and assignment access separate from opportunity. All official count zero for confirmed inactive postgame only.
  act='ALL_CONFIRMED_NOT_ACTIVE' if all((w,t,j) in inactive for j in a) else 'SOME_POSITIVE_OFFENSE_SNAPS' if any(present(w,t,j) for j in a) else 'ANCHOR_ABSENCE_UNRESOLVED'
  ptype=types([w],t,k) if m=='target' else None;at=group_types(ww,t,a) if m=='target' else None
  P=n(z['prior_pool_older'])+n(z['prior_pool_latest']);bc=n(z['baseline_share']);pred=n(z['one_or_two_match_share'])
  bs=n(z['baseline_share']);be=abs(bs-s);ae=abs(pred-s)
  grades.append(dict(**z,actual_n=c,actual_pool=b,actual_share=s,actual_share_delta=s-bs,actual_anchor_state=act,actual_anchor_share=f(d(total(w,t,m,a),b)),actual_candidate_state=observed_state(w,t,k),actual_qb=Q.get((w,t),''),actual_qb_expected_match=int(bool(z['expected_qb']) and Q.get((w,t))==z['expected_qb']),actual_offense_snaps=f(snaps(w,t,k)),prior_snaps_older=f(snaps(ww[0],t,k)),prior_snaps_latest=f(snaps(ww[1],t,k)),baseline_error=be,one_or_two_error=ae,two_match_error=abs(n(z['two_match_share'])-s),strict_two_error=abs(n(z['strict_two_share'])-s),prior_pff_access_older=pa[0][0],prior_pff_access_latest=pa[1][0],actual_pff_access=pff,prior_rw_routes_older=pa[0][1],prior_rw_routes_latest=pa[1][1],actual_rw_routes=rw,actual_rw_scope=rs,actual_overlap_with_prior_vacancy_type=f(overlap(ptype,at)),actual_source=G[w,t]['source'],actual_health='NOT_CLEARED'))
 wr('graded_named_replacements.csv',grades);wr('current_blocks.csv',unknown)
 # Independent mass proof per actual confirmed absence: compare ALL named recipients/carries within common denominator.
 mass=[];full=[]
 for z in rd(o/'frozen_vacancy_cases.csv'):
  if not z['anchor_keys']:continue
  w,t,m=int(z['week']),z['team'],z['market'];a=z['anchor_keys'].split('|');ww=[int(s) for s in z['prior_weeks'].split('|')]
  if not all((w,t,k) in inactive for k in a) or (w,t,m) not in pool:continue
  pb=sum(pool[j,t,m] for j in ww);cb=pool[w,t,m]
  kk=sorted(set().union(*(set(by[j,t,m]) for j in ww+[w]),set(a)));pcommon=ccommon=0;rr=[]
  for k in kk:
   x=rate(ww,t,m,k);y=d(count(w,t,m,k),cb);known=v(x) and v(y)
   if known:pcommon+=x;ccommon+=y
   rrow=dict(week=w,game=z['game'],team=t,market=m,player=name_at(w,t,k),player_key=k,is_anchor=int(k in a),prior_share=f(x),actual_share=f(y),share_delta=f(y-x),comparable=int(known),actual_count=f(count(w,t,m,k)),prior_count_older=f(count(ww[0],t,m,k)),prior_count_latest=f(count(ww[1],t,m,k)),prior_pool=pb,actual_pool=cb,actual_state=observed_state(w,t,k),actual_qb=Q.get((w,t),''),source=G[w,t]['source'])
   rr.append(rrow);full.append(rrow)
  assert pcommon<=1+1e-9 and ccommon<=1+1e-9
  ap=sum(n(x['prior_share']) for x in rr if x['is_anchor'] and x['comparable']);an=sum(x['comparable'] for x in rr if x['is_anchor'])
  gains=sorted([x for x in rr if x['comparable'] and not x['is_anchor'] and n(x['share_delta'])>0],key=lambda x:-n(x['share_delta']))
  mass.append(dict(week=w,game=z['game'],team=t,market=m,anchors=z['anchor_names'],n_anchors=len(a),n_comparable_anchors=an,common_prior_share=pcommon,common_actual_share=ccommon,prior_residual=1-pcommon,actual_residual=1-ccommon,mass_delta_check=(ccommon-pcommon)+(1-ccommon)-(1-pcommon),known_vacated_share=ap,n_comparable=sum(x['comparable'] for x in rr),largest_positive_shifts='|'.join(x['player']+':'+str(round(n(x['share_delta'])*100,2))+'pp' for x in gains[:5]),actual_qb=Q.get((w,t),''),source=G[w,t]['source']))
 wr('confirmed_vacancy_mass.csv',mass);wr('confirmed_vacancy_full_field.csv',full)
 def summary(rows,label,m):
  def mean(c):return statistics.mean(n(x[c]) for x in rows) if rows else ''
  def bw(c):
   a=[n(x[c])-n(x['baseline_error']) for x in rows];return '|'.join(str(sum(fn(x) for x in a)) for fn in (lambda x:x<-1e-10,lambda x:x>1e-10,lambda x:abs(x)<=1e-10))
  return dict(market=m,cohort=label,n=len(rows),unique_players=len({x['player_key'] for x in rows}),unique_team_games=len({(x['week'],x['team']) for x in rows}),baseline=mean('baseline_error'),one_or_two=mean('one_or_two_error'),two_match=mean('two_match_error'),strict_two=mean('strict_two_error'),one_or_two_better_worse_ties=bw('one_or_two_error'),two_better_worse_ties=bw('two_match_error'),strict_better_worse_ties=bw('strict_two_error'))
 sums=[]
 for m in ('target','rush'):
  a=[x for x in grades if x['market']==m];confirmed=[x for x in a if x['actual_anchor_state']=='ALL_CONFIRMED_NOT_ACTIVE'];p=[x for x in confirmed if x['actual_candidate_state']=='POSITIVE_OFFICIAL_OFFENSE_SNAPS']
  for lab,z in [('ALL_PREGAME_OUT_SCENARIOS',a),('ALL_CONFIRMED_POSTGAME',confirmed),('CONFIRMED_CANDIDATE_POSITIVE_SNAPS',p),('CONFIRMED_ONE_OR_MORE_HISTORY',[x for x in p if int(x['historical_same_absence_n'])>=1]),('CONFIRMED_TWO_HISTORY',[x for x in p if int(x['historical_same_absence_n'])>=2]),('CONFIRMED_STRICT_TWO',[x for x in p if int(x['strict_n'])>=2]),('CONFIRMED_EXPECTED_QB_ACTUAL_MATCH',[x for x in p if x['actual_qb_expected_match']==1])]+[(f'CONFIRMED_W{w}',[x for x in p if int(x['week'])==w]) for w in range(13,17)]:
   if z:sums.append(summary(z,lab,m))
 wr('paired_summary.csv',sums)
 ret=[]
 if (o/'frozen_return_cases.csv').exists():
  for z in rd(o/'frozen_return_cases.csv'):
   w,t,m,k=int(z['week']),z['team'],z['market'],z['player_key'];a=z['return_key'];c=count(w,t,m,k);s=d(c,pool.get((w,t,m),math.nan))
   if not v(s):continue
   ret.append(dict(**z,actual_return=int(present(w,t,a)),actual_return_snaps=f(snaps(w,t,a)),actual_share=s,actual_candidate_state=observed_state(w,t,k),baseline_error=abs(n(z['baseline_share'])-s),present_match_error=abs(n(z['prior_present_share'])-s),source=G[w,t]['source']))
 if ret:wr('graded_return_cases.csv',ret)
 print('grades',len(grades),'current blocks',len(unknown),'mass team-market',len(mass),'mass named rows',len(full),'returns',len(ret))
 for z in sums:print(z)
