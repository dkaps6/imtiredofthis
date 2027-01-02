"""V84 named opportunity earning and fixed peer/QB evidence. Research only.
Run prepare, freeze, grade independently. No current assignment or actual targets in freeze.
All rates are source-native descriptive; no counts forecast, no team-level reallocation.
"""
import csv,json,collections,datetime as dt,hashlib,math,sys,re,statistics,unicodedata
from pathlib import Path
root=Path(sys.argv[2] if len(sys.argv)>2 else '.'); mode=sys.argv[1] if len(sys.argv)>1 else 'all'
inp=root/'v84/inputs'; extended='--extended' in sys.argv; out=root/('v84/out_extended' if extended else 'v84/out');out.mkdir(exist_ok=True)
def rd(path):return list(csv.DictReader(open(path,encoding='utf-8-sig')))
def wr(path,rows):
 if not rows:raise ValueError('empty '+path)
 with open(out/path,'w',newline='',encoding='utf8') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n');w.writeheader();w.writerows(rows)
def n(x):
 try:return float(x)
 except (ValueError,TypeError):return math.nan
def valid(x):return math.isfinite(x)
def f(x):return x if valid(x) else ''
def div(a,b):return a/b if valid(a) and valid(b) and b>0 else math.nan
def tr(x):return str(x).lower() in ('true','1')
def norm(x):
 x=unicodedata.normalize('NFKD',str(x)).lower();x=re.sub(r'\b(jr|sr|iii|ii|iv)\.?$','',x).strip()
 return re.sub('[^a-z0-9]','',x)
def tzparse(x):return dt.datetime.fromisoformat(x.replace('Z','+00:00'))
def dep(x):return str(x).split(':')[-1]
def K(z):return int(z['week']),z['team'],z['player_key']
def rate(rows):return div(sum(n(z['official_targets']) for z in rows),sum(n(z['access']) for z in rows))
def share(rows):return div(sum(n(z['official_targets']) for z in rows),sum(n(z['team_targets']) for z in rows))
def sign(x):return (x>1e-10)-(x< -1e-10)
def flag(x):return bool(x.get('prior_flag_dimensions',''))
rolescope={'RB','WR','TE','FB','TE/FB','FB/TE'}
G={(int(x['week']),x['team']):x for x in rd(root/'v81/out/source_gates.csv')}
sched=collections.defaultdict(list)
for w,t in G:sched[t].append(w)
for t in sched:sched[t].sort()
roster=rd(root/'v83/out/full_official_field.csv'); R={K(x):x for x in roster}
# Known named alias from prior identity only; never current outcome used to create prior universe.
names=collections.defaultdict(set); prior_qb_names=collections.defaultdict(list)
for z in roster:
 names[z['player_key']].add(norm(z['player']))
 if z['position']=='QB' and z['identity_gate']=='JERSEY_SHORT_CORROBORATED':prior_qb_names[z['team'],norm(z['player'])].append((int(z['week']),z['player_key']))
official={}; pool={}; bygame=collections.defaultdict(dict)
qrows=collections.defaultdict(list)
for w in range(11,17):
 for z in rd(root/f'v81/out/named_context_w{w}.csv'):
  if z['market']!='target':continue
  k=K(z);c,b=n(z['all']),n(z['all_pool'])
  if tr(G[k[:2]]['target_gate']) and z['identity_gate']=='JERSEY_SHORT_CORROBORATED' and valid(c) and valid(b) and b>0:
   official[k]=c;pool[k[:2]]=b;bygame[k[:2]][k[2]]=c
 for z in rd(root/f'v81/out/qb_pairs_w{w}.csv'):
  if z['context']=='all':qrows[w,z['team']].append(z)
qbpool={};qbrec={};Q={}; qbmass=[]
for wt,g in sorted(G.items()):
 a=qrows[wt]; c=collections.Counter(); r=collections.Counter(); pairs=collections.Counter()
 for z in a:
  if tr(z['qualified']):
   v=int(z['targets']);c[z['qb_key']]+=v;r[z['receiver_key']]+=v;pairs[z['qb_key'],z['receiver_key']]+=v
 p=pool.get(wt,math.nan); exact=bool(a) and all(tr(z['qualified']) for z in a) and valid(p) and sum(c.values())==p and all(r[k]==v for k,v in bygame[wt].items()) and all(k in bygame[wt] for k in r)
 qmax=c.most_common(1)[0] if c else ('',0)
 if exact:
  qbpool[wt]=dict(c);qbrec[wt]=dict(pairs);Q[wt]=qmax[0] if qmax[1]>=.8*p else ''
 qbmass.append(dict(week=wt[0],team=wt[1],game=g['game'],team_target_pool=f(p),pair_total=sum(c.values()),pair_rows=len(a),all_pair_rows_qualified=int(bool(a) and all(tr(z['qualified']) for z in a)),receiver_mass_exact=int(exact),dominant_qb=Q.get(wt,''),dominant_qb_targets=qmax[1] if exact else '',source=g['source']))
def qbshare(w,t,k,q):
 wt=w,t
 if wt not in qbpool or q not in qbpool[wt] or (w,t,k) not in official:return math.nan
 return div(qbrec[wt].get((q,k),0),qbpool[wt][q])
# Exact gamebook UTC kickoff from header plus artifact created_at upper-bound.
kick={}; tz={'EST':-5,'CST':-6,'MST':-7,'PST':-8,'EDT':-4,'CDT':-5,'MDT':-6,'PDT':-7}
for z in json.load(open(inp/'kickoff_headers.json')):
 if z['status']!='GAMEBOOK_DATE_AND_START':continue
 start,zone=z['start'].rsplit(' ',1)
 tm=dt.datetime.strptime(z['date']+' '+start,'%m/%d/%Y %I:%M %p').replace(tzinfo=dt.timezone(dt.timedelta(hours=tz[zone]))).astimezone(dt.timezone.utc)
 k=int(z['week']),z['game'];kick[k]=(tm,z)
run={}
for x in json.load(open(inp/('run_artifacts_extended.json' if extended else 'run_artifacts.json'))):
 a=[z for z in x['artifacts'] if z['name']=='run_'+str(x['run_id'])]
 if len(a)==1:run[str(x['run_id'])]=a[0]
hashes={(x['source_run'],x['file']):x['sha256'] for x in rd(root/'v83/out/v69_input_hashes.csv')}
mapping={(int(x['week']),x['team']):x['source_run'] for x in rd(root/'v83/inputs/v69_team_run_map.csv')}
original_mapping=dict(mapping)
def archive_path(rn,fl):
 return inp/'v10_role_archive'/fl if rn=='51207874146' else root/'v69'/rn/fl
if extended:
 m=json.load(open(inp/'v10_role_archive/manifest.json'))
 hashes['51207874146','form.csv']=m['files']['data/player_form_consensus.csv']['sha256_raw']
 hashes['51207874146','inj.csv']=m['files']['data/injuries.csv']['sha256_raw']
 candidates=collections.defaultdict(set)
 for rn in sorted(run):
  if not all((rn,fl) in hashes and hashlib.sha256(archive_path(rn,fl).read_bytes()).hexdigest()==hashes[rn,fl] for fl in ['form.csv','inj.csv']):continue
  for z in rd(archive_path(rn,'form.csv')):
   wt=int(z['week']),z['team']
   if z['season']!='2026' or wt not in G:continue
   g=G[wt]['game'];opp=next(x for x in g.split('-') if x!=wt[1])
   if z['opponent']!=opp:continue
   kd=kick.get((wt[0],g))
   if kd and tzparse(run[rn]['created_at'])<kd[0]:candidates[wt].add(rn)
 mapping={wt:max(rr,key=lambda rn:run[rn]['created_at']) for wt,rr in candidates.items()}
archive_gate={};ctx=[];fm=collections.defaultdict(list);inj=collections.defaultdict(list)
for wt,g in sorted(G.items()):
 w,t=wt;rn=mapping.get(wt,'');z=run.get(rn,{});kd=kick.get((w,g['game']));tm=kd[0] if kd else None;created=tzparse(z['created_at']) if z.get('created_at') else None
 hashok=bool(rn) and all(hashlib.sha256(archive_path(rn,fl).read_bytes()).hexdigest()==hashes.get((rn,fl),'') for fl in ['form.csv','inj.csv'])
 gate='QUALIFIED_ARTIFACT_BEFORE_ACTUAL_START' if hashok and tm and created and created<tm else 'NO_ARCHIVED_RUN' if not rn else 'TIME_OR_HASH_UNRESOLVED' if not (tm and created and hashok) else 'ARTIFACT_NOT_BEFORE_START'
 archive_gate[wt]=gate
 ctx.append(dict(week=w,team=t,game=g['game'],source_run=rn,artifact_id=z.get('id',''),artifact_created_utc=z.get('created_at',''),artifact_digest=z.get('digest',''),head_sha=z.get('head_sha',''),actual_start_utc=tm.isoformat() if tm else '',minutes_before_start=(tm-created).total_seconds()/60 if tm and created else '',source_hash_match=int(hashok),original_v69_run=original_mapping.get(wt,''),selection_scope='LATEST_VERIFIED_FORM_SAME_WEEK_TEAM_OPP_PRE_START' if extended else 'V69_EXACT_REPLAY_RUN',gate=gate,gamebook_url=kd[1]['url'] if kd else '',gamebook_start=kd[1]['start'] if kd else '',gamebook_date=kd[1]['date'] if kd else ''))
for rn in sorted(set(mapping.values())):
 for z in rd(archive_path(rn,'form.csv')):
  wt=int(z['week']),z['team']
  if z['season']=='2026' and mapping.get(wt)==rn and archive_gate.get(wt)=='QUALIFIED_ARTIFACT_BEFORE_ACTUAL_START':fm[wt+(norm(z['player']),)].append(z)
 for z in rd(archive_path(rn,'inj.csv')):
  wt=int(z['week']),z['team']
  if z['season']=='2026' and mapping.get(wt)==rn and archive_gate.get(wt)=='QUALIFIED_ARTIFACT_BEFORE_ACTUAL_START':inj[wt+(norm(z['player']),)].append(z)
def name_for(k,w,t):
 # name from earlier roster only (no future names); historical jersey/token stable from source.
 a=[R[j,t,k]['player'] for j in sched[t] if j<w and (j,t,k) in R]
 return a[-1] if a else ''
def state(w,t,name):
 wt=w,t
 if archive_gate.get(wt)!='QUALIFIED_ARTIFACT_BEFORE_ACTUAL_START':return ('','NO_TIME_QUALIFIED_SNAPSHOT','','','')
 if not name:return ('','NO_PRIOR_NAME','','','')
 a=fm.get(wt+(norm(name),),[]);role=a[0]['role'] if len(a)==1 else ''
 raw=inj.get(wt+(norm(name),),[])
 # date only; artifact creation is upper bound for publication as archived, not independently verified timestamp.
 created=tzparse(run[mapping[wt]]['created_at']); allowed=[];invalid=False
 for x in raw:
  try:d=dt.date.fromisoformat(x['report_date'][:10])
  except ValueError:invalid=True;continue
  if d>created.date():invalid=True;continue
  allowed.append(x)
 if extended and mapping.get(wt)=='51207874146':return role,'HEADER_ONLY_INJURY_ARCHIVE_NOT_CLEARANCE','','',''
 if not raw:return role,'NO_NAMED_REPORT_NOT_CLEARANCE','','',''
 if not allowed or invalid:return role,'REPORT_DATE_UNRESOLVED','','',''
 date=max(x['report_date'] for x in allowed);a=[x for x in allowed if x['report_date']==date]
 st='|'.join(sorted({x['status'] for x in a if x['status']}|{x['designation'] for x in a if x['designation']}));pr='|'.join(sorted({x['practice_status'] for x in a if x['practice_status']}))
 s=st.lower();p=pr.lower()
 if any(re.search(r'\b'+q+r'\b',s) for q in ['out','doubtful','inactive','injured reserve','ir']):h='EXPLICIT_OUT_DOUBTFUL_OR_INACTIVE'
 elif any(q in s for q in ['questionable','limited']) or any(q in p for q in ['limited','did not participate','not participate','did not practice']):h='EXPLICIT_LIMITED_OR_QUESTIONABLE'
 elif 'full participation' in p and not st:h='FULL_PRACTICE_ONLY'
 else:h='NAMED_REPORT_UNCLEAR'
 return role,h,st,pr,date
def p_state(w,t,k):return state(w,t,name_for(k,w,t))
def expected_qb(w,t):
 # resolve current archive QB1 to names previously identified only, not postgame starter.
 rr=[x[0]['player'] for key,x in fm.items() if key[:2]==(w,t) and len(x)==1 and x[0]['role']=='QB1']
 if len(rr)!=1:return '', rr[0] if rr else ''
 cand={k for j,k in prior_qb_names[t,norm(rr[0])] if j<w}
 return (next(iter(cand)) if len(cand)==1 else ''),rr[0]
# Public source-specific named receiving access. Retain full official field and explicit source gates.
P={K(z):z for z in rd(root/'v83/out/public_assignment_reconciled.csv') if z['assignment_gate']=='QUALIFIED_EXACT_OFFICIAL_SNAP' and z['player_key']}
RW={K(z):z for z in rd(root/'v82/out/route_access_inventory.csv') if z['gate'] in ('QUALIFIED','SNAP_DENOMINATOR_DISAGREES') and z['player_key']}
def getsource(src,k):
 a=(P if src=='PFF_RECEIVING' else RW).get(k,{})
 if not a:return None
 if src=='PFF_RECEIVING':
  if a['target_gate']!='QUALIFIED_OFFICIAL_OPPORTUNITY':return None
  v=n(a['receive']);c=n(a['target_count']);pool_=n(a['target_pool']);sp=n(a['offense']);other=n(a['pass_block']);url=a['url']
 else:v=n(a['routes']);c=n(a['official_targets']);pool_=n(a['team_targets']);sp=n(a['provider_snaps']);other=math.nan;url=a['source_url']
 if not all(valid(x) for x in (v,c,pool_,sp)) or not (0<v<=sp and 0<=c<=v and pool_>0) or c!=official.get(k,math.nan) or pool_!=pool.get(k[:2]):return None
 return dict(access=v,official_targets=c,team_targets=pool_,source_snaps=sp,pass_block=f(other),source_url=url)
if mode in ('prepare','all'):
 wr('timestamp_reconciliation.csv',ctx);wr('qb_pair_mass.csv',qbmass)
 field=[]
 for z in roster:
  w,t,k=K(z)
  for src in ('PFF_RECEIVING','ROTOWIRE_ROUTES'):
   x=getsource(src,(w,t,k)) if z['position'] in rolescope else None
   s=p_state(w,t,k);q,qn=expected_qb(w,t);act=Q.get((w,t),'')
   ac=official.get((w,t,k),math.nan)
   field.append(dict(week=w,game=z['game'],team=t,player=z['player'],player_key=k,position=z['position'],source=src,source_gate='QUALIFIED_SOURCE_ACCESS_AND_OFFICIAL_TARGETS' if x else 'OUT_OF_SCOPE' if z['position'] not in rolescope else 'SOURCE_OR_OFFICIAL_TARGET_BLOCK',access=x['access'] if x else '',source_snaps=x['source_snaps'] if x else '',pass_block=x['pass_block'] if x else '',official_targets=f(ac),team_targets=f(pool.get((w,t),math.nan)),target_earning=f(div(ac,x['access'])) if x else '',official_snaps=z['official_snaps'],source_url=x['source_url'] if x else '',actual_qb=act,actual_qb_target_share=f(qbshare(w,t,k,act)) if act else '',expected_qb=q,expected_qb_name=qn,expected_qb_actual_share=f(qbshare(w,t,k,q)) if q else '',pregame_role=s[0],pregame_report_state=s[1],pregame_designation=s[2],pregame_practice=s[3],report_date=s[4],timestamp_gate=archive_gate.get((w,t),''),v75_flags=z['prior_flag_dimensions'],availability=z['availability'],gamebook_source=G[w,t]['source']))
 wr('full_named_earning_field.csv',field)
 print('timestamp',collections.Counter(x['gate'] for x in ctx));print('qb pair exact and dominant',sum(x['receiver_mass_exact'] for x in qbmass),sum(bool(x['dominant_qb']) for x in qbmass));print('source field',len(field),collections.Counter((x['source'],x['source_gate']) for x in field))
# Primary comparisons: prior two actual team games, no tuning. Matched QB among prior four;
# full state only if expected QB also prior actual lead, named role and fixed named peer roles/availability
# remain concordant (unknown injury not evidence of health).
srcs=('PFF_RECEIVING','ROTOWIRE_ROUTES')
def observed(w,t,k,src):return getsource(src,(w,t,k))
def fixed_peers(t,k,ww):
 # each prior window exact team target mass. Name pool from prior only; do not use current outcomes.
 if any((j,t) not in pool for j in ww):return []
 c=collections.Counter()
 for j in ww:
  for key,v in bygame[j,t].items():
   if key!=k and v>0:c[key]+=v
 return [x[0] for x in sorted(c.items(),key=lambda z:(-z[1],z[0]))[:2]]
def group(w,t,k,peers):
 a=[official.get((w,t,p),math.nan) for p in [k]+peers]
 b=pool.get((w,t),math.nan)
 if len(peers)!=2 or not all(valid(x) for x in a+[b]) or sum(a)>b or sum(a)<=0:return None
 return a,b
def known_adverse(s):return s in ('EXPLICIT_OUT_DOUBTFUL_OR_INACTIVE','EXPLICIT_LIMITED_OR_QUESTIONABLE','REPORT_DATE_UNRESOLVED','NAMED_REPORT_UNCLEAR')
def state_signature(w,t,k,peers,pre=False):
 # historical state name from that historical official row (known identity by replay cutoff);
 # current name strictly prior, from prior roster only.
 rr=[]
 for key in [k]+peers:
  name=name_for(key,w,t) if pre else R.get((w,t,key),{}).get('player','')
  rr.append(state(w,t,name))
 return rr
def sig_match(a,b):
 if len(a)!=3 or len(b)!=3:return False
 # role strings for all three; match explicit out/limited state if present for peers.
 # no report may coincide, but not evidence of healthy state.
 if not all(x[0] and x[0]==y[0] for x,y in zip(a,b)):return False
 if known_adverse(a[0][1]) or known_adverse(b[0][1]):return False
 return all(x[1]==y[1] and x[1] not in ('NO_TIME_QUALIFIED_SNAPSHOT','NO_PRIOR_NAME','REPORT_DATE_UNRESOLVED','NAMED_REPORT_UNCLEAR','HEADER_ONLY_INJURY_ARCHIVE_NOT_CLEARANCE') for x,y in zip(a,b))
if mode in ('freeze','all'):
 rows=[];blocked=[]
 for w in range(13,17):
  for t in sorted(sched):
   if w not in sched[t]:continue
   prev=[j for j in sched[t] if j<w];ww=prev[-2:]
   if len(ww)!=2:continue
   # Only prior source-supported identities, independently for each provider; no current roster lookup.
   for src in srcs:
    ss=P if src=='PFF_RECEIVING' else RW
    keys=sorted({k for j,tt,k in ss if tt==t and j<w and R.get((j,t,k),{}).get('position') in rolescope and observed(j,t,k,src)})
    for k in keys:
     hist=[observed(j,t,k,src) for j in ww];name=name_for(k,w,t)
     if not all(hist):
      blocked.append(dict(week=w,team=t,player=name,player_key=k,source=src,prior_weeks='|'.join(map(str,ww)),reason='PRIOR_TWO_IMMEDIATE_TEAM_GAMES_SOURCE_OR_TARGET_BLOCK'));continue
     base=rate(hist);latest=rate(hist[-1:]);bs=share(hist);ls=share(hist[-1:])
     peers=fixed_peers(t,k,ww);current=state_signature(w,t,k,peers,True);exp,expname=expected_qb(w,t)
     qbmatch=[];fullmatch=[]
     for j in prev[-4:]:
      a=observed(j,t,k,src)
      if a and exp and Q.get((j,t),'')==exp:
       qbmatch.append((j,a))
       old=state_signature(j,t,k,peers)
       if sig_match(current,old):fullmatch.append((j,a))
     qh=qbmatch[-2:];sh=fullmatch[-2:]
     qrate=rate([x[1] for x in qh]) if len(qh)==2 else base
     srate=rate([x[1] for x in sh]) if len(sh)==2 else base
     # Independent QB-target choice: pair-specific target fraction among all named targets by that QB.
     # No QB-conditioned routes; cannot infer same-QB co-route exposure.
     qnums=[qbrec[j,t].get((exp,k),0) for j,_ in qh] if len(qh)==2 else []
     qden=[qbpool[j,t][exp] for j,_ in qh] if len(qh)==2 else []
     qpref=div(sum(qnums),sum(qden)) if qden else math.nan
     # Fixed prior peer group share / within-group share; no redistributing missing peers.
     gr=[group(j,t,k,peers) for j in ww]
     gi=all(gr)
     bcount=sum(x[0][0] for x in gr) if gi else math.nan
     bg=sum(sum(x[0]) for x in gr) if gi else math.nan
     bp=sum(x[1] for x in gr) if gi else math.nan
     if gi:assert abs(div(bg,bp)*div(bcount,bg)-bs)<1e-10
     flat=lambda i,j:current[i][j] if i<len(current) else ''
     rows.append(dict(week=w,team=t,game=G[w,t]['game'],player=name,player_key=k,source=src,prior_weeks='|'.join(map(str,ww)),prior_access_older=hist[0]['access'],prior_access_latest=hist[1]['access'],prior_targets_older=hist[0]['official_targets'],prior_targets_latest=hist[1]['official_targets'],prior_target_pool_older=hist[0]['team_targets'],prior_target_pool_latest=hist[1]['team_targets'],base_earning=base,latest_earning=latest,base_team_share=bs,latest_team_share=ls,prior_qb_older=Q.get((ww[0],t),''),prior_qb_latest=Q.get((ww[1],t),''),expected_qb=exp,expected_qb_name=expname,prior_earning_direction=sign(latest-rate(hist[:1])),prior_actual_share_direction=sign(ls-share(hist[:1])),qb_match_supported=int(len(qh)==2),qb_match_weeks='|'.join(str(x[0]) for x in qh),qb_match_earning=qrate,qb_match_team_share=share([x[1] for x in qh]) if len(qh)==2 else bs,qb_preference=f(qpref),qb_preference_numerator=sum(qnums) if qnums else '',qb_preference_denominator=sum(qden) if qden else '',state_match_supported=int(len(sh)==2),state_match_weeks='|'.join(str(x[0]) for x in sh),state_match_earning=srate,state_match_team_share=share([x[1] for x in sh]) if len(sh)==2 else bs,peer1_key=peers[0] if len(peers)>0 else '',peer1=name_for(peers[0],w,t) if len(peers)>0 else '',peer2_key=peers[1] if len(peers)>1 else '',peer2=name_for(peers[1],w,t) if len(peers)>1 else '',own_role=flat(0,0),own_report=flat(0,1),own_report_date=flat(0,4),peer1_role=flat(1,0),peer1_report=flat(1,1),peer1_report_date=flat(1,4),peer2_role=flat(2,0),peer2_report=flat(2,1),peer2_report_date=flat(2,4),timestamp_gate=archive_gate.get((w,t),''),source_run=mapping.get((w,t),''),prior_group_share=f(div(bg,bp)),prior_within_group=f(div(bcount,bg)),flags='|'.join(sorted(set(y for j in ww for y in R.get((j,t,k),{}).get('prior_flag_dimensions','').split('|') if y))),limit='RETROSPECTIVE_SOURCE_SELECTION; NO HEALTH_CLEARANCE; NO QB_SPECIFIC_ROUTE_DENOMINATOR'))
 wr('frozen_prior_earning.csv',rows);wr('prior_blocks.csv',blocked)
 print('frozen',len(rows),collections.Counter(x['source'] for x in rows),'blocked',len(blocked),'QB support',sum(x['qb_match_supported'] for x in rows),'state support',sum(x['state_match_supported'] for x in rows),'sha256',hashlib.sha256((out/'frozen_prior_earning.csv').read_bytes()).hexdigest())
if mode in ('grade','all'):
 rows=rd(out/'frozen_prior_earning.csv'); grades=[];blocks=[]
 for z in rows:
  w,t,k=K(z);src=z['source'];c=official.get((w,t,k),math.nan);b=pool.get((w,t),math.nan);actual_share=div(c,b)
  if not valid(actual_share):
   blocks.append(dict(week=w,team=t,player=z['player'],player_key=k,source=src,reason='CURRENT_OFFICIAL_TARGET_OR_POOL_BLOCK'));continue
  a=observed(w,t,k,src);ar=rate([a]) if a else math.nan
  exp=z['expected_qb'];act=Q.get((w,t),'');aq=qbshare(w,t,k,exp) if exp and exp==act else math.nan
  g=group(w,t,k,[z['peer1_key'],z['peer2_key']]) if z['peer1_key'] and z['peer2_key'] else None
  bg,bw=n(z['prior_group_share']),n(z['prior_within_group'])
  cg,cw=(div(sum(g[0]),g[1]),div(g[0][0],sum(g[0]))) if g else (math.nan,math.nan)
  ge=(cg-bg)*(cw+bw)/2;we=(cw-bw)*(cg+bg)/2
  if all(valid(x) for x in (ge,we)):assert abs(actual_share-n(z['base_team_share'])-ge-we)<1e-10
  # Counterfactual decomposition targets on actual exposure, NOT pregame projected count.
  avgaccess=(n(z['prior_access_older'])+n(z['prior_access_latest']))/2
  ba=n(z['base_earning']);curaccess=a['access'] if a else math.nan
  exposure=(curaccess-avgaccess)*(ar+ba)/2;earning=(ar-ba)*(curaccess+avgaccess)/2
  if valid(exposure) and valid(earning):assert abs(c-(n(z['prior_targets_older'])+n(z['prior_targets_latest']))/2-exposure-earning)<1e-9
  d=lambda key,x:f(abs(n(z[key])-x))
  grades.append(dict(**z,actual_targets=c,actual_team_pool=b,actual_team_share=actual_share,actual_source_access=f(curaccess),actual_earning=f(ar),source_current_gate='QUALIFIED' if a else 'NO_QUALIFIED_CURRENT_SOURCE',actual_source_url=a['source_url'] if a else '',actual_qb=act,qb_actual_matches_expected=int(bool(act) and act==exp),actual_expected_qb_share=f(aq),qb_preference_abs_error=d('qb_preference',aq),qb_reference_team_share_abs_error=d('base_team_share',aq),earning_base_abs_error=d('base_earning',ar),earning_latest_abs_error=d('latest_earning',ar),earning_qb_abs_error=d('qb_match_earning',ar),earning_state_abs_error=d('state_match_earning',ar),share_base_abs_error=d('base_team_share',actual_share),share_latest_abs_error=d('latest_team_share',actual_share),share_qb_abs_error=d('qb_match_team_share',actual_share),share_state_abs_error=d('state_match_team_share',actual_share),earning_direction_correct=int(sign(ar-ba)==int(z['prior_earning_direction'])) if valid(ar) else '',actual_share_direction_correct=int(sign(actual_share-n(z['base_team_share']))==int(z['prior_actual_share_direction'])),source_earning_predicts_share_direction=int(sign(actual_share-n(z['base_team_share']))==int(z['prior_earning_direction'])),exposure_effect=f(exposure),earning_effect=f(earning),actual_peer1_targets=g[0][1] if g else '',actual_peer2_targets=g[0][2] if g else '',actual_group_share=f(cg),actual_within_group=f(cw),group_share_effect=f(ge),within_group_effect=f(we),actual_own_snaps=R.get((w,t,k),{}).get('official_snaps',''),actual_peer1_snaps=R.get((w,t,z['peer1_key']),{}).get('official_snaps',''),actual_peer2_snaps=R.get((w,t,z['peer2_key']),{}).get('official_snaps',''),actual_health='NOT_CLEARED_POSTGAME',mechanism_status='DESCRIPTIVE_NOT_CAUSAL'))
 wr('chronological_grade.csv',grades);wr('current_blocks.csv',blocks)
 def summary(a,label):
  if not a:return None
  b=[x for x in a if x['source_current_gate']=='QUALIFIED']; q=[x for x in a if x['qb_preference_abs_error']!='']
  def mean(key,v):return statistics.mean(n(x[key]) for x in v) if v else ''
  def change(key,base,v):
   d=[n(x[key])-n(x[base]) for x in v];return '|'.join(str(sum(t(y) for y in d)) for t in (lambda x:x<-1e-10,lambda x:x>1e-10,lambda x:abs(x)<=1e-10))
  return dict(cohort=label,n_official=len(a),n_source=len(b),n_qb_preference=len(q),unique_players=len(set(x['player_key'] for x in a)),share_base=mean('share_base_abs_error',a),share_latest=mean('share_latest_abs_error',a),share_qb=mean('share_qb_abs_error',a),share_state=mean('share_state_abs_error',a),share_qb_better_worse_ties=change('share_qb_abs_error','share_base_abs_error',a),share_state_better_worse_ties=change('share_state_abs_error','share_base_abs_error',a),earning_base=mean('earning_base_abs_error',b),earning_latest=mean('earning_latest_abs_error',b),earning_qb=mean('earning_qb_abs_error',b),earning_state=mean('earning_state_abs_error',b),earning_qb_better_worse_ties=change('earning_qb_abs_error','earning_base_abs_error',b),earning_state_better_worse_ties=change('earning_state_abs_error','earning_base_abs_error',b),qb_preference=mean('qb_preference_abs_error',q),qb_ref_team_share=mean('qb_reference_team_share_abs_error',q),qb_better_worse_ties=change('qb_preference_abs_error','qb_reference_team_share_abs_error',q),earning_dir_correct=sum(int(x['earning_direction_correct']) for x in b),prior_share_dir_correct=sum(int(x['actual_share_direction_correct']) for x in a),earning_predicts_share_dir_correct=sum(int(x['source_earning_predicts_share_direction']) for x in a))
 sums=[]; named=[]
 for src in srcs:
  a=[x for x in grades if x['source']==src]
  for label,c in [('ALL',a),('QB_MATCH_SUPPORTED',[x for x in a if x['qb_match_supported']=='1']),('STATE_MATCH_SUPPORTED',[x for x in a if x['state_match_supported']=='1']),('EXPECTED_QB_ACTUALLY_DOMINANT_EXPOST',[x for x in a if x['qb_actual_matches_expected']==1]),('V75_FLAGGED',[x for x in a if x['flags']]),('TIMESTAMP_QUALIFIED',[x for x in a if x['timestamp_gate']=='QUALIFIED_ARTIFACT_BEFORE_ACTUAL_START'])]+[(f'W{w}',[x for x in a if int(x['week'])==w]) for w in range(13,17)]:
   s=summary(c,src+'|'+label)
   if s:sums.append(s)
  for k in sorted(set(x['player_key'] for x in a)):
   c=[x for x in a if x['player_key']==k]; s=summary(c,src+'|'+k)
   if s:named.append(s)
 wr('paired_summary.csv',sums);wr('named_summary.csv',named)
 print('grade',len(grades),'blocked',len(blocks),'exact source',sum(x['source_current_gate']=='QUALIFIED' for x in grades))
 for s in sums:print(s)
