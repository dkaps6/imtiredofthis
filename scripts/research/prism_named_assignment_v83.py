"""Retrospective individual assignment study; no production or count forecasts.
Usage: python v83/prism_named_assignment_v83.py [prepare|freeze|grade|all] [workspace]
Public PFF game pages show at most three names, selected on published grade ordering.
Do not fill concealed/unavailable names; no source mixing or gameplay inference.
"""
import csv,json,sys,math,re,unicodedata,collections,hashlib,statistics
from pathlib import Path
from math import isfinite
mode=sys.argv[1] if len(sys.argv)>1 else 'all'
root=Path(sys.argv[2] if len(sys.argv)>2 else '.'); p=root/'v83/inputs'; o=root/'v83/out'; o.mkdir(exist_ok=True)
def rd(path):return list(csv.DictReader(open(path,encoding='utf-8-sig')))
def wr(name,rows):
 if not rows: raise ValueError('empty '+name)
 with open(o/name,'w',newline='',encoding='utf-8') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n');w.writeheader();w.writerows(rows)
def num(x):
 try:return float(x)
 except (ValueError,TypeError):return math.nan
def tr(x):return str(x).lower() in ('true','1')
def norm(s):
 s=unicodedata.normalize('NFKD',str(s)).lower()
 s=re.sub(r'\b(jr|sr|iii|ii|iv)\.?$','',s).strip()
 return re.sub(r'[^a-z0-9]','',s)
def kv(w,t,k):return (int(w),t,k)
def fmt(x):return '' if not isfinite(x) else x
def div(a,b):return a/b if isfinite(a) and isfinite(b) and b>0 else math.nan
def sign(x):return (x>1e-10)-(x< -1e-10)
def sh(a,b):return abs(a-b) if isfinite(a) and isfinite(b) else math.nan
def same(a,b):return a!='' and a==b
roster=rd(root/'v81/out/identity_roster.csv')
gate=rd(root/'v81/out/source_gates.csv')
v80g=rd(root/'v80/out/gates.csv')
oldroute=rd(root/'v82/out/route_access_inventory.csv')
anomalies=rd(root/'v82/inputs/v75_anomaly_flags.csv')
flag=collections.defaultdict(set)
for z in anomalies:flag[(z['team'],norm(z['player']))].add(z['dimension'])
assert len(anomalies)==60
id_bykey={kv(x['week'],x['team'],x['identity_key']):x for x in roster}
id_byjersey=collections.defaultdict(list)
for x in roster:id_byjersey[(int(x['week']),x['team'],x['jersey'])].append(x)
schedule=collections.defaultdict(list); game_map={}; opp_map={}
for z in gate:
 w,t=int(z['week']),z['team'];schedule[t].append(w);game_map[w,t]=z['game'];opp_map[w,t]=next(x for x in z['game'].split('-') if x!=t)
for t in schedule:schedule[t]=sorted(schedule[t])
gates={(int(z['week']),z['team']):z for z in gate}
n=[]
q=[]
for w in range(11,17):
 n.extend(rd(root/f'v81/out/named_context_w{w}.csv'));q.extend(rd(root/f'v81/out/qb_pairs_w{w}.csv'))
counts={};pool={};bygame=collections.defaultdict(list); qbcounts=collections.defaultdict(collections.Counter)
for z in n:
 w=int(z['week']);t=z['team'];m=z['market'];k=z['player_key']
 c,b=num(z['all']),num(z['all_pool'])
 if isfinite(c) and isfinite(b):counts[w,t,m,k]=c;pool[w,t,m]=b;bygame[w,t,m].append((c,k,z['player']))
for z in q:
 if z['context']=='all' and tr(z['qualified']):qbcounts[int(z['week']),z['team']][z['qb_key']]+=int(z['targets'])
qblead={}
for k,c in qbcounts.items():
 a,b=c.most_common(1)[0];qblead[k]=a if b>=.8*sum(c.values()) else ''
def getop(w,t,m,k):
 z=gates.get((w,t),{});g=z.get(m+'_gate','')
 if not tr(g):return math.nan,math.nan
 return counts.get((w,t,m,k),math.nan),pool.get((w,t,m),math.nan)
def other(w,t,m,k):
 v=[x for x in bygame.get((w,t,m),[]) if x[1]!=k and x[0]>0]
 return sorted(v,key=lambda z:(-z[0],z[1]))[0] if v and tr(gates.get((w,t),{}).get(m+'_gate')) else (math.nan,'','')
def is_snap(z):return z.get('identity_gate')=='JERSEY_SHORT_CORROBORATED' and z.get('source_offense_snap_gate')=='OFFENSE_FIRST_GROUP_DENOMINATOR'
routeby={kv(z['week'],z['team'],z['player_key']):z for z in oldroute if z['player_key'] and z['gate'] in ('QUALIFIED','SNAP_DENOMINATOR_DISAGREES')}
# V69 exact pregame run mapping. Read only verified archived same-team rows; do not assert healthy from no report.
runs={(int(z['week']),z['team']):z['source_run'] for z in rd(p/'v69_team_run_map.csv')}
preg={};inj={};qb1={};sourcefiles=[]
for run in sorted(set(runs.values())):
 fpath=root/'v69'/run/'form.csv'; ipath=root/'v69'/run/'inj.csv'
 for f in (fpath,ipath):sourcefiles.append({'source_run':run,'file':f.name,'sha256':hashlib.sha256(f.read_bytes()).hexdigest()})
 for z in rd(fpath):
  w=int(z['week']); t=z['team']
  if runs.get((w,t))!=run or z.get('season')!='2026':continue
  k=(w,t,norm(z['player']))
  if k in preg and preg[k]!=z:preg[k]=None
  else:preg[k]=z
 for z in rd(ipath):
  w=int(z['week']);t=z['team']
  if runs.get((w,t))!=run or z.get('season')!='2026':continue
  k=(w,t,norm(z['player']))
  inj.setdefault(k,[]).append(z)
def injury_state(w,t,name):
 z=inj.get((w,t,norm(name)),[])
 if not z:return 'NO_NAMED_REPORT_NOT_HEALTH_CLEARANCE','','',''
 date=max(x.get('report_date','') for x in z); z=[x for x in z if x.get('report_date','')==date]
 status='|'.join(sorted({x.get('status','') for x in z if x.get('status')}|{x.get('designation','') for x in z if x.get('designation')}))
 prac='|'.join(sorted({x.get('practice_status','') for x in z if x.get('practice_status')}))
 text=(status+' '+prac).lower()
 if any(a in text for a in ['out','injured reserve','inactive','doubtful','did not participate','not participate']):s='EXPLICIT_ADVERSE_PREGAME_REPORT'
 elif any(a in text for a in ['questionable','limited','did not practice']):s='EXPLICIT_LIMITED_OR_QUESTIONABLE'
 elif 'full participation' in text and not status:s='EXPLICIT_FULL_PRACTICE_ONLY'
 else:s='NAMED_REPORT_UNCLEAR'
 return s,status,prac,date
def archive(w,t,k):
 z=id_bykey.get((w,t,k),{}); name=z.get('player','')
 x=preg.get((w,t,norm(name))) if name else None
 s,status,prac,date=injury_state(w,t,name)
 return (x.get('role','') if x else '',s,status,prac,date,runs.get((w,t),''))
for (w,t,name),x in preg.items():
 if x and x.get('role')=='QB1':
  matches=[z for z in roster if int(z['week'])==w and z['team']==t and norm(z['player'])==name and z['identity_gate']=='JERSEY_SHORT_CORROBORATED']
  if len(matches)==1:
   a=matches[0]['identity_key']; qb1.setdefault((w,t),[]).append(a)
qb1={a:b[0] if len(set(b))==1 else '' for a,b in qb1.items()}
# Defense sack OUTCOME (not pressure/blitz nor assignment). Prior two actual defended games only.
defdata={}
for z in v80g:
 w=int(z['week']);t=z['team'];a=opp_map[w,t]
 if tr(z['pass_valid']) and tr(z['sack_valid']):
  pa=float(z['pass_official']);sa=float(z['sack_official'])
  if pa+sa>0:defdata[w,a]=(sa,pa+sa)
def prior_def(w,defteam):
 ww=[x for x in schedule[defteam] if x<w][-2:]
 if len(ww)!=2 or any((j,defteam) not in defdata for j in ww):return math.nan,''
 a=[defdata[j,defteam] for j in ww]
 return div(sum(x[0] for x in a),sum(x[1] for x in a)),'|'.join(map(str,ww))
def actual_def(w,t):
 s,d=defdata.get((w,opp_map[w,t]),(math.nan,math.nan));return div(s,d)
def assignment_ratio(z,m):
 if m=='target':return div(num(z['receive']),num(z['receive'])+num(z['pass_block']))
 return div(num(z['rush']),num(z['rush'])+num(z['run_block']))
def agg_ratio(a,m):
 a1='receive' if m=='target' else 'rush';a2='pass_block' if m=='target' else 'run_block'
 return div(sum(num(x[a1]) for x in a),sum(num(x[a1])+num(x[a2]) for x in a))
def eligible(z,m):
 return z.get('assignment_gate')=='QUALIFIED_EXACT_OFFICIAL_SNAP' and isfinite(assignment_ratio(z,m)) and z.get(m+'_gate')=='QUALIFIED_OFFICIAL_OPPORTUNITY'
def gate_str(z,m,a):
 c,pool_=getop(int(z['week']),z['team'],m,z['player_key'])
 if not (isfinite(c) and isfinite(pool_) and pool_>0):return 'OFFICIAL_OPPORTUNITY_BLOCK',c,pool_
 # Count semantics different: source assignments may include penalty nullifications / nonofficial.
 # Targets/carries may not exceed source receiving/rush assignment if using share chain.
 if c>a:return 'SOURCE_COUNT_BELOW_OFFICIAL_COUNT',c,pool_
 return 'QUALIFIED_OFFICIAL_OPPORTUNITY',c,pool_
if mode in ('prepare','all'):
 public=json.load(open(p/'public_assignment_rows.json'))
 reg=json.load(open(p/'public_source_registry.json'))
 tm={'ARZ':'ARI','BLT':'BAL','CLV':'CLE','HST':'HOU','LA':'LAR'}
 a=[];found=set()
 for z0 in public:
  z=dict(z0);w=int(z['week']);t=tm.get(z['source_team'],z['source_team'])
  c=id_byjersey.get((w,t,str(z['jersey'])),[])
  cand=[x for x in c if norm(x['player'])==norm(z['player'])]
  match=cand[0] if len(cand)==1 else {}
  k=match.get('identity_key','');off=num(match.get('offense_snap_count'));gate_='QUALIFIED_EXACT_OFFICIAL_SNAP'
  if not match:gate_='NAME_JERSEY_TEAM_UNRESOLVED'
  elif match['game']!=z['game'] or game_map.get((w,t))!=z['game']:gate_='GAME_IDENTITY_DISAGREEMENT'
  elif not is_snap(match):gate_='OFFICIAL_SNAP_IDENTITY_GATE_BLOCK'
  elif sum(z[x] for x in ('receive','pass_block','run_block','rush','pass'))!=z['offense']:gate_='SOURCE_PARTITION_BLOCK'
  elif off!=z['offense']:gate_='OFFICIAL_SNAP_COUNT_DISAGREEMENT'
  elif z['offense']<=0 or z['offense']>num(match['offense_snap_denominator']):gate_='OFFICIAL_SNAP_BOUNDS'
  # Source position can differ legitimate hybrid; named identity stays explicit.
  apppos=match.get('position','');role,hs,st,prac,dt,run=archive(w,t,k) if k else ('','','','','','')
  z.update(team=t,player_key=k,official_player=match.get('player',''),official_position=apppos,official_snaps=fmt(off),official_team_snaps=match.get('offense_snap_denominator',''),assignment_gate=gate_,source_position_matches_official=str({'hb':'RB','fb':'FB','te':'TE','wr':'WR','qb':'QB'}[z['source_position']]==apppos),source_partition=sum(z[x] for x in ('receive','pass_block','run_block','rush','pass')),prior_flags='|'.join(sorted(flag.get((t,norm(match.get('player',z['player']))),set()))),pregame_run=run,pregame_role=role,pregame_injury_status=hs,pregame_designation=st,pregame_practice=prac,pregame_report_date=dt,qb_actual_lead=qblead.get((w,t),''),pregame_qb1=qb1.get((w,t),''),health_state='POSTGAME_HEALTH_NOT_CLEARED')
  for m,col in [('target','receive'),('rush','rush'),('pass','pass')]:
   gg,v,b=gate_str(z,m,z[col]) if match else ('UNRESOLVED_IDENTITY',math.nan,math.nan)
   z.update({m+'_gate':gg,m+'_count':fmt(v),m+'_pool':fmt(b)})
  # comparison with independent RotoWire record; no equivalence assumed.
  rw=routeby.get((w,t,k),{});z.update(rotowire_gate=rw.get('gate',''),rotowire_snaps=rw.get('provider_snaps',''),rotowire_routes=rw.get('routes',''),rotowire_targets=rw.get('official_targets',''),receive_minus_rotowire_routes=fmt(z['receive']-num(rw.get('routes'))),pff_receiving_share_of_own_pass_assign=fmt(assignment_ratio(z,'target')),pff_rush_share_of_own_run_assign=fmt(assignment_ratio(z,'rush')),opponent=opp_map.get((w,t),''),prior_opponent_sack_outcome_rate=fmt(prior_def(w,opp_map[w,t])[0]) if (w,t) in opp_map else '',prior_opp_sack_weeks=prior_def(w,opp_map[w,t])[1] if (w,t) in opp_map else '',actual_opponent_sack_outcome_rate=fmt(actual_def(w,t)) if (w,t) in opp_map else '')
  a.append(z)
  if k:found.add((w,t,k))
 # Duplicates in public pages fail closed (not independently corroborating); keep all rows.
 occ=collections.Counter((x['week'],x['team'],x['player_key']) for x in a if x['player_key'])
 for z in a:
  if z['player_key'] and occ[(z['week'],z['team'],z['player_key'])]>1:z['assignment_gate']='DUPLICATE_SOURCE_IDENTITY'
 wr('public_assignment_reconciled.csv',a)
 # Complete official full field inventory; hidden/missing is not zero.
 idx={(x['week'],x['team'],x['player_key']):x for x in a if x['player_key'] and occ[x['week'],x['team'],x['player_key']]==1}
 u=[]
 for z in roster:
  w,t,k=int(z['week']),z['team'],z['identity_key'];x=idx.get((w,t,k),{})
  role,hs,st,pr,dt,run=archive(w,t,k)
  u.append(dict(week=w,game=z['game'],team=t,player=z['player'],position=z['position'],player_key=k,official_snaps=z['offense_snap_count'],official_team_snaps=z['offense_snap_denominator'],identity_gate=z['identity_gate'],official_snap_gate=z['source_offense_snap_gate'],assignment_gate=x.get('assignment_gate','DUPLICATE_SOURCE_IDENTITY' if (w,t,k) in found else 'NO_VISIBLE_SOURCE_ROW'),source_position=x.get('source_position',''),source_offense=x.get('offense',''),source_receive=x.get('receive',''),source_pass_block=x.get('pass_block',''),source_run_block=x.get('run_block',''),source_rush=x.get('rush',''),source_pass=x.get('pass',''),source_url=x.get('url',''),prior_flag_dimensions='|'.join(sorted(flag.get((t,norm(z['player'])),set()))),pregame_run=run,pregame_role=role,pregame_injury=hs,pregame_designation=st,pregame_practice=pr,pregame_report_date=dt,qb_actual_lead=qblead.get((w,t),''),pregame_qb1=qb1.get((w,t),''),availability=z['archived_availability']))
 wr('full_official_field.csv',u);wr('v69_input_hashes.csv',sourcefiles)
 wr('source_registry.csv',reg)
 # Direct descriptive source facts and full named actual opportunity link; not a causal claim.
 print('public pages',len(reg),collections.Counter(x['status'] for x in reg),'rows',len(a));print('source gate',collections.Counter(x['assignment_gate'] for x in a));print('full field',len(u),collections.Counter(x['assignment_gate'] for x in u));print('pregame roles',sum(bool(x['pregame_role']) for x in u),collections.Counter(x['pregame_injury'] for x in u))
# Chronological forecast freezes use only previous games' assignments and official opportunity counts.
if mode in ('freeze','all'):
 a=rd(o/'public_assignment_reconciled.csv')
 idx={(int(z['week']),z['team'],z['player_key']):z for z in a if z['assignment_gate']=='QUALIFIED_EXACT_OFFICIAL_SNAP'}
 keys=collections.defaultdict(set)
 for (w,t,k),z in idx.items():
  if z['official_position'] in ('RB','FB','WR','TE','TE/FB','FB/TE'):keys[t].add(k)
 frozen=[];bl=[]
 for w in range(13,17):
  for t in sorted(schedule):
   if w not in schedule[t]:continue
   prev=[j for j in schedule[t] if j<w]
   last2=prev[-2:]
   if len(last2)!=2:continue
   # Universe constructed from prior visible rows only. No current source rows consulted.
   for k in sorted(keys[t]):
    # Do not even output future-only names from retrospective key union.
    past=[idx[j,t,k] for j in prev if (j,t,k) in idx]
    if not past:continue
    name=past[-1]['official_player'];pos=past[-1]['official_position']
    for m in ['target','rush']:
     if m=='rush' and pos not in ['RB','FB','TE/FB','FB/TE']:continue
     h=[idx.get((j,t,k)) for j in last2]
     if not all(h) or not all(eligible(x,m) for x in h):
      bl.append(dict(week=w,team=t,player_key=k,player=name,market=m,prior_weeks='|'.join(map(str,last2)),reason='PRIOR_TWO_TEAM_GAMES_SOURCE_OR_OPPORTUNITY_BLOCK'));continue
     x,y=h
     r0,r1=assignment_ratio(x,m),assignment_ratio(y,m);rb=agg_ratio(h,m)
     c0,c1=num(x[m+'_count']),num(y[m+'_count']);p0,p1=num(x[m+'_pool']),num(y[m+'_pool'])
     share0,share1=div(c0,p0),div(c1,p1);base_share=div(c0+c1,p0+p1)
     role,hs,_,_,_,run=archive(w,t,k);expqb=qb1.get((w,t),'')
     peerct,pk,pn=other(last2[-1],t,m,k);prole,ph,_,_,_,_=archive(w,t,pk) if pk else ('','','','','','')
     adverse={'EXPLICIT_ADVERSE_PREGAME_REPORT','EXPLICIT_LIMITED_OR_QUESTIONABLE'}
     alignment=bool(role and expqb and prole and pk and hs not in adverse and ph not in adverse)
     matched=[]
     if alignment:
      for j in prev[-4:]:
       z=idx.get((j,t,k));zr,zh,_,_,_,_=archive(j,t,k)
       pr,phj,_,_,_,_=archive(j,t,pk);pc,pkk,pp=other(j,t,m,k)
       if z and eligible(z,m) and role==zr and prole==pr and expqb==qblead.get((j,t),'') and pk==pkk and zh not in adverse and phj not in adverse:
        matched.append(z)
     mh=matched[-2:]
     mratio=agg_ratio(mh,m) if len(mh)==2 else rb
     mshare=div(sum(num(z[m+'_count']) for z in mh),sum(num(z[m+'_pool']) for z in mh)) if len(mh)==2 else base_share
     # Context comparator: pregame opponent prior sack outcomes (not actual pressure or causal role).
     op=opp_map[w,t];sack,sw=prior_def(w,op);same_opp=[]
     if isfinite(sack):
      for j in prev[-4:]:
       z=idx.get((j,t,k));d,ds=prior_def(j,opp_map[j,t])
       if z and eligible(z,m) and isfinite(d):
        # choose closest prior opponent sack-outcome environment without fitted cutoff
        same_opp.append((abs(sack-d),-j,z,d))
     same_opp.sort(key=lambda z:(z[0],z[1]))
     env=same_opp[:2]
     eratio=agg_ratio([z[2] for z in env],m) if len(env)==2 else rb
     eshare=div(sum(num(z[2][m+'_count']) for z in env),sum(num(z[2][m+'_pool']) for z in env)) if len(env)==2 else base_share
     # direct direction check: no projected count; compares postgame share vs pooled past share.
     frozen.append(dict(week=w,game=game_map[w,t],team=t,player=name,player_key=k,position=pos,market=m,prior_weeks='|'.join(map(str,last2)),prior_role_share_older=r0,prior_role_share_latest=r1,prior_role_share_pooled=rb,prior_actual_share_older=share0,prior_actual_share_latest=share1,prior_actual_share_pooled=base_share,prior_count_older=c0,prior_count_latest=c1,prior_pool_older=p0,prior_pool_latest=p1,role_direction=sign(r1-r0),actual_share_history_direction=sign(share1-share0),prior_actual_qb=qblead.get((last2[-1],t),''),pregame_run=run,pregame_role=role,pregame_qb1=expqb,pregame_injury=hs,prior_leading_other_key=pk,prior_leading_other=pn,pregame_peer_role=prole,pregame_peer_injury=ph,matched_supported=int(len(mh)==2),matched_weeks='|'.join(str(z['week']) for z in mh),matched_role_ratio=mratio,matched_opportunity_share=mshare,prior_opp_sack_rate=fmt(sack),prior_opp_sack_weeks=sw,opponent_match_supported=int(len(env)==2),opponent_matched_weeks='|'.join(str(z[2]['week']) for z in env),opponent_matched_role_ratio=eratio,opponent_matched_opportunity_share=eshare,source_scope='PRIOR_ONLY_RETROSPECTIVE_ARCHIVE_PREVIEW_SELECTION_NO_CURRENT_ASSIGNMENT',flag_dimensions='|'.join(sorted(flag.get((t,norm(name)),set())))))
 wr('prior_frozen.csv',frozen);wr('prior_blocked.csv',bl)
 print('freeze',len(frozen),'prior blocked',len(bl),'role support',sum(x['matched_supported'] for x in frozen),'opponent support',sum(x['opponent_match_supported'] for x in frozen),'sha256',hashlib.sha256((o/'prior_frozen.csv').read_bytes()).hexdigest())
if mode in ('grade','all'):
 frozen=rd(o/'prior_frozen.csv')
 a=rd(o/'public_assignment_reconciled.csv'); idx={(int(z['week']),z['team'],z['player_key']):z for z in a if z['assignment_gate']=='QUALIFIED_EXACT_OFFICIAL_SNAP'}
 report=[];missing=[]
 for z in frozen:
  w,t,k,m=int(z['week']),z['team'],z['player_key'],z['market'];x=idx.get((w,t,k))
  # independent current opportunity grade even when current PFF row hidden. Never impute.
  c,b=getop(w,t,m,k);ash=div(c,b);currole=assignment_ratio(x,m) if x and eligible(x,m) else math.nan
  if not isfinite(ash):
   missing.append(dict(week=w,team=t,player=z['player'],player_key=k,market=m,reason='CURRENT_OFFICIAL_OPPORTUNITY_UNRESOLVED'));continue
  if not isfinite(currole):rolegate='CURRENT_ASSIGNMENT_NOT_VISIBLE_OR_UNQUALIFIED'
  else:rolegate='QUALIFIED_CURRENT_ASSIGNMENT'
  base=num(z['prior_role_share_pooled']);latest=num(z['prior_role_share_latest']);mr=num(z['matched_role_ratio']);er=num(z['opponent_matched_role_ratio']);bs=num(z['prior_actual_share_pooled'])
  r0=num(z['prior_role_share_older']);s0=num(z['prior_actual_share_older']);s1=num(z['prior_actual_share_latest'])
  pred_dir=int(z['role_direction']);prior_dir=int(z['actual_share_history_direction'])
  # Direct compare future opportunity versus pooled prior, direction of role change vs same empirical share.
  actual_dir=sign(ash-bs)
  ac=archive(w,t,k);latest_w=int(z['prior_weeks'].split('|')[-1]);older_w=int(z['prior_weeks'].split('|')[0]);ak=qblead.get((w,t),'');sameqb=bool(ak and ak==qblead.get((older_w,t),'') and ak==qblead.get((latest_w,t),''))
  pk=z['prior_leading_other_key'];pc,pkey,pn=other(w,t,m,k);peer_now=id_bykey.get((w,t,pk),{});peer_actual,pp=getop(w,t,m,pk)
  status='PRE_GAME_ROLE_QB_PEER_MATCHED' if z['matched_supported']=='1' else 'NOT_MATCHED_OR_FALLBACK'
  health='POSTGAME_HEALTH_NOT_CLEARED'
  if z['pregame_injury']=='EXPLICIT_FULL_PRACTICE_ONLY' and z['pregame_peer_injury']=='EXPLICIT_FULL_PRACTICE_ONLY':health='BOTH_EXPLICIT_FULL_PRACTICE_ONLY_POSTGAME_HEALTH_NOT_CLEARED'
  report.append(dict(**z,actual_count=fmt(c),actual_pool=fmt(b),actual_opportunity_share=ash,actual_share_direction=actual_dir,role_direction_correct=int(pred_dir==actual_dir),prior_share_direction_correct=int(prior_dir==actual_dir),share_baseline_abs_error=abs(bs-ash),share_latest_abs_error=abs(s1-ash),share_state_matched_abs_error=abs(num(z['matched_opportunity_share'])-ash),share_opp_matched_abs_error=abs(num(z['opponent_matched_opportunity_share'])-ash),actual_source_role_gate=rolegate,actual_role_fraction=fmt(currole),role_baseline_abs_error=fmt(sh(base,currole)),role_latest_abs_error=fmt(sh(latest,currole)),role_state_matched_abs_error=fmt(sh(mr,currole)),role_opp_matched_abs_error=fmt(sh(er,currole)),actual_qb_lead=ak,actual_qb_same_all3=int(sameqb),actual_qb_matches_pregame=int(bool(ak) and ak==z['pregame_qb1']),actual_leading_other_key=pkey,actual_leading_other=pn,actual_same_peer=int(bool(pk) and pk==pkey),actual_prior_peer_opportunities=fmt(peer_actual),actual_prior_peer_snap_count=peer_now.get('offense_snap_count',''),actual_sack_outcome_rate=fmt(actual_def(w,t)),state_window=status,health_limit=health))
 wr('chronological_grade.csv',report);wr('current_grade_blocked.csv',missing)
 # Named repeated summary only; no positional optimization. Current actual source is outcome-stratum only.
 summaries=[]
 def group_summary(rows,label):
  if not rows:return
  rr=[z for z in rows if z['actual_source_role_gate']=='QUALIFIED_CURRENT_ASSIGNMENT']
  def mean(key,rs):return statistics.mean(num(z[key]) for z in rs) if rs else ''
  summaries.append(dict(group=label,n_opportunity=len(rows),n_assignment=len(rr),role_dir_correct=sum(z['role_direction_correct'] for z in rows),prior_dir_correct=sum(z['prior_share_direction_correct'] for z in rows),share_baseline_mae=mean('share_baseline_abs_error',rows),share_latest_mae=mean('share_latest_abs_error',rows),share_role_matched_mae=mean('share_state_matched_abs_error',rows),share_opp_matched_mae=mean('share_opp_matched_abs_error',rows),role_baseline_mae=mean('role_baseline_abs_error',rr),role_latest_mae=mean('role_latest_abs_error',rr),role_state_matched_mae=mean('role_state_matched_abs_error',rr),role_opp_matched_mae=mean('role_opp_matched_abs_error',rr)))
 for m in ['target','rush']:
  r=[z for z in report if z['market']==m]
  group_summary(r,m+'_ALL')
  group_summary([z for z in r if z['actual_qb_same_all3']==1 and z['actual_same_peer']==1],m+'_ACTUAL_QB_AND_PEER_MATCH_EXPOST')
  group_summary([z for z in r if z['matched_supported']=='1'],m+'_PRE_GAME_STATE_SUPPORTED')
  group_summary([z for z in r if z['opponent_match_supported']=='1'],m+'_PRIOR_OPP_SACK_MATCH_SUPPORTED')
  for w in range(13,17):group_summary([z for z in r if int(z['week'])==w],m+'_W'+str(w))
 wr('paired_summary.csv',summaries)
 named=collections.defaultdict(list)
 for z in report:named[z['player_key'],z['market']].append(z)
 for (k,m),z in sorted(named.items()):
  if len(z)>=2:group_summary(z,k+'|'+m)
 wr('named_repeated_summary.csv',[z for z in summaries if '|' in z['group']])
 print('grade',len(report),'blocked',len(missing),'actual assignments',sum(z['actual_source_role_gate']=='QUALIFIED_CURRENT_ASSIGNMENT' for z in report))
 for z in summaries[:16]:print(z)
