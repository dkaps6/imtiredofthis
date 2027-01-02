"""V86: exact named opportunity conversion by explicit play-description type.
Source requirements: V80 gamebooks and parser + V81 identity/event gates + V84 type/role and V85 source/availability.
No odds, betting, production, rankings, broad QB mean re-test, generic opponent adjustment.
Run prepare, freeze, grade separately. All current outcomes excluded from freeze.
"""
import csv, collections as C, hashlib, json, math, re, statistics as S, sys, types
from pathlib import Path
root=Path(sys.argv[2] if len(sys.argv)>2 else '.').resolve();o=root/'v86/out';o.mkdir(parents=True,exist_ok=True);mode=sys.argv[1]
def rd(p):return list(csv.DictReader(open(p,encoding='utf-8-sig')))
def wr(p,rows):
 if not rows: raise ValueError(p)
 with open(o/p,'w',newline='',encoding='utf8') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n');w.writeheader();w.writerows(rows)
def truth(v):return str(v).lower() in ('true','1')
def f(v):
 try:return float(v)
 except (ValueError,TypeError):return math.nan
def n(v):return int(float(v))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def norm(s):return re.sub('[^a-z0-9]','',s.lower())
G={(n(z['week']),z['team']):z for z in rd(root/'v81/out/source_gates.csv')}
E=rd(root/'v80/out/events.csv')
EV={(n(z['week']),z['game'],z['team'],n(z['line'])):z for z in E}
assert len(EV)==len(E)
R=C.defaultdict(list);RO={}
for z in rd(root/'v81/out/identity_roster.csv'):
 if z['identity_gate']=='JERSEY_SHORT_CORROBORATED':
  R[n(z['week']),z['team'],z['canonical_short']].append(z);RO[n(z['week']),z['team'],z['identity_key']]=z
def ident(w,t,k):
 k='Bi.Robinson' if t=='ATL' and k=='B.Robinson' else k
 z=R.get((w,t,k),[]);return z[0] if len(z)==1 else None
T={(n(z['week']),z['game'],z['team'],n(z['source_line'])):z for z in rd(root/'v84/out_extended/named_intended_target_types.csv') if z['pair_mass_gate']=='QUALIFIED_EXACT_V81_PAIR'}
F={(n(z['week']),z['team'],z['player_key']):z for z in rd(root/'v85/out/full_historical_identity_state.csv')}
V83={(n(z['week']),z['team'],z['player_key']):z for z in rd(root/'v83/out/full_official_field.csv')}
Q={(n(z['week']),z['team']):z for z in rd(root/'v84/out_extended/qb_pair_mass.csv')}
A={}
for w in range(11,17):
 for z in rd(root/f'v81/out/named_context_w{w}.csv'):
  if z['market'] in ('rush','target') and truth(z['identity_gate']=='JERSEY_SHORT_CORROBORATED') and z['all']!='' and truth(G[w,z['team']][z['market']+'_gate']):A[w,z['team'],z['market'],z['player_key']]=n(z['all'])
# Positive named route/assignment context preserved as separate observation, not part of type inference.
RW={(n(z['week']),z['team'],z['player_key']):(z['access'],z['source_snaps'],'ORIGINAL_RW') for z in rd(root/'v84/out_extended/full_named_earning_field.csv') if z['source']=='ROTOWIRE_ROUTES' and z['source_gate']=='QUALIFIED_SOURCE_ACCESS_AND_OFFICIAL_TARGETS'}
for z in rd(root/'v85/out/zero_route_recovery.csv'):
 if z['gate']=='RECOVERED_NATIVE_ROUTE_OFFICIAL_ZERO':RW[n(z['week']),z['team'],z['player_key']]=(z['routes'],z['provider_snaps'],'RECOVERED_ZERO_RW')
PFF={(n(z['week']),z['team'],z['player_key']):z for z in rd(root/'v83/out/public_assignment_reconciled.csv') if z['assignment_gate']=='QUALIFIED_EXACT_OFFICIAL_SNAP'}
# Reuse original V80 exact parser, capture derived event body and independent box catches only.
# No raw prose output; source URLs/line and extracted facts.
def parser():
 p=root/'v80/prism_situation_replay_v80.py';s=p.read_text()
 changes=[("events.append(a)","a['_source_body']=body;events.append(a)"),("sack=int(a[5]) if section=='pass' else 0","sack=int(a[5]) if section=='pass' else int(a[3]) if section=='target' else 0"),("official_yards=ex.get(raw,(0,0,0))[1]","official_yards=ex.get(raw,(0,0,0))[1],official_catches=ex.get(raw,(0,0,0))[2] if kind=='target' else ''")]
 for x,y in changes:
  assert s.count(x)==1,x;s=s.replace(x,y)
 mod=types.ModuleType('v80_capture');mod.__file__=str(p);exec(compile(s,str(p),'exec'),mod.__dict__);return mod,sha(p)
def gain(s):
 # only first statistical gain in initial named play; lateral attribution blocked before this point
 m=re.search(r'\bfor\s+(-?\d+)\s+yards?\b|\bfor no gain\b',s,re.I)
 return (int(m[1]) if m[1] is not None else 0) if m else None
def actual_event(e,body):
 m=e['kind'];w=n(e['week']);t=e['team'];k=(w,e['game'],t,n(e['line']))
 if m=='pass' and e['target']:
  typ=T.get(k);a=ident(w,t,e['actor']);b=ident(w,t,e['target'])
  if not typ or not a or not b or typ['player_key']!=b['identity_key'] or typ['qb_key']!=a['identity_key']:return None
  dep,dr=typ['target_depth'],typ['target_direction'];pattern=re.escape(e['actor'])+r'\s+pass(?:es)?\b(.*?)\b(?:to|intended for)\s+'+re.escape(e['target'])+r'(?=\W|$)(.*)'
  p=re.search(pattern,body,re.I);status='';y=None;cat='UNKNOWN'
  if p:
   if re.search(r'\blateral(?:s|ed)?\b',body,re.I):status='LATERAL_UNRESOLVED'
   elif re.search(r'\bincomplete\b|\bintercepted\b',p[1],re.I) or re.match(r'\s*INTERCEPTED\b',p[2],re.I):y=0;status='INCOMPLETE_OR_INTERCEPTED'
   elif 'intended for' in p[0].lower():status='INTENDED_UNRESOLVED'
   else:
    y=gain(p[2]);status='COMPLETE' if y is not None else 'GAIN_UNRESOLVED'
   if typ['type_gate']=='EXACT_SOURCE_TARGET_TYPE_TOKEN':cat=dep # direct short/deep; six-way thin retained
  return ('target',b,a['identity_key'],cat,dep+'_'+dr,y,int(status=='COMPLETE') if y is not None else None,status or 'EXACT_PASS_BODY_UNRESOLVED')
 if m=='rush' and truth(G[w,t]['rush_gate']):
  a=ident(w,t,e['actor'])
  if not a:return None
  p=re.search(re.escape(e['actor'])+r'\s+(.*)',body,re.I);y=None;cat='UNKNOWN';fine='UNKNOWN';status='RUSH_BODY_UNRESOLVED'
  if p:
   st=p[1];lane=re.match(r'(left|right) (end|tackle|guard)\b|up the middle\b',st,re.I)
   if lane:
    fine=lane[0].lower().replace(' ','_');cat='OUTSIDE_END' if lane[2]=='end' else 'TACKLE' if lane[2]=='tackle' else 'INTERIOR' # guard + middle, no assignment assertion
   elif e['subtype']=='scramble':cat=fine='SCRAMBLE'
   elif e['subtype']=='kneel':cat=fine='KNEEL'
   elif e['subtype']=='aborted':cat=fine='ABORTED'
   if re.search(r'\blateral(?:s|ed)?\b',st,re.I):status='LATERAL_UNRESOLVED'
   else:
    y=gain(st);status='RUSH_GAIN' if y is not None else 'RUSH_GAIN_UNRESOLVED'
  return 'rush',a,'',cat,fine,y,None,status
 return None
if mode=='prepare':
 mod,parser_sha=parser();rows=[];of=[];seen=set();skipped=C.Counter()
 for game in mod.read_games():
  es,gg,detail,_,_=mod.parse(game)
  for e in es:
   k=(n(e['week']),e['game'],e['team'],n(e['line']));ref=EV[k];seen.add(k)
   assert all(str(e[a])==str(ref[a]) for a in ['kind','actor','target','subtype','quarter','clock_sec','down','distance','score_diff']),k
   v=actual_event(e,e['_source_body'])
   if not v:skipped[(e['kind'],e['subtype'])]+=1;continue
   m,b,q,cat,fine,y,c,status=v
   rows.append(dict(week=e['week'],game=e['game'],team=e['team'],market=m,player=b['player'],player_key=b['identity_key'],position=b['position'],qb_key=q,category=cat,fine_category=fine,subtype=e['subtype'],down=e['down'],distance=e['distance'],score_state=e['score_state'],quarter=e['quarter'],two_minute=e['two_minute'],yards=y if y is not None else '',catch=c if c is not None else '',parse_gate=status,source_line=e['line'],source=game['url']))
  for z in detail:
   if z['kind'] not in ('rush','target'):continue
   w,t,m=n(z['week']),z['team'],z['kind'];b=ident(w,t,z['official_short'])
   if b and truth(G[w,t][m+'_gate']):of.append(dict(week=w,game=z['game'],team=t,market=m,player_key=b['identity_key'],player=b['player'],position=b['position'],official_count=z['official_count'],official_yards=z['official_yards'],official_catches=z['official_catches'],official_short=z['official_short'],source=G[w,t]['source']))
 assert seen==set(EV)
 wr('event_conversion.csv',rows);wr('official_conversion_reference.csv',of)
 B=C.defaultdict(list)
 for z in rows:B[n(z['week']),z['team'],z['market'],z['player_key']].append(z)
 per=[];pref=C.defaultdict(list);pt=C.defaultdict(list)
 for z in of:pref[n(z['week']),z['team'],z['market'],z['player_key']].append(z)
 for k in sorted(set(B)|set(pref)):
  b=B[k];z=pref[k][0] if len(pref[k])==1 else {};w,t,m,K=k;r=RO.get((w,t,K),{})
  ny=sum(v['yards']!='' for v in b);tot=sum(n(v['yards']) for v in b if v['yards']!='');co=sum(n(v['catch']) for v in b if v['catch']!='')
  exact=bool(z) and n(z['official_count'])==len(b) and ny==len(b) and n(z['official_yards'])==tot and (m=='rush' or n(z['official_catches'])==co)
  gate='EXACT_COUNT_CATCH_YARD' if exact else 'BLOCKED_REFERENCE_OR_EVENT_RECONCILIATION'
  all_types=all(v['category']!='UNKNOWN' for v in b)
  # Official total includes kneels; compare non-kneel/nonaborted named carries only as event-level derived outcome.
  eligible=[v for v in b if m=='target' or v['subtype'] not in ('kneel','aborted','scramble')]
  per.append(dict(week=w,game=G[w,t]['game'],team=t,market=m,player=r.get('player',z.get('player','')),player_key=K,position=r.get('position',''),events=len(b),parsed_yards=tot,parsed_catches=co if m=='target' else '',unparsed=len(b)-ny,official_count=z.get('official_count',''),official_yards=z.get('official_yards',''),official_catches=z.get('official_catches',''),gate=gate,all_categories_known=int(all_types),eligible_events=len(eligible),eligible_yards=sum(n(v['yards']) for v in eligible if v['yards']!=''),eligible_catches=co if m=='target' else '',unknown_category=sum(v['category']=='UNKNOWN' for v in eligible),official_snaps=r.get('offense_snap_count',''),source=G[w,t]['source']))
 wr('named_conversion_gate.csv',per)
 # Scope gate by all named counts, yards, catches to avoid selected denominator in opponent context.
 for p in per:pt[n(p['week']),p['team'],p['market']].append(p)
 tg=[]
 for (w,t,m),p in sorted(pt.items()):
  total=sum(n(z['official_count']) for z in p if z['official_count']!='')
  g=next(x for x in rd(root/'v80/out/gates.csv') if n(x['week'])==w and x['team']==t)
  valid=total==n(g[m+'_official']) and all(z['gate']=='EXACT_COUNT_CATCH_YARD' for z in p)
  tg.append(dict(week=w,team=t,market=m,named_rows=len(p),exact_named_rows=sum(z['gate']=='EXACT_COUNT_CATCH_YARD' for z in p),official_count=total,original_team_count=g[m+'_official'],all_named_conversion_gate=int(valid),source=G[w,t]['source']))
 wr('team_conversion_gate.csv',tg)
 print('parser sha',parser_sha,'events',len(rows),'official reference rows',len(of),'named exact',C.Counter((z['market'],z['gate']) for z in per),'team gates',C.Counter((x['market'],x['all_named_conversion_gate']) for x in tg),'event categories',C.Counter((z['market'],z['category']) for z in rows),'skipped',skipped)

# Chronological replay. Current exact outcome data loaded only on grade path; freeze iterates historical keys < week.
if mode in ('freeze','grade'):
 cutoff=int(sys.argv[3]) if mode=='freeze' and len(sys.argv)>3 else None
 if cutoff:
  # Independent temporal replay: strip current/future actual maps before candidate formation; only schedule and pregame role/report remain.
  RO={k:v for k,v in RO.items() if k[0]<cutoff};A={k:v for k,v in A.items() if k[0]<cutoff};Q={k:v for k,v in Q.items() if k[0]<cutoff};RW={k:v for k,v in RW.items() if k[0]<cutoff};PFF={k:v for k,v in PFF.items() if k[0]<cutoff};V83={k:v for k,v in V83.items() if k[0]<cutoff}
  F={k:({x:y for x,y in v.items() if not x.startswith('actual_') and not x.startswith('exact_current_')} if k[0]==cutoff else v) for k,v in F.items() if k[0]<=cutoff}
 rows=rd(o/'event_conversion.csv');ng=rd(o/'named_conversion_gate.csv');teamgate={(n(z['week']),z['team'],z['market']):truth(z['all_named_conversion_gate']) for z in rd(o/'team_conversion_gate.csv')}
 N={(n(z['week']),z['team'],z['market'],z['player_key']):z for z in ng if not cutoff or n(z['week'])<cutoff}
 if cutoff:teamgate={k:v for k,v in teamgate.items() if k[0]<cutoff};rows=[z for z in rows if n(z['week'])<cutoff]
 EE=C.defaultdict(list)
 for z in rows:EE[n(z['week']),z['team'],z['market'],z['player_key']].append(z)
 CAT={'target':['short','deep'],'rush':['INTERIOR','TACKLE','OUTSIDE_END']}
 SCOPE={'RB','WR','TE','FB','TE/FB','FB/TE'}
 hist=C.defaultdict(list);sched=C.defaultdict(list)
 for w,t,k in RO:hist[t,k].append(w)
 for w,t in G:sched[t].append(w)
 for t in sched:sched[t]=sorted(set(sched[t]))
 for k in hist:hist[k]=sorted(set(hist[k]))
 def opp(w,t):return next(x for x in G[w,t]['game'].split('-') if x!=t)
 def one(w,t,m,k):
  z=N.get((w,t,m,k));a=EE[w,t,m,k];r=RO.get((w,t,k),{})
  if not z or z['gate']!='EXACT_COUNT_CATCH_YARD' or not truth(r.get('offense_snap_count','')!='' and f(r['offense_snap_count'])>0):return None
  b=[x for x in a if m=='target' or x['subtype'] not in ('kneel','aborted','scramble')]
  if not b or any(x['category'] not in CAT[m] for x in b):return None
  return b
 def safe_zero(w,t,m,k):
  r=RO.get((w,t,k),{});v=F.get((w,t,k),{});official=A.get((w,t,m,k))
  # For rush, zero exact V81 total excludes kneel but may include scramble; zero only independently known.
  return (official==0 and f(r.get('offense_snap_count'))>0) or (v.get('actual_state')=='CONFIRMED_NOT_ACTIVE' and truth(G[w,t][m+'_gate']))
 def totals(a,m):
  return len(a),sum(n(x['yards']) for x in a),sum(n(x['catch']) for x in a) if m=='target' else 0
 def groups(a,m):return {c:totals([x for x in a if x['category']==c],m) for c in CAT[m]}
 def getq(w,t):return Q.get((w,t),{}).get('dominant_qb','')
 def expected_qb(w,t):
  q=[k for (j,tm,k),row in F.items() if (j,tm)==(w,t) and row['pregame_role']=='QB1' and row['position']=='QB']
  return q[0] if len(q)==1 else ''
 def pstate(w,t,k):
  r=F.get((w,t,k),{})
  return r.get('pregame_role',''),r.get('pregame_report','')
 def type_rates(a,cat,m,player_mean,player_catch):
  v=groups(a,m);r={};c={}
  for k in cat:
   z=v[k];r[k]=(z[1]+5*player_mean)/(z[0]+5);c[k]=(z[2]+5*player_catch)/(z[0]+5)
  return v,r,c
 def prior_opponent(w,t,m):
  # Entire prior opposing offense ledger only if all named counts/yards/catches reconcile.
  o=opp(w,t);p=[j for j in sched[o] if j<w][-2:];a=[];valid=[]
  for j in p:
   tm=opp(j,o)
   if not teamgate.get((j,tm,m)):continue
   a+= [z for (jj,tt,mm,kk),zz in EE.items() if (jj,tt,mm)==(j,tm,m) for z in zz if z['category'] in CAT[m]]
   valid.append(j)
  return valid,groups(a,m)
 if mode=='freeze':
  frozen=[];blocked=[]
  for w,t in sorted(G):
   if w<13 or (cutoff and w!=cutoff):continue
   ww=[j for j in sched[t] if j<w];last=ww[-2:];window=ww[-4:]
   opponent={m:prior_opponent(w,t,m) for m in CAT}
   for (tt,k),hh in sorted(hist.items()):
    if tt!=t:continue
    past=[j for j in hh if j<w]
    if not past:continue
    r=RO[past[-1],t,k]
    if r['position'] not in SCOPE:continue
    ro,st=pstate(w,t,k)
    for m in CAT:
     games={j:one(j,t,m,k) for j in window}
     # Exact postgame history only; known official zero remains separate from conditional rate history.
     qual=[j for j in window if games[j]]
     latest=[j for j in last if games.get(j) or safe_zero(j,t,m,k)]
     if len(last)!=2 or len(latest)!=2 or len(qual)<3:
      blocked.append(dict(week=w,team=t,market=m,player=r['player'],player_key=k,position=r['position'],last_two='|'.join(map(str,last)),qualified_history='|'.join(map(str,qual)),reason='NOT_THREE_PRIOR_POSITIVE_EXACT_CONVERSION_AND_TWO_LATEST_COUNTS',pregame_role=ro,pregame_report=st));continue
     a=[x for j in qual for x in games[j]];b=[x for j in last for x in (games.get(j) or [])]
     N0,Y0,C0=totals(a,m);N2,Y2,C2=totals(b,m)
     if N0<8 or N2==0:
      blocked.append(dict(week=w,team=t,market=m,player=r['player'],player_key=k,position=r['position'],last_two='|'.join(map(str,last)),qualified_history='|'.join(map(str,qual)),reason='PRIOR_CONVERSION_SUPPORT_UNDER_8_OR_LATEST_ZERO',pregame_role=ro,pregame_report=st));continue
     py=Y0/N0;pc=C0/N0;gg,rr,cc=type_rates(a,CAT[m],m,py,pc);gg2=groups(b,m)
     # Recent mixture differs from estimation window; identical opportunities on every comparator.
     mix={c:gg2[c][0]/N2 for c in CAT[m]}
     my=sum(mix[c]*rr[c] for c in CAT[m]);mc=sum(mix[c]*cc[c] for c in CAT[m])
     # Category support direct named history not role proxy; primary sensitivity min 2 distinct prior games per type used.
     sup={c:sum(any(x['category']==c for x in games[j]) for j in qual) for c in CAT[m]}
     # Separate exact named previous same defense: never generic opponent multipliers.
     same=[j for j in qual if opp(j,t)==opp(w,t)]
     vprev=[x for j in same for x in games[j]]
     sg=groups(vprev,m);ss={c:sg[c][0] for c in CAT[m]}
     priorop,og=opponent[m]
     mixop=sum(mix[c]*og[c][1]/og[c][0] for c in CAT[m] if og[c][0]) if len(priorop)==2 and all(og[c][0]>0 for c in CAT[m] if mix[c]>0) else None
     qa=[getq(j,t) for j in qual];flags=sorted({x for j in qual for x in V83.get((j,t,k),{}).get('prior_flag_dimensions','').split('|') if x})
     # Sources and factors in one frozen player ledger. No current route, target, or actual opponent conversion.
     frozen.append(dict(week=w,game=G[w,t]['game'],team=t,opponent=opp(w,t),market=m,player=r['player'],player_key=k,position=r['position'],pregame_role=ro,pregame_report=st,expected_qb=expected_qb(w,t),prior_qb='|'.join(qa),prior_weeks='|'.join(map(str,qual)),recent_weeks='|'.join(map(str,last)),prior_n=N0,prior_yards=Y0,prior_catches=C0 if m=='target' else '',recent_n=N2,recent_yards=Y2,recent_catches=C2 if m=='target' else '',count_forecast=N2/2,baseline_ypt=py,baseline_catch=pc if m=='target' else '',recent_ypt=Y2/N2,recent_catch=C2/N2 if m=='target' else '',type_mixture_ypt=my,type_mixture_catch=mc if m=='target' else '',prior_category_counts=json.dumps(gg,separators=(',',':')),recent_category_counts=json.dumps(gg2,separators=(',',':')),category_rate=json.dumps(rr,separators=(',',':')),category_catch=json.dumps(cc,separators=(',',':')),category_game_support=json.dumps(sup,separators=(',',':')),mix=json.dumps(mix,separators=(',',':')),all_used_types_repeat=int(all(sup[c]>=2 for c in CAT[m] if mix[c]>0)),same_named_opponent_weeks='|'.join(map(str,same)),same_named_opponent_counts=json.dumps(sg,separators=(',',':')),opponent_prior_weeks='|'.join(map(str,priorop)),opponent_prior_category_counts=json.dumps(og,separators=(',',':')),opponent_prior_mixture_ypt=mixop if mixop is not None else '',prior_flags='|'.join(flags),prior_offense_snaps='|'.join(RO.get((j,t,k),{}).get('offense_snap_count','') for j in qual),prior_rw_routes='|'.join(RW.get((j,t,k),('','',''))[0] for j in qual),prior_pff_access='|'.join(PFF.get((j,t,k),{}).get('receive' if m=='target' else 'rush','') for j in qual),limit='RETROSPECTIVE_NOT_HEALTH_CLEARED_NO_OPPONENT_ADJUSTMENT'))
  name='frozen_named_conversion.csv' if not cutoff else f'temporal_freeze_w{cutoff}.csv'
  if frozen:wr(name,frozen)
  wr('prior_blocks.csv' if not cutoff else f'temporal_blocks_w{cutoff}.csv',blocked)
  print('freeze',len(frozen),'blocked',len(blocked),'sha',sha(o/name) if frozen else 'NO_QUALIFIED')
 if mode=='grade':
  zz=rd(o/'frozen_named_conversion.csv');out=[];un=[];decs=[];context=[];qbrows=[]
  for z in zz:
   w,t,m,k=n(z['week']),z['team'],z['market'],z['player_key'];a=one(w,t,m,k);zero=safe_zero(w,t,m,k)
   if not a and not zero:
    un.append(dict(week=w,team=t,market=m,player=z['player'],player_key=k,reason='CURRENT_UNQUALIFIED_OR_NONZERO_TYPE_UNRESOLVED',current_gate=N.get((w,t,m,k),{}).get('gate','NO_EXACT_REFERENCE')));continue
   a=a or [];cnt,y,c=totals(a,m);p=f(z['baseline_ypt']);r=f(z['recent_ypt']);v=f(z['type_mixture_ypt']);q=f(z['count_forecast']);pc=f(z['baseline_catch']);vc=f(z['type_mixture_catch'])
   cg=groups(a,m);before=json.loads(z['prior_category_counts']);rr=json.loads(z['category_rate']);cc=json.loads(z['category_catch']);mix=json.loads(z['mix']);support=json.loads(z['category_game_support'])
   cur_y=y/cnt if cnt else None;cur_c=c/cnt if cnt else None
   oracle=sum(cg[x][0]/cnt*rr[x] for x in CAT[m]) if cnt else None
   oracle_c=sum(cg[x][0]/cnt*cc[x] for x in CAT[m]) if cnt else None
   # Same fixed count baseline applies to both estimates, including verified current zero rows.
   be=abs(q*p-y);me=abs(q*v-y);recent_e=abs(q*r-y)
   actual_sr='POSITIVE_CONVERSION' if cnt else 'OFFICIAL_ZERO'
   oppp=f(z['opponent_prior_mixture_ypt']);sr=RO.get((w,t,k),{});rw=RW.get((w,t,k),('','',''));pf=PFF.get((w,t,k),{})
   d=dict(**z,actual_count=cnt,actual_yards=y,actual_catches=c if m=='target' else '',actual_scope=actual_sr,actual_ypt=cur_y if cnt else '',actual_catch=cur_c if cnt and m=='target' else '',actual_category_counts=json.dumps(cg,separators=(',',':')),actual_qb=getq(w,t),expected_qb_match=int(bool(z['expected_qb']) and z['expected_qb']==getq(w,t)),actual_offense_snaps=sr.get('offense_snap_count',''),actual_rw_routes=rw[0],actual_rw_scope=rw[2],actual_pff_access=pf.get('receive' if m=='target' else 'rush',''),actual_state=F.get((w,t,k),{}).get('actual_state','UNRESOLVED'),baseline_yard_pred=q*p,mixture_yard_pred=q*v,recent_yard_pred=q*r,baseline_yard_error=be,mixture_yard_error=me,recent_yard_error=recent_e,baseline_rate_error=abs(p-cur_y) if cnt else '',mixture_rate_error=abs(v-cur_y) if cnt else '',recent_rate_error=abs(r-cur_y) if cnt else '',actual_type_oracle_rate_error=abs(oracle-cur_y) if cnt else '',baseline_catch_rate_error=abs(pc-cur_c) if cnt and m=='target' else '',mixture_catch_rate_error=abs(vc-cur_c) if cnt and m=='target' else '',actual_type_oracle_catch_rate_error=abs(oracle_c-cur_c) if cnt and m=='target' else '',actual_type_all_repeat=int(all(support[x]>=2 for x in CAT[m] if cg[x][0]>0)),source=G[w,t]['source'])
   out.append(d)
   if cnt:
    # Exact actual rate change from historical pooled rate, decompose common category mix and within-type conversion.
    # New/disappeared categories retained in separate nonoverlap term; no invented rate.
    mix_effect=within_effect=residual=0.;all_common=True
    for x in CAT[m]:
     nc,yc,_=cg[x];nb,yb,_=before[x];np=n(z['prior_n']);aweight=nc/cnt;bweight=nb/np
     if nc and nb:
      ar=yc/nc;br=yb/nb;mx=(aweight-bweight)*(ar+br)/2;wi=(ar-br)*(aweight+bweight)/2;re=0
     else:
      all_common=False;mx=wi=0;re=yc/cnt-yb/np
     mix_effect+=mx;within_effect+=wi;residual+=re
     decs.append(dict(week=w,team=t,market=m,player=z['player'],player_key=k,category=x,prior_count=nb,actual_count=nc,prior_yards=yb,actual_yards=yc,prior_weight=bweight,actual_weight=aweight,prior_rate=yb/nb if nb else '',actual_rate=yc/nc if nc else '',mix_effect=mx,within_type_effect=wi,nonoverlap_effect=re,source=G[w,t]['source']))
    assert abs((cur_y-p)-(mix_effect+within_effect+residual))<1e-9
    # Opponent context is descriptive only, not a forecast. Same-player previous-opponent support is immutable prior cohort.
    same=json.loads(z['same_named_opponent_counts']);sgn=sum(x[0] for x in same.values());sgy=sum(x[1] for x in same.values())
    context.append(dict(week=w,team=t,opponent=z['opponent'],market=m,player=z['player'],player_key=k,prior_rate=p,actual_rate=cur_y,delta=cur_y-p,mix_effect=mix_effect,within_type_effect=within_effect,nonoverlap=residual,dominant=max([('MIX',abs(mix_effect)),('WITHIN_TYPE',abs(within_effect)),('NONOVERLAP',abs(residual))],key=lambda x:x[1])[0],all_categories_overlap=int(all_common),actual_n=cnt,prior_n=z['prior_n'],opponent_prior_type_mixture_rate=oppp if math.isfinite(oppp) else '',same_named_opponent_weeks=z['same_named_opponent_weeks'],same_named_opponent_n=sgn,same_named_opponent_rate=sgy/sgn if sgn else '',source=G[w,t]['source']))
  wr('graded_named_conversion.csv',out);wr('current_blocks.csv',un);wr('category_decomposition.csv',decs);wr('named_conversion_mechanisms.csv',context)
  # Actual named QB-to-recipient conversion ledger only, independent of generic QB forecasting. Exact recipient box gates required.
  pair=C.defaultdict(list)
  for z in rows:
   key=n(z['week']),z['team'],'target',z['player_key']
   if z['market']=='target' and z['category'] in CAT['target'] and N.get(key,{}).get('gate')=='EXACT_COUNT_CATCH_YARD':pair[key[0],key[1],z['qb_key'],z['player_key'],z['category']].append(z)
  for (w,t,q,k,cat),a in sorted(pair.items()):
   nn,yy,cp=totals(a,'target')
   qbrows.append(dict(week=w,team=t,qb_key=q,player=a[0]['player'],player_key=k,category=cat,targets=nn,catches=cp,yards=yy,ypt=yy/nn,catch_rate=cp/nn,scope='EXACT_RECIPIENT_BOX_SELECTED_TARGETS_NOT_QB_TOTAL',source=a[0]['source']))
  wr('qb_recipient_type_conversion.csv',qbrows)
  def summ(label,m,met,aa,b1,b2):
   rows=[z for z in aa if z[b1]!='' and z[b2]!='']
   if not rows:return None
   b=[float(z[b1]) for z in rows];p=[float(z[b2]) for z in rows];d=[y-x for x,y in zip(b,p)]
   return dict(market=m,cohort=label,metric=met,n=len(rows),players=len({z['player_key'] for z in rows}),team_games=len({(z['week'],z['team']) for z in rows}),baseline_error=S.mean(b),alternative_error=S.mean(p),better=sum(x<-1e-10 for x in d),worse=sum(x>1e-10 for x in d),ties=sum(abs(x)<=1e-10 for x in d))
  summary=[]
  for m in CAT:
   a=[z for z in out if z['market']==m];p=[z for z in a if z['actual_count']>0]
   cohorts=[('ALL_EXACT_INCL_ZERO',a),('POSITIVE',p),('MIX_TYPES_REPEAT',[z for z in p if truth(z['all_used_types_repeat'])]),('CURRENT_TYPES_REPEAT_ORACLE',[z for z in p if truth(z['actual_type_all_repeat'])]),('PREGAME_SAME_EXPECTED_QB_ACTUAL',[z for z in p if truth(z['expected_qb_match'])]),('PRIOR_V75_FLAGS',[z for z in p if z['prior_flags']])]+[(f'W{w}',[z for z in p if n(z['week'])==w]) for w in range(13,17)]
   for co,aa in cohorts:
    for met,b1,b2 in [('YARDS_FIXED_COUNT_MIX','baseline_yard_error','mixture_yard_error'),('YARDS_FIXED_COUNT_RECENT','baseline_yard_error','recent_yard_error'),('RATE_MIX','baseline_rate_error','mixture_rate_error'),('RATE_ACTUAL_TYPE_ORACLE_NOT_PREGAME','baseline_rate_error','actual_type_oracle_rate_error')]+([('CATCH_RATE_MIX','baseline_catch_rate_error','mixture_catch_rate_error'),('CATCH_RATE_ACTUAL_TYPE_ORACLE_NOT_PREGAME','baseline_catch_rate_error','actual_type_oracle_catch_rate_error')] if m=='target' else []):
     r=summ(co,m,met,aa,b1,b2)
     if r:summary.append(r)
  wr('paired_summary.csv',summary)
  print('graded',len(out),'blocked',len(un),'positive',len(context),'qb pair types',len(qbrows))
