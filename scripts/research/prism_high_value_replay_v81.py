#!/usr/bin/env python3
"""Named high-value opportunity replay. Strict prior-week predictors; current gates used only to grade.
V80 exact event ledger + V81 coordinate and identity overlays. No yards, TD or betting projections.
"""
import csv,collections as C,sys,pathlib,json,math
B=pathlib.Path(sys.argv[1]) if len(sys.argv)>1 else pathlib.Path(__file__).parent.parent/'v80'/'out'
O=pathlib.Path(sys.argv[2]) if len(sys.argv)>2 else pathlib.Path(__file__).parent/'out'
def read(p):return list(csv.DictReader(open(p)))
def write(n,rows):
 if not rows:return
 with open(O/n,'w',newline='') as f:
  w=csv.DictWriter(f,list(dict.fromkeys(k for r in rows for k in r)));w.writeheader();w.writerows(rows)
def key(r):return int(r['week']),r['game'],r['team']
G={key(r):r for r in read(O/'source_gates.csv')}
I=C.defaultdict(dict);names={};pos={}
for r in read(O/'identity_roster.csv'):
 I[key(r)][r['short']]=r
 if r['identity_key']:
  k=r['identity_key'];names[k]=r['player'] if r['player']!=r['short'] or k not in names else names[k];pos[k]=r['position']
def ident(k,n):
 if not n:return 'UNNAMED'
 return I[k].get(n,{}).get('identity_key') or 'UNRESOLVED:'+k[2]+':'+n
def truth(x):return str(x).lower() in {'true','1'}
co={(key(r),r['line']):r for r in read(O/'event_coordinates.csv')}
S=C.defaultdict(C.Counter);pools=C.Counter();pairs=C.defaultdict(C.Counter)
markets=['rush','target','pass']
contexts=['all','rz20','inside10','goal5','gtg','late_short','late_medium','late_long','opening2']
def eligible(k,m,c):
 g=G[k]
 return truth(g[{'rush':'rush_gate','target':'target_gate','pass':'pass_gate'}[m]]) and truth(g['coordinate_gate']) and (c!='opening2' or truth(g['drive_clock_gate']))
for w in range(11,17):
 for e in read(B/f'events_w{w}.csv'):
  k=key(e);a=co[k,e['line']]
  if not truth(a['field_verified']):continue
  y=int(a['yards_to_goal']);d=int(e['down']);dist=y if e['distance']=='Goal' else int(e['distance'])
  ctx=['all']
  for c,ok in [('rz20',y<=20),('inside10',y<=10),('goal5',y<=5),('gtg',truth(a['goal_to_go'])),('late_short',d>=3 and dist<=2),('late_medium',d>=3 and 3<=dist<=6),('late_long',d>=3 and dist>=7),('opening2',truth(a['drive_verified']) and int(a['drive_num'])<=2)]:
   if ok:ctx.append(c)
  mm=[]
  if e['kind']=='rush' and e['subtype']!='kneel':mm.append(('rush',e['actor']))
  if e['kind']=='pass':
   mm.append(('pass',e['actor']))
   if e['target']:mm.append(('target',e['target']))
  for m,n in mm:
   p=ident(k,n)
   for c in ctx:
    S[k,m,c][p]+=1;pools[k,m,c]+=1
    if m=='target':pairs[k,c][ident(k,e['actor']),p]+=1
# Full named roster/events union, each count is raw observed with explicit reconciliation flag.
ledger=[];mass=[];pairrows=[]
for k in sorted(G):
 keys={r['identity_key'] or 'UNRESOLVED:'+k[2]+':'+r['short']:r for r in I[k].values()}
 for m in markets:
  for c in contexts:
   actual=S[k,m,c]
   assert sum(actual.values())==pools[k,m,c]
   mass.append(dict(week=k[0],game=k[1],team=k[2],market=m,context=c,pool=pools[k,m,c],named_sum=sum(v for p,v in actual.items() if not p.startswith(('UNRESOLVED','UNNAMED'))),unknown_sum=sum(v for p,v in actual.items() if p.startswith(('UNRESOLVED','UNNAMED'))),qualified=int(eligible(k,m,c)),mass_ok=1))
  for p in sorted(set(keys)|set(S[k,m,'all'])):
   r=keys.get(p,{})
   # QB pass identities + all skill players and event actors. Do not fabricate offensive participation.
   if m=='pass' and r.get('position')!='QB' and p not in S[k,m,'all']:continue
   if m=='rush' and r.get('position') not in ('QB','RB','FB','WR','TE','TE/FB','FB/TE') and p not in S[k,m,'all']:continue
   if m=='target' and r.get('position') not in ('QB','RB','FB','WR','TE','TE/FB','FB/TE') and p not in S[k,m,'all']:continue
   z=dict(week=k[0],game=k[1],team=k[2],market=m,player_key=p,player=names.get(p,r.get('player',p)),position=r.get('position',pos.get(p,'')),snap_pct=r.get('offense_snap_pct',''),starter=r.get('starter',''),identity_gate=r.get('identity_gate',''),source_role_gate=r.get('source_offense_snap_gate',''))
   for c in contexts:
    z[c]=S[k,m,c][p] if eligible(k,m,c) else ''
    z[c+'_pool']=pools[k,m,c] if eligible(k,m,c) else ''
   ledger.append(z)
 for c in contexts:
  for (q,p),n in sorted(pairs[k,c].items()):
   pairrows.append(dict(week=k[0],game=k[1],team=k[2],context=c,qb_key=q,qb=names.get(q,q),receiver_key=p,receiver=names.get(p,p),targets=n,qualified=int(eligible(k,'target',c) and eligible(k,'pass',c))))
# Dominant QB from a prior qualified game, not a forecast of current starter.
def lead(k):
 if not eligible(k,'pass','all') or not pools[k,'pass','all']:return ''
 p,n=S[k,'pass','all'].most_common(1)[0]
 return p if n/pools[k,'pass','all']>=.8 and not p.startswith(('UNRESOLVED','UNNAMED')) else ''
def tier(k,p):
 r=next((r for r in I[k].values() if r['identity_key']==p),{})
 x=r.get('offense_snap_pct','')
 if x=='':return ''
 x=int(x);return 'HIGH' if x>=70 else 'MID' if x>=40 else 'LOW'
def histories(k,m,c):
 return [j for j in sorted(G) if j[2]==k[2] and k[0]-4<=j[0]<k[0] and eligible(j,m,c)]
def summed(h,m,c):
 d=C.Counter()
 for j in h:d.update(S[j,m,c])
 return d
def shares(h,m,c,alpha=5):
 a=summed(h,m,'all');b=summed(h,m,c);A=sum(a.values());B=sum(b.values())
 if not A:return {}
 return {p:(b[p]+alpha*n/A)/(B+alpha) if c!='all' else n/A for p,n in a.items()}
frozen=[];outcomes=[];checks=[];blocked=[];qbfrozen=[];qbout=[]
for k in sorted(G):
 if k[0]<14:continue
 for m in markets:
  for c in contexts[1:]:
   prior=histories(k,m,c);h=prior[-2:]
   if len(h)<2 or not sum(pools[j,m,'all'] for j in h):
    blocked.append(dict(week=k[0],game=k[1],team=k[2],market=m,context=c,reason='FEWER_THAN_TWO_QUALIFIED_PRIOR_TEAM_GAMES'));continue
   allsh=shares(h,m,'all');situ=shares(h,m,c);pool=sum(pools[j,m,c] for j in h)/2
   latest=h[-1];latest_qb=lead(latest);role={};role_n={};role_h={};peer={};peer_n={};peer_h={};peer_key={}
   for p in allsh:
    pt=tier(latest,p)
    ph=[j for j in prior if pt and tier(j,p)==pt and (m!='target' or (latest_qb and lead(j)==latest_qb))]
    role_n[p]=len(ph);role_h[p]='|'.join(str(j[0]) for j in ph)
    ph=ph[-2:]
    ps=shares(ph,m,c) if len(ph)>=2 else {}
    role[p]=ps.get(p,situ[p])
    # Named competition: same leading OTHER allocator (not position stereotype), same source snap tier.
    # Recent observed peer, not an assumption about this week's availability.
    def rival(j):
     return next((q for q,n in S[j,m,'all'].most_common() if q!=p and not q.startswith(('UNRESOLVED','UNNAMED'))),'')
    pk=rival(latest);pt2=tier(latest,pk);peer_key[p]=pk
    hh=[j for j in prior if pt and tier(j,p)==pt and pk and pt2 and rival(j)==pk and tier(j,pk)==pt2 and (m!='target' or (latest_qb and lead(j)==latest_qb))]
    peer_n[p]=len(hh);peer_h[p]='|'.join(str(j[0]) for j in hh[-2:])
    ps2=shares(hh[-2:],m,c) if len(hh)>=2 else {}
    peer[p]=ps2.get(p,situ[p])
   # Per-player role windows have different denominators: explicit normalize, not extra touches.
   role_total=sum(role.values());role={p:v/role_total for p,v in role.items()} if role_total else situ
   peer_total=sum(peer.values());peer={p:v/peer_total for p,v in peer.items()} if peer_total else situ
   assert abs(sum(peer.values())-1)<1e-8 and abs(sum(allsh.values())-1)<1e-8 and abs(sum(situ.values())-1)<1e-8 and abs(sum(role.values())-1)<1e-8
   actual=S[k,m,c];qual=eligible(k,m,c);predset=set(allsh)
   checks.append(dict(week=k[0],game=k[1],team=k[2],market=m,context=c,prior_weeks='|'.join(str(j[0]) for j in h),projected_pool=pool,baseline_sum=sum(allsh.values())*pool,situational_sum=sum(situ.values())*pool,role_sum=sum(role.values())*pool,role_history_names=sum(n>=2 for n in role_n.values()),peer_history_names=sum(n>=2 for n in peer_n.values()),peer_sum=sum(peer.values())*pool,prior_pool=sum(pools[j,m,c] for j in h),current_gate=int(qual)))
   for p in sorted(predset):
    a,b,d,e=allsh[p],situ[p],role[p],peer[p]
    f=dict(week=k[0],game=k[1],team=k[2],market=m,context=c,player_key=p,player=names.get(p,p),position=pos.get(p,''),prior_weeks='|'.join(str(j[0]) for j in h),prior_snap_tier=tier(latest,p),prior_qb=latest_qb,role_history_weeks=role_h[p],role_history_n=role_n[p],role_used_weeks='|'.join(role_h[p].split('|')[-2:]),peer_key=peer_key[p],peer_history_n=peer_n[p],peer_used_weeks=peer_h[p],prior_ctx_count=summed(h,m,c)[p],prior_total_count=summed(h,m,'all')[p],projected_pool=pool,baseline_share=round(a,7),situational_share=round(b,7),role_share=round(d,7),baseline=round(a*pool,5),situational=round(b*pool,5),role=round(d*pool,5),peer=round(e*pool,5),peer_share=round(e,7))
    frozen.append(f)
    if qual:
     t=pools[k,m,c];v=actual[p]
     outcomes.append(dict(**f,actual_count=v,actual_pool=t,actual_snap_tier=tier(k,p),actual_qb=lead(k),baseline_oracle=round(a*t,5),situational_oracle=round(b*t,5),role_oracle=round(d*t,5),peer_oracle=round(e*t,5),new_actual_name=0))
   if qual:
    for p,v in sorted(actual.items()):
     if p not in predset:
      outcomes.append(dict(week=k[0],game=k[1],team=k[2],market=m,context=c,player_key=p,player=names.get(p,p),position=pos.get(p,''),projected_pool=pool,baseline=0,situational=0,role=0,peer=0,actual_count=v,actual_pool=pools[k,m,c],actual_snap_tier=tier(k,p),actual_qb=lead(k),baseline_oracle=0,situational_oracle=0,role_oracle=0,peer_oracle=0,new_actual_name=1))
   # QB-specific target allocation: same expected team pool, history from a prior dominant passer.
   # Baseline = same prior two team games' high-value shares, not outcome-selected QB.
   if m=='target' and latest_qb:
    qh=[j for j in prior if lead(j)==latest_qb and eligible(j,'pass',c)][-2:]
    if len(qh)>=2:
     qa=C.Counter();qb=C.Counter()
     for j in qh:
      qa.update({p:n for (q,p),n in pairs[j,'all'].items() if q==latest_qb})
      qb.update({p:n for (q,p),n in pairs[j,c].items() if q==latest_qb})
     A=sum(qa.values());B2=sum(qb.values())
     if A:
      qshare={p:(qb[p]+5*qa[p]/A)/(B2+5) for p in qa}
      assert abs(sum(qshare.values())-1)<1e-8
      for p in sorted(set(situ)|set(qshare)):
       a=situ.get(p,0);b=qshare.get(p,0)
       f=dict(week=k[0],game=k[1],team=k[2],context=c,player_key=p,player=names.get(p,p),prior_qb=latest_qb,prior_qb_weeks='|'.join(str(j[0]) for j in qh),prior_team_weeks='|'.join(str(j[0]) for j in h),prior_qb_context=B2,prior_qb_targets=A,projected_pool=pool,team_context=round(a*pool,5),qb_context=round(b*pool,5))
       qbfrozen.append(f)
       if qual:qbout.append(dict(**f,actual_count=actual[p],actual_pool=pools[k,m,c],actual_qb=lead(k),team_oracle=round(a*pools[k,m,c],5),qb_oracle=round(b*pools[k,m,c],5)))
      if qual:
       for p,v in sorted(actual.items()):
        if p not in set(situ)|set(qshare):qbout.append(dict(week=k[0],game=k[1],team=k[2],context=c,player_key=p,player=names.get(p,p),prior_qb=latest_qb,projected_pool=pool,team_context=0,qb_context=0,actual_count=v,actual_pool=pools[k,m,c],actual_qb=lead(k),team_oracle=0,qb_oracle=0))
# Descriptive error metrics only: paired named player-context, all qualified including actual zeros and new players.
def summar(rows,ms,groupkeys):
 by=C.defaultdict(list)
 for r in rows:
  if r['player_key'].startswith(('UNRESOLVED','UNNAMED')):continue
  by[tuple(r.get(k,'') for k in groupkeys)].append(r)
 out=[]
 for vals,rs in sorted(by.items()):
  z=dict(zip(groupkeys,vals));z.update(n=len(rs),actual_total=sum(r['actual_count'] for r in rs),positive=sum(r['actual_count']>0 for r in rs),new_names=sum(r.get('new_actual_name',0) for r in rs))
  for m in ms:
   errs=[abs(r[m]-r['actual_count']) for r in rs]
   z[m+'_mae']=round(sum(errs)/len(rs),5)
  for m in ms[1:]:
   better=sum(abs(r[m]-r['actual_count'])+1e-6<abs(r[ms[0]]-r['actual_count']) for r in rs)
   worse=sum(abs(r[m]-r['actual_count'])>abs(r[ms[0]]-r['actual_count'])+1e-6 for r in rs)
   z[m+'_better']=better;z[m+'_worse']=worse;z[m+'_same']=len(rs)-better-worse
  out.append(z)
 return out
summary=summar(outcomes,['baseline','situational','role','peer'],['market','context'])+summar(outcomes,['baseline_oracle','situational_oracle','role_oracle','peer_oracle'],['market','context'])
for r in outcomes:r['role_proxy_match']=int(bool(r.get('prior_snap_tier')) and r.get('prior_snap_tier')==r['actual_snap_tier'])
for r in qbout:r['qb_proxy_match']=int(bool(r['actual_qb']) and r['actual_qb']==r['prior_qb'])
qbsum=summar(qbout,['team_context','qb_context'],['context'])+summar(qbout,['team_oracle','qb_oracle'],['context'])+summar(qbout,['team_context','qb_context'],['context','qb_proxy_match'])
for w in range(11,17):write(f'named_context_w{w}.csv',[r for r in ledger if r['week']==w]);write(f'qb_pairs_w{w}.csv',[r for r in pairrows if r['week']==w])
for w in range(14,17):
 # compact separate strict prior file and postgame grade; values are frozen before outcomes join
 write(f'frozen_w{w}.csv',[r for r in frozen if r['week']==w]);write(f'graded_w{w}.csv',[{x:r.get(x,'') for x in ['week','game','team','market','context','player_key','actual_count','actual_pool','actual_snap_tier','actual_qb','role_proxy_match','new_actual_name','baseline_oracle','situational_oracle','role_oracle','peer_oracle']} for r in outcomes if r['week']==w])
 write(f'qb_frozen_w{w}.csv',[r for r in qbfrozen if r['week']==w]);write(f'qb_graded_w{w}.csv',[{x:r.get(x,'') for x in ['week','game','team','context','player_key','actual_count','actual_pool','actual_qb','qb_proxy_match','team_oracle','qb_oracle']} for r in qbout if r['week']==w])
write('mass.csv',mass);write('forecast_mass.csv',checks);write('blocked.csv',blocked);write('summary.csv',summary);write('qb_summary.csv',qbsum)
write('named_repeated_summary.csv',summar(outcomes,['baseline','situational','role','peer'],['player_key','player','market','context']))
write('weekly_summary.csv',summar(outcomes,['baseline','situational','role','peer'],['week','market','context']))
write('positive_zero_summary.csv',summar([dict(r,actual_positive=int(r['actual_count']>0)) for r in outcomes],['baseline','situational','role','peer'],['market','context','actual_positive']))
write('peer_supported_summary.csv',summar([r for r in outcomes if r.get('peer_history_n',0)>=2],['baseline','situational','role','peer'],['market','context']))
write('role_matched_summary.csv',summar([r for r in outcomes if r.get('role_history_n',0)>=2],['baseline','situational','role','peer'],['market','context','role_proxy_match']))
print('ledger',len(ledger),'pairs',len(pairrows),'mass',len(mass),'forecast mass',len(checks),'blocked',len(blocked),'frozen',len(frozen),'graded',len(outcomes),'qb frozen',len(qbfrozen),'qb graded',len(qbout))
