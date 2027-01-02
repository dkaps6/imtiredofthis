"""V82 historical diagnostic; source-derived counts only, no production."""
from pathlib import Path
import pandas as pd, numpy as np, json, re, itertools, sys, unicodedata
from collections import Counter
from functools import lru_cache
root=Path(sys.argv[1] if len(sys.argv)>1 else '.')
p=root/'v82/inputs'; out=root/'v82/out'; out.mkdir(exist_ok=True)
r=pd.read_csv(root/'v81/out/identity_roster.csv')
g=pd.read_csv(root/'v81/out/source_gates.csv')
n=pd.concat([pd.read_csv(f) for f in sorted((root/'v81/out').glob('named_context_w*.csv'))])
qb=pd.concat([pd.read_csv(f) for f in sorted((root/'v81/out').glob('qb_pairs_w*.csv'))])
v=pd.concat([pd.read_csv(f) for f in sorted(p.glob('*route_target_reconciliation*.csv'))],ignore_index=True)
v=v[v.week.between(11,16)].copy()
def norm(x):
 s=unicodedata.normalize('NFKD',str(x)).lower();s=re.sub(r'\b(jr|sr|iii|ii|iv)\.?$','',s).strip()
 return re.sub('[^a-z0-9]','',s)
@lru_cache(None)
def op(w,t):return g[(g.week==w)&(g.team==t)]
@lru_cache(None)
def valid_gate(w,t,m):
 return gmap.get((w,t,m),False)
@lru_cache(None)
def lead(w,t):
 return leads.get((w,t),'')
@lru_cache(None)
def opp(w,t,k,m):
 if not valid_gate(w,t,m):return (np.nan,np.nan)
 pool=pools.get((w,t,m),np.nan)
 return (counts.get((w,t,m,k),np.nan),pool)
@lru_cache(None)
def rr(w,t):
 return r[(r.week==w)&(r.team==t)]
ngroups={k:q for k,q in n.groupby(['week','team','market'])}
gmap={(z.week,z.team,m):bool(getattr(z,m+'_gate')) for z in g.itertuples() for m in ['rush','pass','target']}
pools={a: (float(z.all_pool.iloc[0]) if z.all_pool.nunique()==1 else np.nan) for a,z in ngroups.items()}
counts={(int(z['week']),z['team'],z['market'],z['player_key']):float(z['all']) for z in n.to_dict('records')}
leads={}
for (w,t),z in qb[(qb.context=='all')&(qb.qualified==1)].groupby(['week','team']):
 c=z.groupby('qb_key').targets.sum().sort_values(ascending=False);leads[w,t]=c.index[0] if len(c) and c.iloc[0]>=.8*c.sum() else ''

r['norm']=r.player.map(norm)
v['norm']=v.player.map(norm)
roster_by_name={a:z for a,z in r.groupby(['week','team','norm'])}
records=[]; matched=set();print('inputs ready',len(v),flush=True)
for _,z in v.iterrows():
 w,t=int(z.week),z.team
 candidates=rr(w,t)
 official=z.get('official_player')
 key=norm(official) if pd.notna(official) else z['norm']
 match=roster_by_name.get((w,t,key),r.iloc[:0])
 if len(match)!=1:
  records.append(dict(week=w,team=t,game=z.game,player=z.player,position=z.position,player_key='',gate='PROVIDER_NAME_UNRESOLVED',provider_snaps=z.offensive_snaps,routes=z.routes,provider_targets=z.targets_reported,source_url=z.source_url));continue
 q=match.iloc[0]; k=q.identity_key; matched.add((w,t,k)); target,pool=opp(w,t,k,'target'); rush,rushpool=opp(w,t,k,'rush')
 gate='QUALIFIED'
 if q.position not in ['RB','WR','TE','FB']:gate='NOT_ROUTE_SCOPE'
 elif q.identity_gate!='JERSEY_SHORT_CORROBORATED':gate='IDENTITY_UNRESOLVED'
 elif q.source_offense_snap_gate!='OFFENSE_FIRST_GROUP_DENOMINATOR':gate='OFFICIAL_OFFENSE_SNAP_UNRESOLVED'
 elif not bool(z.exact_named_route_target_pair) or not bool(z.route_valid):gate='PRIOR_ROUTE_TARGET_PAIR_BLOCK'
 elif pd.isna(target) or target!=z.official_targets or target!=z.targets_reported:gate='V81_TARGET_GATE_OR_EXACT_COUNT_BLOCK'
 elif pd.isna(q.offense_snap_count) or q.offense_snap_count!=z.offensive_snaps:gate='SNAP_DENOMINATOR_DISAGREES'
 elif pd.isna(z.routes) or z.routes<target or z.routes>q.offense_snap_count or q.offense_snap_count<=0 or q.offense_snap_count>q.offense_snap_denominator:gate='ROUTE_SNAP_BOUNDS'
 records.append(dict(week=w,team=t,game=q.game,player=q.player,position=q.position,player_key=k,gate=gate,official_snaps=q.offense_snap_count,official_team_snaps=q.offense_snap_denominator,provider_snaps=z.offensive_snaps,routes=z.routes,provider_targets=z.targets_reported,official_targets=target,team_targets=pool,official_rush=rush,team_rush=rushpool,qb_lead=lead(w,t),source_url=z.source_url,official_source=z.official_source,source_week=w,anomaly_state='V75_FLAGS_REMAIN_UNRESOLVED_NOT_CLEARED',availability=q.archived_availability))
print('provider rows processed',len(records),flush=True)
for _,q in r.iterrows():
 k=(q.week,q.team,q.identity_key)
 if k in matched:continue
 records.append(dict(week=q.week,team=q.team,game=q.game,player=q.player,position=q.position,player_key=q.identity_key,gate='NO_MATCHING_PROVIDER_ROW',official_snaps=q.offense_snap_count,official_team_snaps=q.offense_snap_denominator,availability=q.archived_availability,anomaly_state='V75_FLAGS_REMAIN_UNRESOLVED_NOT_CLEARED'))
d=pd.DataFrame(records)
# a duplicated identity-provider mapping is not independent corroboration
dup=d.player_key.ne('') & d.duplicated(['week','team','player_key'],False)
d.loc[dup,'gate']='DUPLICATE_PROVIDER_IDENTITY_BLOCK'
flags=pd.read_csv(p/'v75_anomaly_flags.csv');assert len(flags)==60
flags['norm']=flags.player.map(norm); flag_lookup={(t,k):'|'.join(sorted(set(z.dimension))) for (t,k),z in flags.groupby(['team','norm'])}
d['v75_named_flag_dimensions']=[flag_lookup.get((t,norm(z)),'') for t,z in zip(d.team,d.player)]
d.to_csv(out/'route_access_inventory.csv',index=False)
qual=d[d.gate=='QUALIFIED'].copy()
qual['routes_per_own_snap']=qual.routes/qual.official_snaps
qual['own_snap_share']=qual.official_snaps/qual.official_team_snaps
qual['targets_per_route']=qual.official_targets/qual.routes.replace(0,np.nan)
qual.to_csv(out/'route_access_qualified.csv',index=False);print('qualified',len(qual),flush=True)
def factors(h):
 return np.array([h.official_team_snaps.mean(),h.official_snaps.sum()/h.official_team_snaps.sum(),h.routes.sum()/h.official_snaps.sum(),h.official_targets.sum()/h.routes.sum()])
def shap(a,b):
 sums=np.zeros(4)
 for order in itertools.permutations(range(4)):
  curr=a.copy()
  for j in order:
   prev=np.prod(curr);curr[j]=b[j];sums[j]+=np.prod(curr)-prev
 return sums/24
@lru_cache(None)
def peer(w,t,k,m='target'):
 a=ngroups.get((w,t,m),n.iloc[:0]);q=a[a.player_key!=k].sort_values(['all','player_key'],ascending=[False,True])
 return (q.iloc[0].player_key,q.iloc[0].player,q.iloc[0]['all']) if len(q) and q.iloc[0]['all']>0 and valid_gate(w,t,m) else ('','',np.nan)
hist=[]; blocked=[]
qual_groups={a:z for a,z in qual.groupby(['team','player_key'])}
qual_single={a:z for a,z in qual.groupby(['week','team','player_key'])}
team_weeks={t:sorted(z.week.unique()) for t,z in g.groupby('team')}
for _,z in d[(d.week>=13)&d.position.isin(['RB','WR','TE','FB'])].iterrows():
 w,t,k=int(z.week),z.team,z.player_key
 prev=[j for j in team_weeks[t] if j<w][-2:]
 reason=''
 if z.gate!='QUALIFIED':reason=z.gate
 elif len(prev)!=2:reason='FEWER_THAN_TWO_TEAM_GAMES'
 else:
  hh=qual_groups.get((t,k),qual.iloc[:0]);h=hh[hh.week.isin(prev)]
  if len(h)!=2:reason='PRIOR_TWO_TEAM_GAMES_NOT_BOTH_QUALIFIED'
  elif not h.routes.sum() or not z.routes:reason='ROUTE_RATE_UNDEFINED_ZERO_ROUTES'
 if reason:blocked.append(dict(week=w,team=t,player=z.player,player_key=k,position=z.position,reason=reason,prior_weeks='|'.join(map(str,prev))));continue
 a=factors(h);b=factors(pd.DataFrame([z]));s=shap(a,b)
 assert abs(np.prod(a)-h.official_targets.mean())<1e-8 and abs(np.prod(b)-z.official_targets)<1e-8
 assert abs(s.sum()-(z.official_targets-h.official_targets.mean()))<1e-8
 pk,pn,pc=peer(prev[-1],t,k); now=qual_single.get((w,t,pk),qual.iloc[:0])
 pt,pp=opp(w,t,pk,'target')
 latest=h[h.week==prev[-1]].iloc[0]; old_peer=qual_single.get((prev[-1],t,pk),qual.iloc[:0])
 qbs='SAME_QUALIFIED_LEAD_ALL_THREE' if z.qb_lead and all(h.qb_lead==z.qb_lead) else 'QB_LINEAGE_CHANGED_OR_UNRESOLVED'
 hist.append(dict(week=w,team=t,game=z.game,player=z.player,player_key=k,position=z.position,prior_weeks='|'.join(map(str,prev)),prior_targets=h.official_targets.mean(),actual_targets=z.official_targets,target_delta=z.official_targets-h.official_targets.mean(),prior_team_snaps=a[0],actual_team_snaps=b[0],prior_own_snap_share=a[1],actual_own_snap_share=b[1],prior_routes_per_own_snap=a[2],actual_routes_per_own_snap=b[2],prior_tprr=a[3],actual_tprr=b[3],team_volume_component=s[0],own_playtime_component=s[1],route_access_component=s[2],target_rate_component=s[3],dominant_component=['team_volume','own_playtime','route_access','target_rate'][int(np.argmax(abs(s)))],qb_lineage=qbs,prior_lead_qb=latest.qb_lead,actual_lead_qb=z.qb_lead,prior_leading_other_key=pk,prior_leading_other=pn,prior_peer_targets=pc,actual_peer_targets=pt,prior_peer_snap_share=(float(old_peer.iloc[0].own_snap_share) if len(old_peer)==1 else np.nan),actual_peer_snap_share=(float(now.iloc[0].own_snap_share) if len(now)==1 else np.nan),prior_team_target_pool=h.team_targets.mean(),actual_team_target_pool=z.team_targets,source_health='NOT_INFERRED_FROM_PLAYTIME',anomaly_state='V75_FLAGS_RETAINED',v75_named_flag_dimensions=z.v75_named_flag_dimensions))
hist=pd.DataFrame(hist);hist.to_csv(out/'named_four_factor_replay.csv',index=False);pd.DataFrame(blocked).to_csv(out/'named_four_factor_blocked.csv',index=False)
# Charts: label bins are source categories; nonprinted panels stay unknown except exact exhaustive partition.
chart=pd.read_csv(p/'chart_counts.tsv',sep='\t',keep_default_na=False); reg=json.load(open(p/'chart_registry.json'))
teams={'LAC':'Los-Angeles-Chargers','NO':'New-Orleans-Saints','CHI':'Chicago-Bears','GB':'Green-Bay-Packers','JAX':'Jacksonville-Jaguars','PHI':'Philadelphia-Eagles','CIN':'Cincinnati-Bengals','DET':'Detroit-Lions','SEA':'Seattle-Seahawks','TB':'Tampa-Bay-Buccaneers','ATL':'Atlanta-Falcons','HOU':'Houston-Texans','LAR':'Los-Angeles-Rams'}
ch=[]; ca=[]
for _,z in chart.iterrows():
 w,t=int(z.week),z.team; names=z.players.split('|'); cats=['all','early','goal','short','third','two']; vals={c:([int(a) for a in z[c].split('|')] if z[c]!='-' else [None]*len(names)) for c in cats}
 allcnt=sum(vals['all']); residual=[vals['all'][i]-sum(vals[c][i] or 0 for c in cats[1:]) for i in range(len(names))]
 exact=all(a==0 for a in residual)
 u=[a for a in reg if a['kind']=='RB_USAGE' and f'2026_{w}_{teams[t]}_' in a['file']];assert len(u)==1
 src=u[0];pub=int(re.match(r'\d+',src['article']).group())
 teamrows=rr(w,t); officialden=teamrows.offense_snap_denominator.dropna().unique()
 ca.append(dict(week=w,team=t,source_chart_plays=allcnt,official_team_snap_denominator=officialden[0] if len(officialden)==1 else np.nan,panel_residual=sum(residual),all_named_panels_reconcile=exact,article_week=pub,source_url=src['url']))
 for i,name in enumerate(names):
  match=teamrows[teamrows['norm']==norm(name)]
  k=match.iloc[0].identity_key if len(match)==1 and name not in ['2 Backs','No Backs'] else ''
  q=match.iloc[0] if k else None
  rush,rp=opp(w,t,k,'rush');tar,tp=opp(w,t,k,'target')
  row=dict(week=w,team=t,player_source=name,player=(q.player if k else name),player_key=k,bin_type='GROUP_UNALLOCATED' if name in ['2 Backs','No Backs'] else ('NAMED_IDENTITY_MATCHED' if k else 'UNRESOLVED_NAME'),official_snap_count=q.offense_snap_count if k else np.nan,chart_all=vals['all'][i],chart_total=allcnt,panel_residual=residual[i],chart_partition_exact=exact,article_week=pub,source_url=src['url'],source_article_key=src['article'],official_rush=rush,official_rush_pool=rp,official_targets=tar,official_target_pool=tp)
  for c in cats[1:]:
   row[c]=vals[c][i] if vals[c][i] is not None else (0 if exact else np.nan)
   row[c+'_pool']=sum(vals[c]) if vals[c][0] is not None else (0 if exact else np.nan)
  ch.append(row)
ch=pd.DataFrame(ch);ch.to_csv(out/'chart_named_deployment.csv',index=False);pd.DataFrame(ca).to_csv(out/'chart_audit.csv',index=False)
# Source week chart role direction compared prospectively-shaped on immediate next game;
# no guarantee archive page version was frozen; exclude late publication and incomplete panels.
# Neither predicted count nor application: direction of carry share vs target share only.
di=[]
for _,z in ch.iterrows():
 w,t,k=int(z.week),z.team,z.player_key
 future=sorted(g[(g.team==t)&(g.week>w)].week.unique())
 nw=future[0] if future else None
 rs,ts=z.official_rush,z.official_targets
 early=z.early/z.early_pool if z.early_pool>0 else np.nan
 late=(z.third+z.two)/(z.third_pool+z.two_pool) if pd.notna(z.third) and pd.notna(z.two) and z.third_pool+z.two_pool>0 else np.nan
 oldgap=rs/z.official_rush_pool-ts/z.official_target_pool if z.official_rush_pool>0 and z.official_target_pool>0 else np.nan
 reason='QUALIFIED'
 ar=at=arp=atp=np.nan
 if not k:reason='GROUP_OR_UNRESOLVED_NAME'
 elif not nw:reason='NO_NEXT_GAME_IN_HORIZON'
 elif z.article_week>=nw:reason='SOURCE_ARTICLE_NOT_STRICTLY_PRIOR_WEEK'
 elif not np.isfinite(early) or not np.isfinite(late):reason='SOURCE_PANEL_DENOMINATOR_UNRESOLVED'
 elif not np.isfinite(oldgap):reason='PRIOR_OFFICIAL_POOL_OR_NAME_BLOCK'
 else:
  ar,arp=opp(nw,t,k,'rush');at,atp=opp(nw,t,k,'target')
  if not (np.isfinite(ar) and np.isfinite(at) and arp>0 and atp>0):reason='NEXT_OFFICIAL_POOL_OR_NAME_BLOCK'
  else:
   nextrow=rr(nw,t); nextrow=nextrow[nextrow.identity_key==k]
   if len(nextrow)!=1 or nextrow.iloc[0].source_offense_snap_gate!='OFFENSE_FIRST_GROUP_DENOMINATOR':reason='NEXT_OFFENSE_PARTICIPATION_UNVERIFIED'
 gap=ar/arp-at/atp if arp>0 and atp>0 else np.nan
 di.append(dict(week=w,team=t,player=z.player,player_key=k,next_week=nw,article_week=z.article_week,gate=reason,early_share=early,third_two_share=late,chart_role_gap=early-late,prior_actual_carry_minus_target_share=oldgap,next_actual_carry_minus_target_share=gap,prior_rush=rs,prior_targets=ts,next_rush=ar,next_targets=at,chart_direction_correct=(np.sign(early-late)==np.sign(gap) if reason=='QUALIFIED' else np.nan),prior_direction_correct=(np.sign(oldgap)==np.sign(gap) if reason=='QUALIFIED' else np.nan),health_peer_qb='NOT_CLEARED_FOR_PROMOTION',source_url=z.source_url))
di=pd.DataFrame(di);di.to_csv(out/'chart_next_game_direction.csv',index=False)
# Common printed category pair: exact within-category count change, no cross-definition extrapolation.
pairs=[]
for t,grp in ch.groupby('team'):
 weeks=sorted(grp.week.unique())
 for a,b in zip(weeks,weeks[1:]):
  x=grp[grp.week==a];y=grp[grp.week==b]
  for k in set(x.player_key)&set(y.player_key)-{''}:
   if not k:continue
   u=x[x.player_key==k].iloc[0];v=y[y.player_key==k].iloc[0]
   for c in ['early','goal','short','third','two']:
    p0,p1=u[c+'_pool'],v[c+'_pool'];n0,n1=u[c],v[c]
    if not (p0>0 and p1>0 and pd.notna(n0) and pd.notna(n1)):continue
    a0,a1=n0/p0,n1/p1;pool_effect=(p1-p0)*(a0+a1)/2;role_effect=(a1-a0)*(p0+p1)/2
    assert abs(pool_effect+role_effect-(n1-n0))<1e-9
    pairs.append(dict(team=t,player=u.player,player_key=k,prior_week=a,current_week=b,category=c,prior_count=n0,current_count=n1,prior_pool=p0,current_pool=p1,prior_share=a0,current_share=a1,pool_effect=pool_effect,role_effect=role_effect,prior_source=u.source_url,current_source=v.source_url))
pair=pd.DataFrame(pairs);pair.to_csv(out/'chart_same_name_category_change.csv',index=False)
print('inventory',len(d),d.gate.value_counts().to_dict(),'qualified team games',qual.groupby(['week','team']).ngroups)
print('decomp',len(hist),'names',hist.player_key.nunique(),'blocks',Counter(x['reason'] for x in blocked),'dominant',hist.dominant_component.value_counts().to_dict(),'qb same',hist.qb_lineage.value_counts().to_dict())
print('chart',len(ch),pd.DataFrame(ca).to_string(index=False));print('chart gates',di.gate.value_counts().to_dict());print(di[di.gate=='QUALIFIED'][['week','team','player','next_week','chart_role_gap','prior_actual_carry_minus_target_share','next_actual_carry_minus_target_share','chart_direction_correct','prior_direction_correct']].to_string(index=False));print('pairs',len(pair))
print('\nSELECT named cases:');print(hist[(hist.week==16)&hist.player.isin(['Tank Bigsby','AJ Dillon','Braelon Allen','Breece Hall','Cade Otton','Tommy Tremble','Tetairoa McMillan','Trey McBride','Ashton Jeanty','Cam Ward','Tre Tucker','Kyle Monangai','D’Andre Swift','D\'Andre Swift','Kyren Williams','Blake Corum','Hunter Henry'])][['player','prior_targets','actual_targets','prior_own_snap_share','actual_own_snap_share','prior_routes_per_own_snap','actual_routes_per_own_snap','prior_tprr','actual_tprr','team_volume_component','own_playtime_component','route_access_component','target_rate_component','qb_lineage','prior_leading_other','prior_peer_targets','actual_peer_targets']].to_string(index=False))
