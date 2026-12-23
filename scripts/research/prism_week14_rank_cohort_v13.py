"""Research-only retrospective description; no ranking, picks, thresholds or production changes."""
import argparse, hashlib
from pathlib import Path
import pandas as pd
import numpy as np
p=argparse.ArgumentParser()
for n in ['provisional','recovered','facts','week13','out']:p.add_argument('--'+n,required=True)
args=p.parse_args()
expected={'provisional':'c32d762094484c4cfc1f887e23fb3df6458ff13eefef94c9d3acbcf132990ae7','recovered':'25bd01f0e678738aa50ccf8b1445b89ebac51444c2ba2d53516afa91b93325ff','facts':'d5f8a27a4620945f59474fedfedd947f20182390cb4da31f58b29eb642a17c8a','week13':'580e4e1c13851ed975868c8151e49e8e884df6f95c8c3337a37d001808528046'}
for n,h in expected.items(): assert hashlib.sha256(Path(getattr(args,n)).read_bytes()).hexdigest()==h,n
a,b,d,c=(pd.read_csv(getattr(args,n)) for n in ['provisional','recovered','facts','week13'])
assert len(a)==28 and len(b)==18 and len(d)==96 and len(c)==58
k=['player','team','market']
assert not d.duplicated(['week']+k).any()
assert set(d.week)=={12,13,14} and d.groupby(k).size().eq(3).all()
assert d.query('week==14').merge(a,on=k).eval('actual==grade_actual').all()
assert d.query('week==14').merge(b,on=k).eval('actual_x==actual_y').all()
assert ((a.grade_actual>a.line).where(a.side=="OVER",a.grade_actual<a.line)==a.grade_state.eq("WIN")).all()
assert ((b.actual>b.archive_line).where(b.direction=="OVER",b.actual<b.archive_line)==b.result.eq("W")).all()
d['share']=d.volume/d.team_volume
d['conversion']=d.actual/d.volume.where(d.volume>0)
out=Path(args.out);out.mkdir(parents=True,exist_ok=True)
prior=[]; observed=[]
for cohort,board in [('PROVISIONAL',a),('RECOVERED',b)]:
 for _,r in board.iterrows():
    rows=d[(d.player==r.player)&(d.team==r.team)&(d.market==r.market)].sort_values('week');pre=rows[rows.week<14];post=rows[rows.week==14].iloc[0];played=pre[pre.volume.notna()]
    if cohort=='PROVISIONAL':
        line=r.line;side=r.side;group=r.status;result=r.grade_state;status=r.status;notes=r.caseText;risks=r.risk;hist=r['hist']
    else:
        line=r.archive_line;side=r.direction;group='TOP_7' if r['rank']<=7 else 'LATER_MNF' if r.window=='MNF' else 'LATER_SUN';result=r.result;status=r.status
        # Original provisional facts not new final ranking rationale; explicitly note crosswalk.
        x=a[(a.player==r.player)&(a.team==r.team)&(a.market==r.market)]
        notes=x.iloc[0].caseText if len(x) else '';risks=x.iloc[0].risk if len(x) else '';hist=x.iloc[0]['hist'] if len(x) else ''
    hits=played.actual.gt(line) if side=='OVER' else played.actual.lt(line)
    mean=played.volume.mean();cv=played.volume.std(ddof=0)/mean if len(played)==2 and mean>0 else np.nan
    record=dict(cohort=cohort,original_rank_or_row=int(r['rank']),group=group,original_status=status,player=r.player,team=r.team,market=r.market,side=side,line=line,odds=r.odds,prior_status_w12=pre.iloc[0].participation,prior_status_w13=pre.iloc[1].participation,prior_played_n=len(played),prior_hits=int(hits.sum()),prior_volume_w12=pre.iloc[0].volume,prior_volume_w13=pre.iloc[1].volume,prior_actual_w12=pre.iloc[0].actual,prior_actual_w13=pre.iloc[1].actual,prior_team_w12=pre.iloc[0].team_volume,prior_team_w13=pre.iloc[1].team_volume,prior_share_w12=pre.iloc[0].share,prior_share_w13=pre.iloc[1].share,prior_conversion_w12=pre.iloc[0].conversion,prior_conversion_w13=pre.iloc[1].conversion,prior_volume_cv=cv,prior_min_volume=played.volume.min(),prior_min_conversion=played.conversion.min(),prior_mean_output=played.actual.mean(),provisional_hist_crosswalk=hist,provisional_case_crosswalk=notes,provisional_risk_crosswalk=risks)
    prior.append(record)
    # Telescoping pooled prior baseline, arithmetic not causal. Market volume x player share x conversion.
    t0=played.team_volume.mean(); s0=played.volume.sum()/played.team_volume.sum() if played.team_volume.sum()>0 else np.nan; e0=played.actual.sum()/played.volume.sum() if played.volume.sum()>0 else np.nan
    t1,s1,e1=post.team_volume,post.share,post.conversion
    # no conversion estimate with zero current market opportunities; still express exact team/share changes if baseline is valid.
    tc=(t1-t0)*s0*e0; sc=t1*(s1-s0)*e0; ec=t1*s1*(e1-e0) if post.volume>0 else np.nan
    baseline=played.actual.mean()
    if np.isfinite(ec) and np.isfinite(tc) and np.isfinite(sc):assert np.isclose(tc+sc+ec,post.actual-baseline)
    observed.append(dict(cohort=cohort,original_rank_or_row=int(r['rank']),group=group,player=r.player,team=r.team,market=r.market,side=side,line=line,result=result,actual_w14=post.actual,volume_w14=post.volume,team_volume_w14=t1,share_w14=s1,conversion_w14=e1,snap_pct_w14=post.snap_pct,volume_below_prior_min=bool(post.volume<played.volume.min()) if len(played) else None,conversion_below_prior_min=bool(e1<played.conversion.min()) if np.isfinite(e1) and played.conversion.notna().any() else None,delta_vs_prior_mean=post.actual-baseline,team_component=tc,allocation_component=sc,conversion_component=ec,prior_source_n=len(played),official_w14_source=post.source))
pre=pd.DataFrame(prior);obs=pd.DataFrame(observed)
pre.to_csv(out/'2026_wk14_prior_opportunity_v13.csv',index=False,float_format='%.8g')
obs.to_csv(out/'2026_wk14_observed_opportunity_v13.csv',index=False,float_format='%.8g')
assert not any('w14' in x or x=='result' for x in pre.columns)
# fixed 58 W13 profiles; profile-level means over all exact eligible rows, not actual ranking.
assert c.groupby('group').size().to_dict()=={'SELECTED_GROUP':17,'UNUSED_GROUP':41}
summ=[]
for (market,group),g in c.groupby(['market','group']):
    summ.append(dict(market=market,group=group,n=len(g),mean_prior_min_volume=g.prior_min_volume.mean(),mean_prior_volume_cv=g.prior_volume_cv.mean(),mean_all_eligible_hit_fraction=g.all_eligible_hit_rate.mean(),volume_floor_breaks=g.actual_volume_below_prior_min.eq(True).sum(),volume_floor_evaluable=g.actual_volume_below_prior_min.notna().sum(),conversion_floor_breaks=g.actual_conversion_below_prior_min.eq(True).sum(),conversion_floor_evaluable=g.actual_conversion_below_prior_min.notna().sum(),scope='five archived stat records, not five proven full-role appearances; market-local comparison; no rank'))
pd.DataFrame(summ).to_csv(out/'2026_wk13_market_group_description_v13.csv',index=False,float_format='%.8g')
print(pd.DataFrame(summ).to_string(index=False))
joined=pre.merge(obs,on=['cohort','original_rank_or_row','group','player','team','market','side','line'])
for (cohort,group),g in joined.groupby(['cohort','group']):
 print(cohort,group,len(g),g.result.value_counts().to_dict(),'prior obs/hits',g.prior_played_n.sum(),g.prior_hits.sum(),'two played',g.prior_played_n.eq(2).sum())
 r=g[(g.market=='rec_yards')&(g.side=='OVER')&(g.prior_played_n==2)]
 print('rec yd 2 played',len(r),'wins',r.result.isin(['WIN','W']).sum(),'mean min/CV',r.prior_min_volume.mean(),r.prior_volume_cv.mean(),'vol break',r.volume_below_prior_min.eq(True).sum(),'conv break',r.conversion_below_prior_min.eq(True).sum(),'conv eval',r.conversion_below_prior_min.notna().sum())
print('recovered top result labels',b.groupby('result').size())
print(joined[joined.cohort.eq('PROVISIONAL')][['player','group','result','prior_volume_w12','prior_volume_w13','volume_w14','prior_team_w12','prior_team_w13','team_volume_w14','prior_conversion_w12','prior_conversion_w13','conversion_w14','team_component','allocation_component','conversion_component']].to_string(index=False))
