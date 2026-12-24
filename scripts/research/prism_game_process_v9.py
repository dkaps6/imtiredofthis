"""Research-only, retrospective descriptive accounting. No production or rank changes.
Inputs: V8 audited official gamebooks volume/facts and source extraction, W14 recovered
and W15 evidence integrity boards. Team rush share is official rush attempts / offensive
plays (including sacks), NOT coach's called-run rate. Score and PBP counts hand checked.
Run from scratch containing archived V8 outputs and named sources.
"""
import pandas as pd, json, re, itertools, math
from pathlib import Path
OUT=Path('v9_output');OUT.mkdir(exist_ok=True)
P=Path('v8_output')
d=pd.read_csv(P/'2026_wk12_wk13_opportunity_decomposition_v8.csv')
f=pd.read_csv(P/'2026_wk12_wk13_opportunity_facts_v8.csv')
books={(b['w'],b['slug']):b for b in map(json.loads,open('v5_gamebook_extracts.jsonl'))}
# book, team column (0 visitor, 1 home), verified half score margin (own minus opponent)
cases={
'ATL':[(12,'falcons-at-vikings',0,-7),(13,'lions-at-falcons',1,-5)],
'BUF':[(12,'chiefs-at-bills',1,4),(13,'bills-at-patriots',0,-10)],
'CAR':[(12,'panthers-at-buccaneers',0,10),(13,'panthers-at-vikings',0,-20)],
'MIA':[(12,'jets-at-dolphins',1,-14),(13,'dolphins-at-broncos',0,-17)],
'CLE':[(12,'raiders-at-browns',1,7),(13,'bengals-at-browns',1,4)]}
def team_counts(b,idx):
    def get(pattern):
        row=next(l for l in b['stat_lines'] if pattern in l)
        return int(re.search(r'(\d+)\s+(\d+)\s*$',row).group(idx+1))
    return get('Total Offensive Plays'),get('Total Rushing Plays')
def shapley(old,new):
    out=[0]*len(old)
    for perm in itertools.permutations(range(len(old))):
        v=list(old)
        for i in perm:
            before=math.prod(v); v[i]=new[i]; out[i]+=math.prod(v)-before
    return [x/math.factorial(len(old)) for x in out]
rows=[]
for _,x in d[d.market.eq('rush_yards')].iterrows():
    vals=[]; sources=[]
    for w,slug,idx,margin in cases[x.team]:
        book=books[w,slug]; plays,rush=team_counts(book,idx)
        assert rush==x[f'w{w}_team_volume']
        fact=f[(f.week==w)&(f.player==x.player)&(f.team==x.team)&(f.market==x.market)].iloc[0]
        assert fact.source==book['url']
        vals.append([plays,rush/plays,x[f'w{w}_share'],x[f'w{w}_conversion']])
        sources.append((rush,margin,book['url']))
    comp=shapley(*vals); assert abs(sum(comp)-x.actual_change)<.001
    row=dict(player=x.player,team=x.team,group=x.group)
    for i,w in enumerate((12,13)):
        plays,frac,share,ypc=vals[i];rush,margin,url=sources[i]
        row.update({f'w{w}_offensive_plays':plays,f'w{w}_team_rush':rush,f'w{w}_official_rush_fraction':frac,f'w{w}_halftime_score_margin':margin,f'w{w}_player_carries':x[f'w{w}_volume'],f'w{w}_rush_share':share,f'w{w}_snap_pct':x[f'w{w}_snap_pct'],f'w{w}_ypc':ypc,f'w{w}_rush_yards':x[f'w{w}_actual'],f'w{w}_source':url})
    row.update(zip(['total_play_component','team_rush_mix_component','individual_share_component','conversion_component'],comp));row['actual_change']=x.actual_change
    rows.append(row)
pd.DataFrame(rows).to_csv(OUT/'2026_wk12_wk13_rush_game_process_v9.csv',index=False,float_format='%.6f')
# Gamebook PBP, valid rushes only, manually counted and reconciled to official box totals.
quarters=[]
for w,carries,yards,score in [(12,[9,7,7,4],[36,37,75,3],[-14,-7,0,-14]),(13,[5,4,5,1],[9,7,6,-4],[-5,-5,-12,-8])]:
    x=d[(d.player=='Bijan Robinson')&(d.market=='rush_yards')].iloc[0]
    assert sum(carries)==x[f'w{w}_volume'] and sum(yards)==x[f'w{w}_actual']
    for q in range(4): quarters.append(dict(week=w,quarter=q+1,carries=carries[q],rush_yards=yards[q],quarter_end_score_margin=score[q],gamebook=books[(w,cases['ATL'][w-12][1])]['url']))
pd.DataFrame(quarters).to_csv(OUT/'2026_wk12_wk13_bijan_quarter_audit_v9.csv',index=False)
# Original V8/V4 overlap only; keep alternate lines separately, not independent samples.
a=pd.read_csv(P/'2026_wk13_named_opportunity_profiles_v8.csv')
keys=['player','team','market']
v4=pd.read_csv('v4_output/2026_wk10_wk15_named_player_state_chronology_v4.csv')
print('V4 paired columns',list(v4.columns))
assert set(keys).issubset(v4.columns)
k=a.merge(v4[keys].drop_duplicates(),on=keys)
assert len(k)==12,len(k)
b=pd.read_csv('wk14_recovered_ranked_board.csv'); b['week']=14
c=pd.read_csv('wk15_rank_evidence_integrity.csv'); c['week']=15
later=pd.concat([b[keys+['week','rank','result','actual','display_line','rank_authentication']].rename(columns={'actual':'rank_actual','display_line':'rank_display_line','rank_authentication':'rank_provenance'}),c[keys+['week','rank','result','actual_stat','final_display_line']].rename(columns={'actual_stat':'rank_actual','final_display_line':'rank_display_line'}).assign(rank_provenance='W15 recovered final rank evidence audit; pregame integrity flags separate')])
j=k[keys+['group','eligible_exact_lines','selected_exact_lines','all_eligible_hit_rate','selected_hit_rate','prior_sequence','prior_volume_sequence','actual_w13','volume_w13','snap_pct_w13','actual_volume_below_prior_min','actual_result_below_prior_min']].merge(later,on=keys).sort_values(['week','rank'])
j.to_csv(OUT/'2026_wk13_wk15_overlap_rank_link_v9.csv',index=False)
print(pd.DataFrame(rows)[['player','w12_offensive_plays','w13_offensive_plays','w12_official_rush_fraction','w13_official_rush_fraction','total_play_component','team_rush_mix_component','individual_share_component','conversion_component','actual_change']].to_string(index=False))
print(j[keys+['group','actual_volume_below_prior_min','actual_result_below_prior_min','week','rank','result']].to_string(index=False))
