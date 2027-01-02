import pandas as pd, numpy as np, re, unicodedata, json, hashlib
from pathlib import Path
p=Path('w17intake')
read=lambda f: pd.read_csv(f, low_memory=False)
I=read(p/'named_intake_audit.csv'); M=read(p/'metrics_ready.csv'); F=read(p/'player_form_consensus.csv'); G=read(p/'game2.csv'); W=read(p/'weather_week.csv'); Q=read(p/'qb_promoted_team_context.csv'); A=read(p/'avail.csv'); J=read(p/'injuries.csv'); B=read(p/'board.csv'); R=read(p/'raw2.csv'); ALT=read(p/'alt2.csv'); H=read('v88/out/named_game_context.csv'); L=read('v88/out/named_segment_ledger.csv'); S=read('v88/out/team_segments.csv'); T=read('v88/out/team_game_sequence_gates.csv'); C=read('v88/out/named_closed_profile_recurrence.csv'); O=pd.concat([read('v87/out/official_conversion_reference.csv'),read('v86/out/official_conversion_reference.csv')]); PP=read('v80/out/official_reconciliation.csv'); PP=PP[PP.kind.eq('pass')].copy();
normalize=lambda x: re.sub('[^a-z0-9]','',unicodedata.normalize('NFKD',str(x)).lower()); strip=lambda x:normalize(re.sub(r'\s+(Jr\.?|Sr\.?|II|III|IV|V)$','',str(x),flags=re.I));
for d in [I,F,J,A,M,PP]:d['nk']=d.player.map(strip)
M=M[M.book.eq('fanduel')].drop_duplicates(['event_id','player_clean_key']); G=G[G.book.eq('fanduel')]; R=R[R.book.eq('fanduel')]; ALT=ALT[ALT.book.eq('fanduel')]; B=B[B.book.eq('fanduel')&B.source_run_id.eq(53224054239)&B.side.eq('OVER')];
# Team context with explicit source scope, not a player matchup. Preserve actual market game kickoff.
teamrows=[]
for (e,t),d in M.groupby(['event_id','team']):
 m=d.iloc[0]; game=G[G.event_id.eq(e)]; w=W[W.home.eq(game.home_team.iloc[0])&W.away.eq(game.away_team.iloc[0])].iloc[0]; qb=Q[Q.team.eq(t)].iloc[0];
 h=game[game.market.eq('spreads')]; name=h.iloc[0].name if False else None
 ishome=t==game.home_team.iloc[0]; spr=h[h['name'].eq(game[game.market.eq('h2h')].iloc[0]['name'])] # map by canonical full label order using explicit game home/away label; verify via full team names
 full={'NO':'New Orleans Saints','ATL':'Atlanta Falcons','BUF':'Buffalo Bills','MIA':'Miami Dolphins','SEA':'Seattle Seahawks','CAR':'Carolina Panthers','IND':'Indianapolis Colts','CLE':'Cleveland Browns','NYG':'New York Giants','DAL':'Dallas Cowboys','LAR':'Los Angeles Rams','TB':'Tampa Bay Buccaneers','MIN':'Minnesota Vikings','NYJ':'New York Jets','PIT':'Pittsburgh Steelers','TEN':'Tennessee Titans','LV':'Las Vegas Raiders','ARI':'Arizona Cardinals','DET':'Detroit Lions','CHI':'Chicago Bears','PHI':'Philadelphia Eagles','SF':'San Francisco 49ers','DEN':'Denver Broncos','NE':'New England Patriots'}
 spr=h[h['name'].eq(full[t])].point; total=game[game.market.eq('totals')].point.unique(); team_s=S[S.team.eq(t)&S.week.ge(13)]; seq_g=T[T.team.eq(t)&T.week.ge(13)]; states={}
 for label,x in team_s.groupby('state'):
  states[label]={'segments':len(x),'weeks':sorted(x.week.unique().tolist()),'target_pool':int(x.team_target_pool.sum()),'other_rush_pool':int(x.team_other_rush_pool.sum()),'nonspike_pass_attempts':int(x.nonspike_pass_attempts.sum())}
 cols=['true_proe','neutral_pace_true','pass_rate_off','off_ypa','pressure_rate_allowed','def_pass_epa_allowed_opp','def_ypa_allowed_opp','pressure_rate_generated_opp','def_rush_epa_opp','coverage_man_rate_opp_y','coverage_zone_rate_opp_y','light_box_rate_opp','heavy_box_rate_opp','rush_stuff_rate_x_opp','yards_before_contact_per_rb_rush_x_opp','pbp_feature_season_opp','pbp_feature_source_opp','success_explosive_source_opp','qb_promoted_context_applied_opp']
 teamrows.append(dict(event_id=e,game=game.away_team.iloc[0]+'@'+game.home_team.iloc[0],team=t,opponent=m.opponent,kickoff=game.commence_time.iloc[0],spread=spr.iloc[0] if len(spr) else np.nan,total=total[0] if len(total)==1 else np.nan,**{k:m[k] for k in cols},weeks_w13_16_sequence_exact='|'.join(seq_g[seq_g.gate.eq('EXACT_NAMED_SCORE_SEQUENCE')].week.astype(str)),weeks_w13_16_sequence_blocked='|'.join(seq_g[seq_g.gate.ne('EXACT_NAMED_SCORE_SEQUENCE')].week.astype(str)),recent_score_state_pools=json.dumps(states,sort_keys=True),venue_indoor=w.indoor,archived_weather_kickoff=w.kickoff_utc,weather_kickoff_exact=pd.Timestamp(w.kickoff_utc)==pd.Timestamp(game.commence_time.iloc[0]),weather_status='INDOOR_ROOF_CHECK_PENDING' if w.indoor else 'TIMESTAMP_MISMATCH_REFRESH_REQUIRED'))
team=pd.DataFrame(teamrows); team.to_csv(p/'team_context_first_pass.csv',index=False)
# Build actual weekly named trajectory. For missing data never assert zero; separate official stat counts from exact score segment access.
rows=[]; people=[]
for _,i in I.iterrows():
 t=i.team; pk=i.history_player_key; event=i.event_id; nk=i.nk; cur=M[M.event_id.eq(event)&M.nk.eq(nk)]; form=F[F.team.eq(t)&F.nk.eq(nk)]; form=form if len(form)==1 else form.iloc[:0]; f=form.iloc[0] if len(form) else pd.Series(dtype=object); inj=J[J.team.eq(t)&J.nk.eq(nk)]; depth=A[A.team.eq(t)&A.nk.eq(nk)]; ctx=H[H.player_key.eq(pk)&H.team.eq(t)]; rec=L[L.player_key.eq(pk)&L.team.eq(t)]; off=O[O.player_key.eq(pk)&O.team.eq(t)]; qp=PP[PP.team.eq(t)&PP.nk.eq(nk)]; rr=R[R.event_id.eq(event)&R.player.map(strip).eq(nk)]; ab=ALT[ALT.event_id.eq(event)&ALT.player.map(strip).eq(nk)]; main=B[B.event_id.eq(event)&B.player.map(strip).eq(nk)];
 person=dict(game=i.game,player=i.player,team=t,history_player_key=pk,profile_link=i.history_link,main_count=int(i.main_rows),alt_count=int(i.alt_rows),modeled_main_count=int(i.model_main_rows),form_role=f.get('role'),depth_role=f.get('depth_role'),position=f.get('position'),alignment=f.get('alignment_position'),form_current_games=f.get('current_games'),form_target_share_current=f.get('tgt_share_current'),form_rush_share_current=f.get('rush_share_current'),form_rush_share_last3=f.get('rush_share_last3'),form_route_rate_current=f.get('route_rate_current'),report_designation='|'.join(inj.designation.dropna().astype(str).unique()),report_practice='|'.join(inj.practice_status.dropna().astype(str).unique()),report_status='|'.join(inj.status.dropna().astype(str).unique()),depth_position='|'.join(depth.position.dropna().astype(str).unique()),current_role_status='PENDING_INDEPENDENT_RECONCILIATION',actual_assignment_status='UNVERIFIED_NO_CURRENT_NAMED_CB_OR_ROUTE_FORECAST',current_price_status='ARCHIVED_JAN_1_REFRESH_PENDING',model_scope='NO_MAIN_PROJECTION' if not len(main) else 'BASELINE_ONLY');
 if len(cur):
  for k in ['primary_cb','shadow_flag','slot_pct','wide_pct','exp_vs_man','exp_vs_zone']:person[k]=cur.iloc[0][k]
 bprofiles=C[C.team.eq(t)&C.player_key.eq(pk)&C.ordinary_qualified_positive_distinct_weeks.ge(2)]; person['repeated_ordinary_closed_profiles']='|'.join(sorted(set(bprofiles.market+':'+bprofiles.pattern)))
 weeks=T[T.team.eq(t)&T.week.le(16)].week.sort_values().tail(4).tolist();
 for week in weeks:
  tc=T[T.team.eq(t)&T.week.eq(week)]; cc=ctx[ctx.week.eq(week)]; c=cc.iloc[0] if len(cc)==1 else pd.Series(dtype=object); ww=rec[rec.week.eq(week)]; official=off[off.week.eq(week)]; q=qp[qp.week.eq(week)]; hist_game=tc.game.iloc[0];
  snap=c.get('postgame_offense_snaps',np.nan); has_snap=pd.notna(snap) and snap>0
  row=dict(game=i.game,player=i.player,team=t,history_player_key=pk,week=week,historical_game=hist_game,team_sequence_gate=tc.gate.iloc[0],team_rush_official=tc.rush_official.iloc[0],team_pass_official=tc.pass_official.iloc[0],team_target_official=tc.target_official.iloc[0],past_report=c.get('archived_report'),past_role=c.get('archived_pregame_role'),past_expected_qb=c.get('archived_expected_qb'),snap_count=snap,snap_pct=c.get('postgame_offense_snap_pct'),native_routes=c.get('postgame_rw_native_routes'),participation=c.get('postgame_state','NO_NAMED_CONTEXT_ROW'),historical_gamebook=c.get('source',tc.source.iloc[0]));
  for market in ['rush','target','pass']:
   l=ww[ww.market.eq(market)]; o=official[official.market.eq(market)]; count=np.nan; yards=np.nan; catches=np.nan
   if len(o)==1: count=o.official_count.iloc[0]; yards=o.official_yards.iloc[0]; catches=o.official_catches.iloc[0]
   elif market=='pass' and len(q)==1: count=q.official_count.iloc[0]; yards=q.official_yards.iloc[0]
   elif has_snap and len(l) and l['count'].sum()==0: count=0; yards=0 if market!='pass' else np.nan; catches=0 if market=='target' else np.nan
   row[market+'_opportunities']=count; row[market+'_yards']=yards
   if market=='target':row['catches']=catches
   for state in ['within8','lead8plus','trail8plus']:
    s=l[l.state.eq(state)]; row[market+'_'+state+'_count']=s['count'].sum() if len(s) else np.nan; row[market+'_'+state+'_pool']=s.pool.sum() if len(s) else np.nan
  rows.append(row)
 people.append(person)
P=pd.DataFrame(people); D=pd.DataFrame(rows); P.to_csv(p/'named_profile_first_pass.csv',index=False); D.to_csv(p/'named_recent_history_first_pass.csv',index=False)
print('players',len(P),'historical rows',len(D),'team offense rows',len(team));print('current form',P.form_role.notna().sum(),'named current primary CB',P.primary_cb.notna().sum(),'current routes',P.form_route_rate_current.notna().sum(),'historical snap rows',D.snap_count.notna().sum(),'historical route rows',D.native_routes.notna().sum(),'team sequence exact rows',D.team_sequence_gate.eq('EXACT_NAMED_SCORE_SEQUENCE').sum());print('historical weeks represented',D.groupby('week').size().to_dict());print('missing form',P[P.form_role.isna()][['game','player','team','profile_link']].to_string(index=False));print('team rows weather exact',team.weather_kickoff_exact.sum())
