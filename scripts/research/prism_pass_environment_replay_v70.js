// V70 historical research only: no production or wagering logic.

function parse(s){let a=[],r=[],f="",q=false;for(let i=0;i<s.length;i++){let c=s[i];if(c==='"'){if(q&&s[i+1]==='"'){f+='"';i++;}else q=!q;}else if(c===","&&!q){r.push(f);f="";}else if(c==="\n"&&!q){r.push(f);a.push(r);f="";r=[];}else f+=c;}if(f||r.length){r.push(f);a.push(r);}let h=a.shift();return a.map(r=>Object.fromEntries(h.map((k,i)=>[k,r[i]])));}
const N=x=>x!==""&&x!=null&&Number.isFinite(+x)?+x:null,mean=a=>a.length?a.reduce((s,x)=>s+x,0)/a.length:null,sum=a=>a.reduce((s,x)=>s+x,0), norm=s=>String(s??"").toLowerCase().replace(/[^a-z0-9]/g,""), k=(...x)=>x.join("|");
const vec=["WR","TE","RB","OTHER"];function pos(v){return ["WR","TE","RB","QB"].includes(v)?v:v==="FB"?"RB":v==="P"?"OTHER":""}
function run(d,universe){
const t=d.teams.map(x=>({...x,week:+x.week})),p=d.players.map(x=>({...x,week:+x.week})),b=d.boards.map(x=>({...x,week:+x.week})),u=universe.map(x=>({...x,week:+x.week}));
const tm=new Map(t.map(x=>[k(x.week,x.team),x])),pm=new Map(),nm=new Map(),um=new Map(u.map(x=>[k(x.week,x.team,norm(x.player)),x])),bm=new Map();for(const x of p){let z=k(x.week,x.team);(pm.get(z)||pm.set(z,[]).get(z)).push(x);nm.set(k(x.week,x.team,norm(x.player)),x);}for(const x of b){let z=k(x.week,x.team,norm(x.player));(bm.get(z)||bm.set(z,[]).get(z)).push(x);}
const byTeam=new Map();for(const x of t)(byTeam.get(x.team)||byTeam.set(x.team,[]).get(x.team)).push(x);for(const a of byTeam.values())a.sort((x,y)=>x.week-y.week);
const prior=(team,w)=> (byTeam.get(team)||[]).filter(x=>x.week<w).slice(-4);
const allpriorpos=(name,team,w)=>{for(let a of prior(team,w).slice().reverse()){let i=um.get(k(a.week,team,norm(name))),j=nm.get(k(a.week,team,norm(name)));let po=pos(i?.position)||pos(j?.position);if(po)return po;}return ""};
const actualpos=x=>pos(um.get(k(x.week,x.team,norm(x.player)))?.position)||pos(x.position)||allpriorpos(x.player,x.team,x.week);
const prof=new Map();for(const a of t){let rows=pm.get(k(a.week,a.team))||[],total=N(a.targets),g=Object.fromEntries(vec.map(g=>[g,0]));let assigned=0,known=0;for(const x of rows){let v=N(x.targets);if(v==null)continue;assigned+=v;let po=actualpos(x);if(po){known+=v;g[vec.includes(po)?po:"OTHER"]+=v;}else g.OTHER+=v;}let eligible=total>0&&assigned===total&&known/total>=.9;prof.set(k(a.week,a.team),{total,assigned,known,eligible,g,share:Object.fromEntries(vec.map(i=>[i,total>0?g[i]/total:null]))});}
const groupPrior=(h,min=3)=>{let s=h.map(x=>prof.get(k(x.week,x.team))).filter(x=>x?.eligible);if(s.length<min)return null;let den=sum(s.map(x=>x.total));return {n:s.length,...Object.fromEntries(vec.map(g=>[g,sum(s.map(x=>x.g[g]))/den]))}};
const profiles=[],teamMap=new Map();for(const a of t){if(a.week<11)continue;let h=prior(a.team,a.week),defgames=prior(a.opp,a.week).map(z=>tm.get(k(z.week,z.opp))).filter(Boolean);let obj={week:a.week,team:a.team,opponent:a.opp,game:a.game,prior_weeks:h.map(x=>x.week).join(";"),def_prior_weeks:defgames.map(x=>x.week).join(";"),off_n:h.length,def_n:defgames.length,actual_pass_attempts:N(a.pass_attempts),actual_targets:N(a.targets),actual_plays:N(a.plays),actual_margin:+a.points-+a.opp_points,actual_target_delta:a.target_delta};
for(let field of ["pass_attempts","targets","plays"]){let ah=h.map(x=>N(x[field])).filter(x=>x!=null),de=defgames.map(x=>N(x[field])).filter(x=>x!=null),dr=[];for(let z of defgames){let old=prior(z.team,z.week).map(x=>N(x[field])).filter(x=>x!=null),cur=N(z[field]);if(old.length>=2&&cur!=null)dr.push(cur-mean(old));}let base=ah.length>=3?mean(ah):null;obj[field+"_off4"]=base;obj[field+"_def4"]=de.length>=3?mean(de):null;obj[field+"_raw_blend"]=base!=null&&de.length>=3?(base+mean(de))/2:null;obj[field+"_residual_n"]=dr.length;obj[field+"_def_residual"]=dr.length>=2?mean(dr):null;obj[field+"_adj"]=base!=null&&dr.length>=2?Math.max(0,base+mean(dr)*dr.length/(dr.length+4)):null;}
let po=groupPrior(h),pd=groupPrior(defgames),gd=[];for(const z of defgames){let prev=groupPrior(prior(z.team,z.week),2),act=prof.get(k(z.week,z.team));if(prev&&act?.eligible)gd.push(vec.map(g=>act.share[g]-prev[g]));}let actual=prof.get(k(a.week,a.team));obj.actual_group_qualified=actual?.eligible;obj.actual_target_assigned=actual?.assigned;obj.actual_target_position_known=actual?.known;obj.group_off_n=po?.n??0;obj.group_def_n=pd?.n??0;obj.group_def_resid_n=gd.length;let adj=po&&gd.length>=2?vec.map((g,j)=>Math.max(0,po[g]+mean(gd.map(v=>v[j]))*gd.length/(gd.length+4))):null;let adsum=adj?sum(adj):0;for(let j=0;j<vec.length;j++){let g=vec[j];obj[g+"_actual"]=actual?.eligible?actual.share[g]:null;obj[g+"_off"]=po?.[g]??null;obj[g+"_raw"]=po&&pd?(po[g]+pd[g])/2:null;obj[g+"_adj"]=adj&&adsum?adj[j]/adsum:null;obj[g+"_def_resid"]=gd.length>=2?mean(gd.map(v=>v[j])):null;}
profiles.push(obj);teamMap.set(k(a.week,a.team),obj);}
const fullRows=new Map();for(const x of p){if(x.week>=11)fullRows.set(k(x.week,x.team,norm(x.player)),{...x});}for(const x of u){let key=k(x.week,x.team,norm(x.player));if(!fullRows.has(key)&&tm.has(k(x.week,x.team)))fullRows.set(key,{week:x.week,team:x.team,player:x.player,participation:"ARCHIVE_ROSTER_ONLY_NO_OBSERVED_ROW"});}
const led=[],qbs=[];for(const [key,x] of fullRows){let a=tm.get(k(x.week,x.team)),env=teamMap.get(k(x.week,x.team));if(!a||!env)continue;let arch=um.get(key),bb=bm.get(key)||[],hist=prior(x.team,x.week);let past=hist.map(z=>nm.get(k(z.week,z.team,norm(x.player)))??null);let prepos=pos(arch?.position)||allpriorpos(x.player,x.team,x.week)||pos((bb.find(z=>z.market==="pass_yards")?"QB":""));let descriptive=actualpos(x)||prepos;let recent=hist.map((z,i)=>({z,x:past[i]}));let preMarket=bb.length>0,preRoster=!!arch||preMarket;
let actualTargets=N(x.targets),observed=x.participation==="OBSERVED_OFFENSIVE_OPPORTUNITY"||N(x.offensive_snaps)>0||x.participation==="POSITIVE_SNAPS_NO_RECORDED_OPPORTUNITY";let o={week:x.week,game:a.game,team:x.team,opponent:a.opp,player:x.player,position_pregame:prepos,position_observed:descriptive,archived_role:arch?.role??"",pregame_roster_or_board:preRoster,archive_form_state:arch?.form_state??"",archive_inj_designations:arch?.inj_designations??"",archive_known_out:arch?.known_out_archive??"",participation:x.participation,actual_snaps:N(x.offensive_snaps),actual_snap_pct:N(x.snap_pct),actual_targets:actualTargets,actual_target_lower:N(x.targets_lower_bound),actual_target_source:x.target_source??"",actual_receptions:N(x.receptions),actual_rec_yards:N(x.rec_yards),actual_team_targets:env.actual_targets,actual_pass_attempts:N(x.pass_attempts),actual_pass_yards:N(x.pass_yards),actual_team_attempts:env.actual_pass_attempts,actual_target_lead_lower:N(x.target_lead_lower_bound),actual_target_tied_lower:N(x.target_tied_lower_bound),actual_target_trail_lower:N(x.target_trail_lower_bound),actual_long_rec:N(x.long_rec),actual_role_note:x.prior_role??"",pregame_matchup_note:x.prior_matchup??"",prior_weeks:hist.map(z=>z.week).join(";"),prior_targets:past.map(z=>z?N(z.targets)??"?":"?").join(";"),prior_snaps:past.map(z=>z?N(z.offensive_snaps)??"?":"?").join(";"),prior_qbs:hist.map(z=>domQB(z)?.player??"?").join(";")};
function domQB(z){return (pm.get(k(z.week,z.team))||[]).find(j=>N(j.pass_attempt_share)>=.8&&N(j.pass_attempts)>0)}
let preqb=u.find(z=>z.week===x.week&&z.team===x.team&&z.role==="QB1");o.pregame_archived_qb1=preqb?.player??"";
let valid=recent.filter(({z,x})=>x&&N(x.targets)!=null&&N(z.targets)>0&&(x.participation==="OBSERVED_OFFENSIVE_OPPORTUNITY"||N(x.offensive_snaps)>0));
let prepositive=valid.filter(j=>N(j.x.targets)>0).length;let receiver=["WR","TE","RB"].includes(prepos);o.prior_qualified_count=valid.length;o.prior_positive_target_games=prepositive;
let eligibility=preRoster&&receiver&&hist.length>=3&&valid.length===hist.length&&prepositive>=2&&env.targets_off4!=null;
o.receive_forecast_status=eligibility?"QUALIFIED_HISTORICAL_ROLE_ONLY":!preRoster?"NO_PREGAME_ROSTER_OR_BOARD":!receiver?"POSITION_NOT_KNOWN_PREGAME_OR_NOT_RECEIVER":hist.length<3?"INSUFFICIENT_TEAM_HISTORY":"PLAYER_STATE_OR_TARGET_HISTORY_INCOMPLETE";
if(eligibility){let denom=sum(valid.map(j=>N(j.z.targets))),cnt=sum(valid.map(j=>N(j.x.targets)));let share=cnt/denom,recvalid=valid.every(j=>N(j.x.rec_yards)!=null&&N(j.x.receptions)!=null);o.prior_share=share;o.prior_ypt=recvalid?sum(valid.map(j=>N(j.x.rec_yards)))/cnt:null;o.prior_catch_rate=recvalid?sum(valid.map(j=>N(j.x.receptions)))/cnt:null;o.target_off=env.targets_off4*share;o.target_pool_adj=env.targets_adj!=null?env.targets_adj*share:null;let group=env[prepos+"_off"],adj=env[prepos+"_adj"],raw=env[prepos+"_raw"];o.target_group_adj=group>0&&adj!=null?o.target_off*adj/group:null;o.target_group_raw=group>0&&raw!=null?o.target_off*raw/group:null;o.target_both_adj=group>0&&adj!=null&&env.targets_adj!=null?env.targets_adj*share*adj/group:null;
let match=preqb?valid.filter(j=>norm(domQB(j.z)?.player)===norm(preqb.player)):[];let diff=preqb?valid.filter(j=>domQB(j.z)&&norm(domQB(j.z).player)!==norm(preqb.player)):[];o.qb_matched_n=match.length;o.qb_other_n=diff.length;o.target_qbmatch=match.length>=2&&diff.length>=1?env.targets_off4*sum(match.map(j=>N(j.x.targets)))/sum(match.map(j=>N(j.z.targets))):null;
for(let [out,rate] of [["hist_rec_yards",o.prior_ypt],["hist_receptions",o.prior_catch_rate]]){o[out]=rate!=null?o.target_off*rate:null;o[out+"_env"]=rate!=null&&o.target_both_adj!=null?o.target_both_adj*rate:null;}
o.grade_target=actualTargets!=null&&observed?"EXACT_OBSERVED":"UNRESOLVED_OR_NOT_OBSERVED";if(o.grade_target==="EXACT_OBSERVED"){let actualshare=env.actual_targets>0?actualTargets/env.actual_targets:0;let P=env.targets_off4,A=env.actual_targets,s=share,v=actualshare;o.target_pool_component=(P-A)*(s+v)/2;o.target_share_component=(s-v)*(P+A)/2;o.target_dominant=Math.abs(o.target_pool_component)>=Math.abs(o.target_share_component)?"POOL":"SHARE";}}
for(const [market,out] of [["rec_yards","prism_rec_yards"],["receptions","prism_receptions"],["pass_yards","prism_pass_yards"]]){let f=bb.find(z=>z.market===market);o[out]=N(f?.model_mean);if(market==="pass_yards"&&f){let ap=N(f.model_qb_attempts),ep=N(f.model_qb_ypa),aa=N(x.pass_attempts),yy=N(x.pass_yards);if(ap!=null&&ep!=null&&aa>0&&yy!=null){let e=yy/aa,share=env.actual_pass_attempts?aa/env.actual_pass_attempts:null,pr=N(f.model_mean);qbs.push({week:x.week,team:x.team,player:x.player,opponent:a.opp,archived_role:arch?.role??"",prism_attempts:ap,actual_attempts:aa,prism_ypa:ep,actual_ypa:e,prism_pass_yards:pr,actual_pass_yards:yy,team_actual_attempts:env.actual_pass_attempts,actual_attempt_share:share,team_history_attempts:env.pass_attempts_off4,team_opponent_adjusted_attempts:env.pass_attempts_adj,attempt_component:(aa-ap)*(ep+e)/2,efficiency_component:(e-ep)*(aa+ap)/2,synthesis_gap:ap*ep-pr,actual_pass_lead:N(x.pass_lead),actual_pass_tied:N(x.pass_tied),actual_pass_trail:N(x.pass_trail),archive_inj:arch?.inj_designations??"",history_qbs:o.prior_qbs,source_run:f.source_run,projection_timestamp:f.projection_timestamp});}}}
led.push(o);}
return {profiles,led,qbs};
}

function stateReplay(d,out){
const p=d.players.map(x=>({...x,week:+x.week})),t=d.teams.map(x=>({...x,week:+x.week}));const states=["lead","tied","trail"],groups=new Map(),teams=new Map(t.map(a=>[k(a.week,a.team),a])),bt=new Map();for(const x of p)(groups.get(k(x.week,x.team))||groups.set(k(x.week,x.team),[]).get(k(x.week,x.team))).push(x);for(const x of t)(bt.get(x.team)||bt.set(x.team,[]).get(x.team)).push(x);for(const a of bt.values())a.sort((x,y)=>x.week-y.week);
const pr=(team,w)=>(bt.get(team)||[]).filter(x=>x.week<w).slice(-4);
const teamStates=new Map();
for(const a of t){let rows=groups.get(k(a.week,a.team))||[],v=states.map(s=>sum(rows.map(x=>N(x["pass_"+s])||0))),n=N(a.pass_attempts);let exact=n!=null&&n>0&&sum(v)===n;teamStates.set(k(a.week,a.team),{week:a.week,team:a.team,opp:a.opp,attempts:n,lead:v[0],tied:v[1],trail:v[2],exact,share:exact?v.map(n1=>n1/n):null});}
const get=(z,x)=> (groups.get(k(z.week,z.team))||[]).find(y=>norm(y.player)===norm(x.player));
let rows=[];let sides=new Map(out.profiles.map(x=>[k(x.week,x.team),x]));
for(const x of out.led){let e=sides.get(k(x.week,x.team));if(x.target_off!=null&&e.targets_raw_blend!=null){x.target_pool_raw=e.targets_raw_blend*x.prior_share;x.hist_rec_yards_pool_raw=x.prior_ypt!=null?x.target_pool_raw*x.prior_ypt:null;x.hist_receptions_pool_raw=x.prior_catch_rate!=null?x.target_pool_raw*x.prior_catch_rate:null;}
if(!["WR","TE","RB"].includes(x.position_pregame)||!x.pregame_roster_or_board)continue;
let hist=pr(x.team,x.week),def=pr(x.opponent,x.week).map(a=>teams.get(k(a.week,a.opp))).filter(Boolean);
let h=hist.map(z=>({z,p:get(z,x),s:teamStates.get(k(z.week,z.team))}));
let valid=h.filter(({p,s})=>p&&s?.exact&&N(p.targets)!=null&&sum(states.map(st=>N(p["target_"+st+"_lower_bound"])||0))===N(p.targets)&&(p.participation==="OBSERVED_OFFENSIVE_OPPORTUNITY"||N(p.offensive_snaps)>0));
let dv=def.map(z=>teamStates.get(k(z.week,z.team))).filter(s=>s?.exact);
let r={week:x.week,team:x.team,opponent:x.opponent,player:x.player,position:x.position_pregame,prior_weeks:hist.map(z=>z.week).join(";"),role:x.archived_role,prior_state_valid_n:valid.length,def_state_valid_n:dv.length,actual_targets:x.actual_targets,actual_participation:x.participation,actual_grade:x.grade_target??"",actual_team_pass_attempts:e.actual_pass_attempts,actual_team_state_exact:teamStates.get(k(x.week,x.team))?.exact,actual_target_lead_lower:x.actual_target_lead_lower,actual_target_tied_lower:x.actual_target_tied_lower,actual_target_trail_lower:x.actual_target_trail_lower};
if(valid.length>=3&&valid.length===hist.length&&dv.length>=3){let exposure=states.map(st=>sum(valid.map(z=>z.s[st]))),cnt=states.map(st=>sum(valid.map(z=>N(z.p["target_"+st+"_lower_bound"])||0)));let total=sum(exposure);let totalCnt=sum(cnt);let dtotal=sum(dv.map(z=>z.attempts));let ds=states.map(st=>sum(dv.map(z=>z[st]))/dtotal);let hs=exposure.map(n=>n/total);let rates=exposure.map((n,j)=>n>=10&&valid.filter(z=>z.s[states[j]]>0).length>=2?cnt[j]/n:null);
let baselineRate=totalCnt/total;for(let i=0;i<3;i++){let s=states[i];r[s+"_prior_attempts"]=exposure[i];r[s+"_prior_targets"]=cnt[i];r[s+"_rate"]=rates[i];r[s+"_off_share"]=hs[i];r[s+"_opp_allowed_share"]=ds[i];}
let eligible=totalCnt>=3&&rates.every(z=>z!=null)&&e.pass_attempts_off4!=null;
r.state_status=eligible?"QUALIFIED":"SPARSE_STATE_EXPOSURE";r.unconditional_target_per_attempt=baselineRate;
if(eligible){let base=e.pass_attempts_off4*baselineRate,weights=hs.map((z,j)=>(z+ds[j])/2);r.target_base=base;r.target_state_blend=e.pass_attempts_off4*sum(rates.map((z,j)=>z*weights[j]));r.target_state_and_pool=e.pass_attempts_raw_blend*sum(rates.map((z,j)=>z*weights[j]));r.target_pool_only=e.pass_attempts_raw_blend*baselineRate;r.lead_heavy_scenario=e.pass_attempts_off4*sum(rates.map((z,j)=>z*[.6,.2,.2][j]));r.trail_heavy_scenario=e.pass_attempts_off4*sum(rates.map((z,j)=>z*[.2,.2,.6][j]));r.variation=Math.abs(r.lead_heavy_scenario-r.trail_heavy_scenario);}
}else r.state_status="INCOMPLETE_STATE_OR_HISTORY";rows.push(r);}
return {stateTeams:[...teamStates.values()].map(({share,...x})=>x),statePlayers:rows};
}
function applyEvidenceCorrection(d) {
  const x=d.players.find(x=>+x.week===16&&x.team==="ARI"&&x.player==="Trey McBride");
  if(!x)throw Error("Missing source row");
  if(x.targets!==""||x.targets_lower_bound!=="7")throw Error("Unexpected frozen original target source");
  Object.assign(x,{targets:"9",target_share:String(9/31),ypt:String(22/9),catch_rate:String(2/9),target_source:"OFFICIAL_NFL_GAMEBOOK_V70_CORRECTION"});
}
function annotate(out){
 for(const x of out.led){
 if(x.grade_target==="EXACT_OBSERVED"&&x.actual_rec_yards!=null&&x.prior_ypt!=null&&x.actual_targets>0){
 const a=[x.target_off/x.prior_share,x.prior_share,x.prior_ypt],b=[x.actual_team_targets,x.actual_targets/x.actual_team_targets,x.actual_rec_yards/x.actual_targets];let C=[0,0,0];
 for(const ord of [[0,1,2],[0,2,1],[1,0,2],[1,2,0],[2,0,1],[2,1,0]]){let z=a.slice();for(const i of ord){let first=z.reduce((a,v)=>a*v,1);z[i]=b[i];C[i]+=(z.reduce((a,v)=>a*v,1)-first)/6;}}
 x.yards_pool_change=C[0];x.yards_share_change=C[1];x.yards_conversion_change=C[2];x.yards_change_dominant=["POOL","SHARE","CONVERSION"][C.map(Math.abs).indexOf(Math.max(...C.map(Math.abs)))];
 }
 if(x.week===16&&x.team==="NYJ"){x.qb1_verification_status="ARCHIVED_QB1_CONTRADICTS_OFFICIAL_PREGAME_STARTER";x.verified_pregame_qb1="Geno Smith";}
 if(x.week===16&&x.team==="ARI"){x.qb1_verification_status="OFFICIAL_PREGAME_STARTER_CONFIRMED";x.verified_pregame_qb1="Carson Beck";}
 if(x.week===16&&x.team==="MIA"){x.qb1_verification_status="COACH_PREGAME_STARTER_CONFIRMED_NEWS";x.verified_pregame_qb1="Malik Willis";}
 }
}
function csv(rows){let keys=[...new Set(rows.flatMap(Object.keys))];let f=v=>v==null?"":'"'+String(v).replaceAll('"','""')+'"';return keys.join(",")+"\n"+rows.map(x=>keys.map(k=>f(x[k])).join(",")).join("\n")+"\n";}
function build(d,universe){applyEvidenceCorrection(d);const out=run(d,universe);const s=stateReplay(d,out);annotate(out);return {
"2026_wk11_wk16_pass_environment_team_profiles_v70.csv":out.profiles,
"2026_wk11_wk13_named_offensive_opportunity_replay_v70.csv":out.led.filter(x=>x.week<=13),
"2026_wk14_wk16_named_offensive_opportunity_replay_v70.csv":out.led.filter(x=>x.week>=14),
"2026_wk11_wk16_named_qb_pass_component_replay_v70.csv":out.qbs,
"2026_wk07_wk16_team_pass_state_reconciliation_v70.csv":s.stateTeams,
"2026_wk11_wk16_named_receiver_score_state_replay_v70.csv":s.statePlayers,
};}
if(typeof module!=="undefined")module.exports={parse,run,stateReplay,build,csv};
if(typeof require!=="undefined"&&require.main===module){
 const fs=require("fs"),path=require("path");const root=process.argv[2]||".",dest=process.argv[3]||"v70-replay";const p=path.join(root,"data/research/ranking_audit");
 const read=n=>parse(fs.readFileSync(path.join(p,n),"utf8"));const d={
 teams:["2026_wk07_wk09_team_game_reconciliation_v69.csv","2026_wk10_wk14_team_game_reconciliation_v68.csv","2026_wk15_wk16_all_completed_team_stat_reconciliation_v67.csv"].flatMap(read),
 players:["2026_wk07_wk09_observed_priced_player_ledger_v69.csv","2026_wk10_wk14_observed_priced_player_ledger_v68.csv","2026_wk15_wk16_named_player_opportunity_ledger_v67.csv"].flatMap(read),
 boards:["2026_wk07_wk09_archived_fd_main_projection_grade_v69.csv","2026_wk10_wk14_archived_fd_main_projection_grade_v68.csv","2026_wk15_wk16_archived_fd_main_projection_grade_v67.csv"].flatMap(read)
 };const out=build(d,read("2026_wk11_wk16_named_carry_shadow_and_state_gate_v69.csv"));fs.mkdirSync(dest,{recursive:true});for(const [n,v] of Object.entries(out)){fs.writeFileSync(path.join(dest,n),csv(v));console.log(n,v.length);}
}
