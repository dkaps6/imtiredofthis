// V77 research-only: historical chronological numerical forecast before outcome join.
// Known injury and role states not asserted; no production promotion.
function parse(s){let a=[],r=[],f="",q=false;for(let i=0;i<s.length;i++){let c=s[i];if(c==='"'){if(q&&s[i+1]==='"'){f+='"';i++;}else q=!q;}else if(c===","&&!q){r.push(f);f="";}else if(c==="\n"&&!q){r.push(f);a.push(r);f="";r=[];}else f+=c;}if(f||r.length){r.push(f);a.push(r);}let h=a.shift();return a.map(r=>Object.fromEntries(h.map((k,i)=>[k,r[i]])));}
function csv(rows){if(!rows.length)return"";let fields=[...new Set(rows.flatMap(Object.keys))],esc=v=>{let x=v==null?"":String(v);return /[",\r\n]/.test(x)?'"'+x.replace(/"/g,'""')+'"':x;};return [fields.join(","),...rows.map(r=>fields.map(k=>esc(r[k])).join(","))].join("\n")+"\n";}
const norm=n=>String(n??"").toLowerCase().replace(/\b(jr|sr|ii|iii|iv)\.?$/,"").replace(/[^a-z0-9]/g,"");
const num=x=>x==null||x===""?null:Number(x),mean=a=>a.length?a.reduce((s,x)=>s+x,0)/a.length:null,diff=(a,b)=>a==null||b==null?null:a-b;



const S=x=>x==null||x===""?null:Number(x), B=x=>x===true||x==="true", K=(w,t)=>w+"|"+t, ID=(t,p)=>t+"|"+norm(p), sum=(a,f)=>a.reduce((z,x)=>z+f(x),0), uniq=a=>[...new Set(a)], one=a=>a.length===1?a[0]:null;
const index=(a,f)=>{let m=new Map;for(let x of a){const k=f(x);m.set(k,[...(m.get(k)||[]),x]);}return m};
function prepare(oldTeams,newTeams,oldPlayers,newPlayers,officialTeam,ledger){
 const teams=[...oldTeams.filter(x=>+x.week>=11),...newTeams].map(x=>({...x,week:+x.week,db:+x.provider_dropbacks,plays:+x.provider_plays,tg:+x.official_targets})), players=[...oldPlayers.filter(x=>+x.week>=11),...newPlayers].map(x=>({...x,week:+x.week,routes:S(x.routes),snaps:S(x.offensive_snaps),target:S(x.official_targets),exact:B(x.exact_named_route_target_pair)})), sched=officialTeam.filter(x=>+x.week>=11).map(x=>({week:+x.week,team:x.team,game:x.game,opponent:x.game.split("-").find(t=>t!==x.team)}));
 const tpl=index(teams,x=>K(x.week,x.team)), pr=index(players,x=>K(x.week,x.team)), byName=index(players,x=>ID(x.team,x.player));
 // Archived roster fields only. No current states, targets, outcome snaps, or receiving statistics included.
 const roster=ledger.filter(x=>+x.week>=14&&x.archive_roster==="true"&&x.identity==="UNIQUE_FULL_NAME").map(x=>({week:+x.week,team:x.team,player:x.player,position:x.position,archive_role:x.archive_role,archive_qb:x.archive_qb}));
 return {teams,players,sched,roster,tpl,pr,byName};
}
function forecast(data){
 const {teams,players,sched,roster,tpl,pr,byName}=data,out=[];
 function teamRow(w,t){return one(tpl.get(K(w,t))||[])}
 function prior(w,t){return sched.filter(x=>x.team===t&&x.week<w).sort((a,b)=>b.week-a.week)}
 function dom(w,t){let tr=teamRow(w,t);if(!tr)return null;let q=(pr.get(K(w,t))||[]).filter(x=>x.position==="QB"&&x.snaps>=tr.plays*.90);return one(q)?.player||null}
 function rate(a){return sum(a,x=>x.target)/sum(a,x=>x.routes)}
 for(let game of sched.filter(x=>x.week>=14)){
   let {week:w,team:t,opponent:o}=game, recent=prior(w,t), w2=recent.slice(0,2).map(x=>x.week),w4=recent.slice(0,4).map(x=>x.week), tw=w2.map(v=>teamRow(v,t));
   let oppPrior=prior(w,o).slice(0,3), oppD=oppPrior.map(x=>teamRow(x.week,x.opponent)), ownD=tw.every(Boolean)&&tw.length===2?sum(tw,x=>x.db)/2:null, oppDB=oppD.length===3&&oppD.every(Boolean)?sum(oppD,x=>x.db)/3:null;
   let currR=roster.filter(x=>x.week===w&&x.team===t),qbs=uniq(currR.map(x=>x.archive_qb).filter(Boolean).map(norm)),q= qbs.length===1?qbs[0]:null;
   // Pre-kickoff universe = archived named roster + recent known named provider rows. No target-game box score used.
   let past=players.filter(x=>x.team===t&&w4.includes(x.week)&&["RB","FB","WR","TE"].includes(x.position)), names=new Map;
   for(let x of past)names.set(norm(x.player),{player:x.player,position:x.position,archived:false,role:""});
   for(let x of currR.filter(x=>["RB","FB","WR","TE"].includes(x.position)))names.set(norm(x.player),{player:x.player,position:x.position,archived:true,role:x.archive_role});
   for(let x of names.values()){
     const prev=(byName.get(ID(t,x.player))||[]).filter(x=>x.week<w&&x.exact&&x.routes>0&&x.target!==null), m2=w2.map(v=>one(prev.filter(y=>y.week===v))), m4=w4.map(v=>one(prev.filter(y=>y.week===v))).filter(Boolean), same=q?m4.filter(y=>norm(dom(y.week,t)||"")===q):[];
     let r={week:w,team:t,game:game.game,opponent:o,player:x.player,position:x.position,archived_roster:x.archived,archive_role:x.role,archived_qb:q,prior_weeks:w2.join(";"),long_prior_weeks:m4.map(x=>x.week).join(";"),same_qb_weeks:same.map(x=>x.week).join(";"),prior_qbs:w2.map(v=>dom(v,t)||"UNRESOLVED").join(";"),own_prior_dropbacks:ownD,opponent_faced_dropbacks:oppDB,opponent_weeks:oppPrior.map(x=>x.week).join(";"),status:"INSUFFICIENT_STRICT_PRIOR_PAIR"};
     if(m2.length===2&&m2.every(Boolean)&&ownD!==null&&ownD>0){
       let routeShare=sum(m2,x=>x.routes)/(2*ownD), r2=rate(m2), base=sum(m2,x=>x.target)/2, long=m4.length>=3?rate(m4):null, sameRate=same.length>=2?rate(same):null;
       r={...r,status:"NUMERIC_PRIOR_PAIR__STATE_NOT_FULLY_RESOLVED",prior_targets_sequence:m2.map(x=>x.target).join(";"),prior_routes_sequence:m2.map(x=>x.routes).join(";"),prior_snaps_sequence:m2.map(x=>x.snaps).join(";"),route_share_2:routeShare,tprr_2:r2,tprr_long:long,tprr_same_qb:sameRate,baseline_targets:base,component_identity:ownD*routeShare*r2,long_rate_forecast:long===null?null:ownD*routeShare*long,same_qb_forecast:sameRate===null?null:ownD*routeShare*sameRate,opp_pool_forecast:oppDB===null?null:(ownD+oppDB)/2*routeShare*r2,opp_pool_long_forecast:oppDB===null||long===null?null:(ownD+oppDB)/2*routeShare*long,latest_route_share:m2[0].routes/teamRow(m2[0].week,t).db,previous_route_share:m2[1].routes/teamRow(m2[1].week,t).db,latest_game_targets:m2[0].target,prior_state_gate:"UNRESOLVED_HEALTH__NUMERIC_REPLAY_ONLY"};
     }
     out.push(r);
   }
 }return out;
}
function grade(frozen,ledger,newPlayers,newTeams){
 const off=index(ledger.filter(x=>+x.week>=14&&x.identity==="UNIQUE_FULL_NAME"),x=>K(x.week,x.team)+"|"+norm(x.player)), cur=index(newPlayers,x=>K(x.week,x.team)+"|"+norm(x.player)), tm=index(newTeams,x=>K(x.week,x.team)), rows=[], known=new Set;
 const metrics=["baseline_targets","long_rate_forecast","same_qb_forecast","opp_pool_forecast","opp_pool_long_forecast"];
 for(let f of frozen){
   let key=K(f.week,f.team)+"|"+norm(f.player);known.add(key);let o=one(off.get(key)||[]),p=one(cur.get(key)||[]),t=one(tm.get(K(f.week,f.team))||[]), actual=o?S(o.targets):null;
   const status=!o?"NO_UNIQUE_OFFICIAL_IDENTITY":o.state==="GAMEBOOK_INACTIVE"||o.state==="ACTIVE_DNP"?"INACTIVE_OR_DNP":actual===null||o.state==="ROSTER_ONLY_UNKNOWN"?"ACTUAL_UNKNOWN":!B(f.archived_roster)?"PRIOR_ONLY_NOT_ARCHIVED_ROSTER":S(f.baseline_targets)===null?"NO_STRICT_PRIOR_PAIR":"GRADE_ARCHIVED_ROSTER_KNOWN_TARGET";
   let e={...f,grade_status:status,actual_state:o?.state||"",actual_targets:actual,actual_receiving_yards:o?S(o.rec_yards):null,current_routes:p?S(p.routes):null,current_snap_count:p?S(p.offensive_snaps):null,current_official_route_pair:!!(p&&B(p.exact_named_route_target_pair)),current_dropbacks:t?S(t.provider_dropbacks):null,current_team_targets:o?S(o.team_targets):null,actual_tprr:p&&B(p.exact_named_route_target_pair)?actual/S(p.routes):null,actual_route_share:p&&B(p.exact_named_route_target_pair)?S(p.routes)/S(p.provider_dropbacks):null};
   if(status==="GRADE_ARCHIVED_ROSTER_KNOWN_TARGET")for(let k of metrics){let x=S(f[k]);e[k+"_abs_error"]=x===null?null:Math.abs(x-actual);}
   rows.push(e);
 }
 // Outcome-only new players remain in audit but not prediction cohort.
 for(let x of ledger.filter(x=>+x.week>=14&&["RB","FB","WR","TE"].includes(x.position))){let key=K(x.week,x.team)+"|"+norm(x.player);if(!known.has(key))rows.push({week:+x.week,team:x.team,game:x.game,opponent:x.opponent,player:x.player,position:x.position,status:"OUTCOME_LEDGER_ONLY_NOT_FROZEN",grade_status:"NOT_FORECAST",actual_state:x.state,actual_targets:S(x.targets),actual_receiving_yards:S(x.rec_yards)});}
 return rows;
}

if(typeof module!=="undefined")module.exports={parse,csv,prepare,forecast,grade};
