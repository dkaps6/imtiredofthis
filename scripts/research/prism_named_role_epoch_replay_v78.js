// V77 research-only: historical chronological numerical forecast before outcome join.
// Known injury and role states not asserted; no production promotion.
function parse(s){let a=[],r=[],f="",q=false;for(let i=0;i<s.length;i++){let c=s[i];if(c==='"'){if(q&&s[i+1]==='"'){f+='"';i++;}else q=!q;}else if(c===","&&!q){r.push(f);f="";}else if(c==="\n"&&!q){r.push(f);a.push(r);f="";r=[];}else f+=c;}if(f||r.length){r.push(f);a.push(r);}let h=a.shift();return a.map(r=>Object.fromEntries(h.map((k,i)=>[k,r[i]])));}
function csv(rows){if(!rows.length)return"";let fields=[...new Set(rows.flatMap(Object.keys))],esc=v=>{let x=v==null?"":String(v);return /[",\r\n]/.test(x)?'"'+x.replace(/"/g,'""')+'"':x;};return [fields.join(","),...rows.map(r=>fields.map(k=>esc(r[k])).join(","))].join("\n")+"\n";}
const norm=n=>String(n??"").toLowerCase().replace(/\b(jr|sr|ii|iii|iv)\.?$/,"").replace(/[^a-z0-9]/g,"");
const num=x=>x==null||x===""?null:Number(x),mean=a=>a.length?a.reduce((s,x)=>s+x,0)/a.length:null,diff=(a,b)=>a==null||b==null?null:a-b;



const S=x=>x==null||x===""?null:Number(x), B=x=>x===true||x==="true", K=(w,t)=>w+"|"+t, ID=(t,p)=>t+"|"+norm(p), sum=(a,f)=>a.reduce((z,x)=>z+f(x),0), uniq=a=>[...new Set(a)], one=a=>a.length===1?a[0]:null;
const index=(a,f)=>{let m=new Map;for(let x of a){const k=f(x);m.set(k,[...(m.get(k)||[]),x]);}return m};

function freezeEpoch(frozen, priorTeam, priorPlayers, ledger, teamSchedule){
 const games=teamSchedule.map(x=>({week:+x.week,team:x.team,game:x.game})), tr=index(priorTeam,x=>K(x.week,x.team)), rows=index(priorPlayers,x=>K(x.week,x.team)), off=index(ledger.filter(x=>x.identity==="UNIQUE_FULL_NAME"),x=>K(x.week,x.team)+"|"+norm(x.player)), by=index(priorPlayers,x=>ID(x.team,x.player));
 function get(w,t,p){return one(off.get(K(w,t)+"|"+norm(p))||[])}
 function avail(w,t,p){let a=get(w,t,p);if(!a)return "UNKNOWN";if(B(a.inactive)||a.state==="GAMEBOOK_INACTIVE")return "INACTIVE";if(B(a.archive_roster)&&a.inactive==="false")return "ROSTER_NOT_LISTED_INACTIVE";return "UNKNOWN";}
 function qb(w,t){let a=one(tr.get(K(w,t))||[]);if(!a)return null;let matches=(rows.get(K(w,t))||[]).filter(x=>x.position==="QB"&&S(x.offensive_snaps)>=.9*S(a.provider_plays));return matches.length===1?norm(matches[0].player):null;}
 function calc(ps,own){if(ps.length<2||own===null)return null;let routes=sum(ps,x=>S(x.routes)),db=sum(ps,x=>S(x.provider_dropbacks)),t=sum(ps,x=>S(x.official_targets));return db>0&&routes>0?{route_share:routes/db,rate:t/routes,target:own*routes/db*t/routes}:null;}
 const out=[];
 for(let f of frozen){let w=+f.week,t=f.team,own=S(f.own_prior_dropbacks),prior=games.filter(x=>x.team===t&&x.week<w).sort((a,b)=>b.week-a.week).slice(0,4).map(x=>x.week),p=(by.get(ID(t,f.player))||[]).filter(x=>prior.includes(+x.week)&&B(x.exact_named_route_target_pair)&&S(x.routes)>0&&S(x.official_targets)!==null).sort((a,b)=>+b.week-+a.week);
 let candidates=priorPlayers.filter(x=>x.team===t&&prior.includes(+x.week)&&x.position===f.position&&norm(x.player)!==norm(f.player)&&B(x.exact_named_route_target_pair)&&S(x.routes)>0);
 let peers=[];for(let [key,ps] of index(candidates,x=>norm(x.player))){if(ps.length<2||new Set(ps.map(x=>x.week)).size!==ps.length)continue;peers.push({player:ps[0].player,route_share:sum(ps,x=>S(x.routes))/sum(ps,x=>S(x.provider_dropbacks)),games:ps.length});}
 peers.sort((a,b)=>b.route_share-a.route_share||a.player.localeCompare(b.player));peers=peers.filter(x=>x.route_share>=.20).slice(0,2);
 let sig=peers.map(x=>avail(w,t,x.player)),currentKnown=peers.length>0&&sig.every(x=>x!=="UNKNOWN"),knownPrior=p.map(x=>({week:+x.week,states:peers.map(y=>avail(+x.week,t,y.player)),qb:qb(+x.week,t)})),comparable=currentKnown?p.filter(x=>knownPrior.find(y=>y.week===+x.week).states.every((v,i)=>v===sig[i])):[],q=f.archived_qb?norm(f.archived_qb):null,both=q?comparable.filter(x=>qb(+x.week,t)===q):[];
 let c=calc(comparable,own),cq=calc(both,own),baseline=S(f.baseline_targets),last=p.find(x=>+x.week===prior[0]),lastForecast=last&&own!==null?own*S(last.routes)/S(last.provider_dropbacks)*S(last.official_targets)/S(last.routes):null;
 let inactive=sig.includes("INACTIVE"), changed=knownPrior.length>0&&currentKnown&&knownPrior[0].states.every(x=>x!=="UNKNOWN")&&knownPrior[0].states.some((s,i)=>s!==sig[i]);
 out.push({week:w,team:t,game:f.game,player:f.player,position:f.position,archived_roster:f.archived_roster,prior_weeks:prior.join(";"),comparable_player_weeks:p.map(x=>x.week).join(";"),baseline_targets:baseline,prior_dropbacks:own,peer_names:peers.map(x=>x.player).join(";"),peer_prior_route_share:peers.map(x=>x.route_share.toFixed(4)).join(";"),current_peer_designation:sig.join(";"),peer_designation_prior:knownPrior.map(x=>x.week+":"+x.states.join("|")).join(";"),current_qb:q,prior_qbs:knownPrior.map(x=>x.week+":"+(x.qb||"UNKNOWN")).join(";"),known_signature:currentKnown,prior_inactive_peer:inactive,signature_change:changed,matched_weeks:comparable.map(x=>x.week).join(";"),same_qb_matched_weeks:both.map(x=>x.week).join(";"),matched_rate:c?.rate,matched_route_share:c?.route_share,matched_target_forecast:c?.target,matched_qb_rate:cq?.rate,matched_qb_route_share:cq?.route_share,matched_qb_target_forecast:cq?.target,latest_game_forecast:lastForecast,epoch_status:!currentKnown?"SOURCE_OR_PEER_BLOCKED":comparable.length<2?"INSUFFICIENT_MATCHED_ROLE_HISTORY":"DESIGNATION_MATCH_ONLY__ACTUAL_ROLE_AND_HEALTH_UNRESOLVED"});
 }
 return out;
}
function gradeEpoch(frozen, outcomes, w16routes){
 const y=index(outcomes,x=>K(x.week,x.team)+"|"+norm(x.player)), r=index(w16routes,x=>K(x.week,x.team)+"|"+norm(x.player)), keys=["matched_target_forecast","matched_qb_target_forecast","latest_game_forecast"];
 return frozen.map(f=>{let o=one(y.get(K(f.week,f.team)+"|"+norm(f.player))||[]),p=one(r.get(K(f.week,f.team)+"|"+norm(f.player))||[]),a=S(o?.actual_targets),valid=o?.grade_status==="GRADE_ARCHIVED_ROSTER_KNOWN_TARGET"&&S(f.baseline_targets)!==null&&a!==null;let out={...f,actual_targets:a,actual_receiving_yards:S(o?.actual_receiving_yards),grade_status:valid?"GRADE_KNOWN_ARCHIVED_ROSTER":o?.grade_status||"UNMATCHED",current_routes:+f.week===16&&p?S(p.routes):S(o?.current_routes),current_route_share:+f.week===16&&p&&B(p.exact_named_route_target_pair)?S(p.routes)/S(p.provider_dropbacks):S(o?.actual_route_share),current_exact_route_pair:+f.week===16&&p?B(p.exact_named_route_target_pair):B(o?.current_official_route_pair),baseline_abs_error:valid?Math.abs(a-S(f.baseline_targets)):null};for(let k of keys){let n=S(f[k]);out[k+"_abs_error"]=valid&&n!==null?Math.abs(n-a):null;}return out})
}
if(typeof module!=="undefined")module.exports={parse,csv,freezeEpoch,gradeEpoch};
