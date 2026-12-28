// V73 Research-only: frozen V72 focal/recipient cases; no production changes.
function alias(n){let a=String(n).trim().replace(/\b(Jr\.?|Sr\.?|II|III|IV|V)$/i,"").trim().split(/\s+/);return norm(a.length>1?a[0][0]+a.slice(1).join(""):n)}
function norm(n){return String(n??"").toLowerCase().replace(/[^a-z0-9]/g,"")}
function person(n){return norm(String(n).replace(/\b(Jr\.?|Sr\.?|II|III|IV|V)$/i,"").trim())}
function replay(cohort,base,qa,rec,inv,old,late,lt){
const sum=(a,f)=>a.reduce((s,x)=>s+f(x),0),lookup=(a,w,t)=>a.filter(x=>+x.week===+w&&x.team===t),keys=new Map();for(let x of [...old,...late.filter(x=>x.identity==="UNIQUE_FULL_NAME")]){if(!x.player.includes(" "))continue;let k=x.team+"|"+alias(x.player),set=keys.get(k)||new Set();set.add(person(x.player));keys.set(k,set);}
const unique=(team,n)=>{let k=team+"|"+alias(n),set=keys.get(k);return set?.size===1&&set.has(person(n));};
const evidence=(w,t,n,strict,includeTargetDiff)=>{
let er=lookup(rec,w,t).filter(x=>norm(x.token)===alias(n)),ei=lookup(inv,w,t).filter(x=>norm(x.token)===alias(n)),oa=lookup(old,w,t).filter(x=>person(x.player)===person(n));let tq=lookup(qa,w,t)[0],lr=lookup(late,w,t).filter(x=>person(x.player)===person(n)&&x.identity==="UNIQUE_FULL_NAME");
if(+w<=10){
if(!tq||tq.status==="UNRESOLVED"||(!includeTargetDiff&&tq.status!=="EXACT"))return{state:"SOURCE_UNRESOLVED",target:null,source:tq?.source||""};
if(!unique(t,n)||er.length>1||ei.length>1||er.length&&ei.length)return{state:"IDENTITY_OR_STATUS_CONFLICT",target:null,source:tq.source};
if(ei.length===1)return{state:"INACTIVE",target:0,source:ei[0].source,token:ei[0].token};
if(er.length===1)return{state:"OFFENSIVE_OBSERVED",target:er[0].targets,source:er[0].source,token:er[0].token};
if(oa.length===1&&[oa[0].rush_attempts,oa[0].pass_attempts,oa[0].offensive_snaps].some(v=>Number(v)>0))return{state:"OFFENSIVE_OBSERVED",target:0,source:tq.source,token:"archive offensive snaps/rush/pass join"};
return{state:"UNRESOLVED_PARTICIPATION",target:null,source:tq.source};
}
if(lr.length!==1)return{state:"IDENTITY_OR_PARTICIPATION_UNRESOLVED",target:null,source:""};
let x=lr[0];if(x.inactive)return{state:"INACTIVE",target:0,source:x.source,token:x.token};
if(x.receiver||Number(x.archive_snap_pct)>0)return{state:"OFFENSIVE_OBSERVED",target:x.targets,source:x.source,token:x.token};
if(!strict&&x.state==="PARTICIPATED_OFFENSE_OR_SPECIAL_TEAMS")return{state:"PARTICIPANT_UNVERIFIED_OFFENSE",target:x.targets,source:x.source,token:x.token};
return{state:"UNRESOLVED_PARTICIPATION",target:null,source:x.source,token:x.token};
};
const outcomes=[],hist=[];
for(let c of cohort){let b=base.find(x=>+x.week===+c.week&&x.team===c.team&&person(x.player)===person(c.player)&&x.status==="GRADED_TRIGGER");if(!b)throw Error("missing frozen base");let all=[...qa.filter(x=>x.team===c.team&&+x.week<+c.week).map(x=>({...x,pool:x.book_targets})),...lt.filter(x=>x.team===c.team&&+x.week<+c.week).map(x=>({...x,pool:x.official_targets,status:"V72"}))].sort((a,b)=>+a.week-+b.week);
let h=all.map(g=>{let w=+g.week,p=evidence(w,c.team,c.player,true,true),v=evidence(w,c.team,c.focal,true,true),p2=evidence(w,c.team,c.player,false,true),v2=evidence(w,c.team,c.focal,false,true);let q={eval_week:+c.week,team:c.team,player:c.player,focal:c.focal,history_week:w,game:g.game,team_targets:g.pool,budget_status:g.status,player_state:p.state,player_targets:p.target,player_token:p.token||"",player_source:p.source,focal_state:v.state,focal_targets:v.target,focal_token:v.token||"",focal_source:v.source,player_state_v72_compat:p2.state,focal_state_v72_compat:v2.state,player_targets_v72_compat:p2.target};hist.push(q);return q;});
let recalc=(strict,exact)=>{let hh=h.filter(x=>x.team_targets>0&&(!exact||x.budget_status!=="BOOK_TARGET_COUNT_DIFF"));let valid=x=>(strict?x.player_state==="OFFENSIVE_OBSERVED":["OFFENSIVE_OBSERVED","PARTICIPANT_UNVERIFIED_OFFENSE"].includes(x.player_state_v72_compat))&&(strict?x.player_targets!=null:x.player_targets_v72_compat!=null);let focal=x=>strict?x.focal_state:x.focal_state_v72_compat;let a=hh.filter(x=>valid(x)&&focal(x)==="INACTIVE"),p=hh.filter(x=>valid(x)&&["OFFENSIVE_OBSERVED",...(!strict?["PARTICIPANT_UNVERIFIED_OFFENSE"]:[])].includes(focal(x)));let share=x=>x.length?sum(x,r=>strict?r.player_targets:r.player_targets_v72_compat)/sum(x,r=>r.team_targets):null;let sa=share(a),sp=share(p),both=share([...a,...p]),ok=a.length>=2&&p.length>=2;return{a,p,sa,sp,both,ok};};
let q=recalc(true,false),e=recalc(true,true),compat=recalc(false,false);let pool=+b.own_pool,act=+c.actual_targets;
let row={week:+c.week,team:c.team,player:c.player,focal:c.focal,position:b.position,prior_absent_v72:c.absent_prior_weeks,prior_present_v72:c.present_prior_weeks,absent_weeks:q.a.map(x=>x.history_week).join(";"),present_weeks:q.p.map(x=>x.history_week).join(";"),absent_n:q.a.length,present_n:q.p.length,absent_share:q.sa,present_share:q.sp,all_matched_share:q.both,status:q.ok?"MATCHED_STRICT":"INSUFFICIENT_MATCHED",exact_only_status:e.ok?"MATCHED_STRICT_EXACT":"INSUFFICIENT_MATCHED",exact_only_absent_weeks:e.a.map(x=>x.history_week).join(";"),exact_only_present_weeks:e.p.map(x=>x.history_week).join(";"),exact_only_absent_share:e.sa,exact_only_all_share:e.both,compat_status:compat.ok?"MATCHED_COMPAT":"INSUFFICIENT_MATCHED",compat_absent_weeks:compat.a.map(x=>x.history_week).join(";"),compat_present_weeks:compat.p.map(x=>x.history_week).join(";"),compat_absent_share:compat.sa,prior_own_pool:pool,actual_pool:+b.actual_pool,actual_targets:act,actual_share:+c.actual_share,base_3game:+c.unconditional_targets,base_all_matched:q.ok?pool*q.both:null,conditional:q.ok?pool*q.sa:null,present_only:q.ok?pool*q.sp:null,conditional_exact_only:e.ok?pool*e.sa:null,all_matched_exact_only:e.ok?pool*e.both:null,conditional_compat:compat.ok?pool*compat.sa:null};outcomes.push(row);}
return{outcomes,hist};
}
function csv(rows){let fields=[...new Set(rows.flatMap(Object.keys))];const esc=v=>{let x=v==null?"":String(v);return /[",\r\n]/.test(x)?'"'+x.replace(/"/g,'""')+'"':x;};return [fields.join(","),...rows.map(r=>fields.map(k=>esc(r[k])).join(","))].join("\n")+"\n";}


function parse(s){let a=[],r=[],f="",q=false;for(let i=0;i<s.length;i++){let c=s[i];if(c==='"'){if(q&&s[i+1]==='"'){f+='"';i++;}else q=!q;}else if(c===","&&!q){r.push(f);f="";}else if(c==="\n"&&!q){r.push(f);a.push(r);f="";r=[];}else f+=c;}if(f||r.length){r.push(f);a.push(r);}let h=a.shift();return a.map(r=>Object.fromEntries(h.map((k,i)=>[k,r[i]])));}



function numeric(rows,fields){return rows.map(r=>Object.fromEntries(Object.entries(r).map(([k,v])=>[k,fields.includes(k)?v===""?null:+v:v])))}
function lateDecode(s){return parse(s).map(r=>Object.fromEntries(Object.entries(r).map(([k,v])=>[k,["week","targets","receptions","rec_yards","team_targets","team_pass_yards"].includes(k)?v===""?null:+v:["inactive","dnp","substitution","starter_token","receiver"].includes(k)?v==="true":v])))}
function inputs(read){const root="data/research/ranking_audit/",file=s=>read(root+s);return [parse(file("2026_wk11_wk16_matched_absence_cohort_v72.csv")),parse(file("2026_wk11_wk16_named_vacancy_player_replay_v72.csv")),numeric(parse(file("2026_wk07_wk10_matched_vacancy_team_sources_v73.csv")),["week","archive_targets","archive_receptions","archive_gross_yards","book_targets","book_receptions","book_gross_yards","row_targets","row_receptions","row_yards","n_rec_rows","n_inactive"]),numeric(parse(file("2026_wk07_wk10_matched_vacancy_receiving_tokens_v73.csv")),["week","targets","receptions","yards","team_targets"]),numeric(parse(file("2026_wk07_wk10_matched_vacancy_inactive_tokens_v73.csv")),["week","jersey"]),["2026_wk07_wk09_observed_priced_player_ledger_v69.csv","2026_wk10_wk14_observed_priced_player_ledger_v68.csv"].flatMap(s=>parse(file(s))).filter(x=>+x.week<=10),["wk11_wk13","wk14_wk16"].flatMap(span=>lateDecode(file("2026_"+span+"_official_named_target_availability_ledger_v72.csv"))),numeric(parse(file("2026_wk11_wk16_official_receiving_team_reconciliation_v72.csv")),["week","official_targets","official_pass_yards"])];}
if(typeof module!=="undefined")module.exports={replay,inputs,csv,parse};
if(typeof require!=="undefined"&&require.main===module){let fs=require("fs"),d=replay(...inputs(p=>fs.readFileSync(p,"utf8")));for(let [k,path] of [["hist","2026_wk07_wk16_matched_vacancy_prior_evidence_v73.csv"],["outcomes","2026_wk14_wk16_matched_vacancy_replay_v73.csv"]])fs.writeFileSync("data/research/ranking_audit/"+path,csv(d[k]));}
