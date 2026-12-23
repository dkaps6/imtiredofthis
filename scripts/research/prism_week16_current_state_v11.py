"""Research-only W16 source reconciliation. No live projections or selection rules."""
import argparse,csv,json,hashlib,re
from pathlib import Path
from datetime import datetime,timezone
from zoneinfo import ZoneInfo

p=argparse.ArgumentParser()
p.add_argument('--form',default='wk16_form_v10.csv')
p.add_argument('--games',default='v10_output/2026_wk16_game_intake_v10.csv')
p.add_argument('--evidence',default='wk16_v11_evidence.json')
p.add_argument('--out',default='v11_output')
a=p.parse_args()
o=Path(a.out); o.mkdir(parents=True,exist_ok=True)
e=json.loads(Path(a.evidence).read_text())
def read(path): return list(csv.DictReader(open(path,newline='')))
def write(name,rows):
    with (o/('2026_wk16_'+name+'_v11.csv')).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
assert hashlib.sha256(Path(a.form).read_bytes()).hexdigest()=='9fb6e716a4b9702b1e063213cfe8d5c6a491ab4a1af15a028ac1ea9e9b7eee47'
# Independent manual transcription of the NFL final published dates/times, ET.
official={'HOU-PHI':'24 20:15','GB-CHI':'25 13:00','BUF-DEN':'25 16:30','LAR-SEA':'25 20:15','CIN-IND':'26 16:30','WAS-MIN':'26 20:00','TB-ATL':'27 13:00','CLE-BAL':'27 13:00','LAC-MIA':'27 13:00','ARI-NO':'27 13:00','NE-NYJ':'27 13:00','CAR-PIT':'27 13:00','TEN-LV':'27 16:05','SF-KC':'27 16:25','JAX-DAL':'27 20:20','NYG-DET':'28 20:15'}
alias={'LA':'LAR','JAC':'JAX'}
sched={}
for uid,v,h,dt in re.findall(r'Game ID: ([\w-]+) \| .*? \(([A-Z]+)\) @ .*? \(([A-Z]+)\) \[scheduled\] \| (2026-12-\d\d \d\d:\d\d [AP]M EST)',e['schedule']):
    key=alias.get(v,v)+'-'+alias.get(h,h)
    et=datetime.strptime(dt,'%Y-%m-%d %I:%M %p EST').replace(tzinfo=ZoneInfo('America/New_York'))
    assert et.strftime('%d %H:%M')==official[key],(key,et)
    assert key not in sched
    sched[key]=(uid,et)
assert len(sched)==len(official)==16
rows=[]
for r in read(a.games):
    key=r['away_team']+'-'+r['home_team']
    uid,et=sched[key];utc=et.astimezone(timezone.utc)
    old=datetime.fromisoformat(r['archived_kickoff_utc'])
    assert old==datetime.fromisoformat(r['weather_kickoff_utc'])
    rows.append(dict(**r,official_kickoff_et=et.isoformat(),official_kickoff_utc=utc.isoformat(),schedule_provider_game_id=uid,delta_minutes=int((utc-old).total_seconds()/60),reconciliation='OFFICIAL_TIME_RECONCILED_SOURCE_TIME_MISMATCH',weather_status='ARCHIVED_FORECAST_WRONG_KICKOFF_REFRESH_REQUIRED',observed_at_utc=e['observed_at_utc']))
assert len(rows)==16 and all(r['delta_minutes']!=0 for r in rows)
write('kickoff_reconciliation',rows)
def key(team,name): return team,re.sub('[^a-z0-9]','',name.lower())
form={key(r['team'],r['player']):r for r in read(a.form) if r['team'] in ('HOU','PHI')}
assert len(form)==37
inj={key(r['team'],r['player']):r for r in e['injuries']}
assert len(inj)==39
depth={'Tanner McKee':'QB2','Joe Milton':'QB1','Cole Payton':'QB3','Saquon Barkley':'RB1','Tank Bigsby':'RB2','Will Shipley':'RB3','DeVonta Smith':'WR_FIRST_GROUP_STARTER','Makai Lemon':'WR_SECOND_GROUP_STARTER','Darius Cooper':'WR_THIRD_GROUP_STARTER','Elijah Moore':'WR_SECOND_GROUP_BACKUP','Britain Covey':'WR_SECOND_GROUP_THIRD','Dallas Goedert':'TE_FIRST','Zach Ertz':'TE_SECOND','Eli Stowers':'TE_JOINT_THIRD','Johnny Mundt':'TE_JOINT_THIRD','Grant Calcaterra':'TE_JOINT_THIRD'}
coached={'Tanner McKee':'ANNOUNCED_W16_STARTER','Cole Payton':'ANNOUNCED_W16_BACKUP','Joe Milton':'NOT_ANNOUNCED_STARTER_ANKLE_STATUS_UNRESOLVED'}
hou15={'C.J. Stroud':'QB','Woody Marks':'RB','Dalton Schultz':'TE','Nico Collins':'WR','Xavier Hutchinson':'WR','Marvin Harrison Jr.':'WR'}
rows=[];matched=set()
for r in e['roles']:
    k=key(r['team'],r['source_name']); f=form.get(k,{})
    if f: matched.add(k)
    i=inj.get(k,{})
    roster=r['category']
    status={'Active':'ROSTER_ACTIVE_NOT_GAMEDAY_ACTIVE','Reserve/Injured':'RESERVE_IR','Practice Squad':'PRACTICE_SQUAD_ELEVATION_UNCONFIRMED','Practice Squad/Injured':'PRACTICE_SQUAD_INJURED'}[roster]
    rows.append(dict(**r,player_identity_key=f.get('player_identity_key',''),archive_player=f.get('player',''),archive_role=f.get('role',''),archive_depth_role=f.get('depth_role',''),archive_recency_weeks=f.get('rb_carry_recency_window_weeks',''),archive_recency_states=f.get('rb_carry_recency_window_states',''),archive_recency_status=f.get('rb_carry_recency_status',''),join='NORMALIZED_TEAM_NAME' if f else 'SUPPLEMENTAL_NO_ARCHIVE_ID',availability=status,mon=i.get('mon',''),tue=i.get('tue',''),injury=i.get('injury',''),game_designation=i.get('game_designation',''),injury_coverage='LISTED_NO_FINAL_DESIGNATION' if i else 'NOT_LISTED_NOT_CLEARANCE',phi_unofficial_depth_slot=depth.get(r['source_name'],'') if r['team']=='PHI' else '',game_specific_role=coached.get(r['source_name'],'') if r['team']=='PHI' else '',hou_w15_gamebook_starter=hou15.get(r['source_name'],'') if r['team']=='HOU' else '',watch='PRIOR_ELEVATION_CHECK_CURRENT' if r['source_name'] in ('Jawhar Jordan','Erik Ezukanma') else '',observed_at_utc=e['observed_at_utc']))
assert matched==set(form) and len(rows)==51
assert sum(r['join']=='SUPPLEMENTAL_NO_ARCHIVE_ID' for r in rows)==14
assert not any(r['category']=='Active' and r['join']=='SUPPLEMENTAL_NO_ARCHIVE_ID' for r in rows)
assert sum(r['category']=='Active' for r in rows)==31
write('hou_phi_roster_role',rows)
write('hou_phi_injury_report',[dict(**r,normalized_player='Byron Young' if r['player']=='Byron Yound' else r['player'],designation_status='NOT_YET_PUBLISHED',phi_participation_note='WALKTHROUGH_ESTIMATE' if r['team']=='PHI' else '',observed_at_utc=e['observed_at_utc']) for r in e['injuries']])
print('Schedule games:',len(sched),'delta minutes:',min(int(r['delta_minutes']) for r in read(o/'2026_wk16_kickoff_reconciliation_v11.csv')),max(int(r['delta_minutes']) for r in read(o/'2026_wk16_kickoff_reconciliation_v11.csv')))
