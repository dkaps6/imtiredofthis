"""V14 observational reconciliation; never an input to production or a ranker."""
import argparse, collections, csv, hashlib, json, pathlib, re

def read_csv(p):
    return list(csv.DictReader(open(p, newline='', encoding='utf8')))
def sha(p):
    return hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest()
def write(p, rows):
    cols=list(dict.fromkeys(k for row in rows for k in row))
    with open(p,'w',newline='',encoding='utf8') as f:
        w=csv.DictWriter(f,fieldnames=cols);w.writeheader();w.writerows(rows)
def norm(name):
    return re.sub(r'[^a-z0-9]','',name.lower())
ALIASES={'jamescookiii':'jamescook','joshuapalmer':'joshpalmer','jmichaelsturdivant':'michaelsturdivant','stetsonbennettiv':'stetsonbennett','velusjonesjr':'velusjones','joemiltoniii':'joemilton'}
def key(team,name):
    nn=norm(name); return team, ALIASES.get(nn,nn)
def run(args):
    assert sha(args.universe)=='6d6398fd9f5d427bee4db809abe12967c65436320b360aaa734b5d0ac2b209da'
    assert sha(args.games)=='fc25bdb77579a99729e08581b7b7ac965dd977edf025590ad595d2b309f398ca'
    src=json.load(open(args.evidence)); roster=src['rosters']; injuries=src['injuries']; weather=src['weather']
    assert len(roster)==202 and len(injuries)==96 and len(weather)==16
    universe=read_csv(args.universe); assert len(universe)==573
    teams={r['team'] for r in roster}
    assert len(teams)==8
    scoped=[r for r in universe if r['team'] in teams]; assert len(scoped)==147
    by_form={key(r['team'],r['player']):r for r in scoped}
    by_roster={key(r['team'],r['name']):r for r in roster}
    by_injury={key(r['team'],r['name']):r for r in injuries}
    assert len(by_form)==147 and len(by_roster)==202 and len(by_injury)==96
    assert set(by_form)<=set(by_roster)
    out=[]
    for rr in roster:
        k=key(rr['team'],rr['name']); f=by_form.get(k,{}); i=by_injury.get(k,{})
        cat=rr['category']; designation=i.get('game_status','')
        if designation=='OUT': state='OFFICIAL_OUT'
        elif cat.startswith('Reserve'): state='RESERVE_NOT_ACTIVATED'
        elif cat=='Practice Squad/Injured': state='PRACTICE_SQUAD_INJURED'
        elif cat=='Practice Squad': state='PRACTICE_SQUAD_ELEVATION_UNVERIFIED'
        elif designation=='QUESTIONABLE': state='QUESTIONABLE'
        elif designation=='NO_DESIGNATION':state='ACTIVE_ROSTER_NO_GAME_DESIGNATION'
        elif i:state='ACTIVE_ROSTER_PRACTICE_ONLY_NOT_FINAL'
        else:state='ACTIVE_ROSTER_NOT_LISTED_NOT_GAMEDAY_CONFIRMATION'
        row=dict(rr, archive_join='MATCH' if f else 'SUPPLEMENT_NO_ARCHIVE_ID',availability=state,
                 injury_report_name=i.get('name',''),practice_status=i.get('wed',''),game_designation=designation,injury_source=i.get('source',''))
        row.update({'archive_'+k:v for k,v in f.items()})
        out.append(row)
    assert [(r['team'],r['name']) for r in out if r['category']=='Active' and r['archive_join']!='MATCH']==[('PHI','A.J. Dillon')]
    games=read_csv(args.games); gm={r['away_team']+'_'+r['home_team']:r for r in games}
    for w in weather:
        g=gm[w['game']]
        assert g['indoor']=='False'
        w.update({k:g[k] for k in ['game_id','official_kickoff_et','official_kickoff_utc','archived_kickoff_utc']})
        w['provenance']='KICKOFF_ALIGNED_SECONDARY_FORECAST_NOT_OBSERVED_WEATHER'
    folder=pathlib.Path(args.out);folder.mkdir(parents=True,exist_ok=True)
    write(folder/'2026_wk16_holiday_roster_role_v14.csv',out)
    write(folder/'2026_wk16_holiday_injury_report_v14.csv',injuries)
    write(folder/'2026_wk16_holiday_weather_v14.csv',weather)
    print('147/573 matched archived (426 unreviewed); 202 roster entries; 96 injury rows; 16 forecast segments.')
    for t in sorted(teams):print(t,collections.Counter(r['availability'] for r in out if r['team']==t))
if __name__=='__main__':
    p=argparse.ArgumentParser()
    for name in ('universe','games','evidence','out'):p.add_argument('--'+name,required=True)
    run(p.parse_args())
