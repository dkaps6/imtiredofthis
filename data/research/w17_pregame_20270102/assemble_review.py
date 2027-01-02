import pandas as pd
from pathlib import Path
p=Path(__file__).parent
def read(f): return pd.read_csv(p/f, low_memory=False)
i=read('named_intake_audit.csv')
h=read('named_profile_enriched.csv')
n=pd.read_csv(p/'individual_notes.psv',sep='|')
assert len(i)==len(h)==len(n)==170
q=i.merge(n,on=['game','player'],validate='one_to_one').merge(h.drop(columns=['team','history_player_key']),on=['game','player'],validate='one_to_one')
q['case_id']=q['event_id']+':'+q['history_player_key'].fillna(q['player'].map(lambda x:'UNLINKED:'+x))
q['review_status']='INDIVIDUAL_EVIDENCE_REVIEWED_PENDING_FINAL_VERIFICATION'
q.loc[q.player.eq('James Jordan'),'review_status']='QUARANTINED_BOOK_IDENTITY'
q.loc[q.player.eq('Drew Allar'),'review_status']='NEW_STARTER_NO_FROZEN_NAMED_PROFILE'
q.loc[q.player.eq('Jameis Winston'),'review_status']='STARTER_EXPECTED_MISSING_MODEL_QUARANTINE'
q['availability_final']='PENDING_OFFICIAL_SUNDAY_INACTIVES'
q['pricing_final']='FRIDAY_ARCHIVE_ONLY'
assert q.case_id.nunique()==169
q.to_csv(p/'named_review_completed.csv',index=False)
ev=q.event_id.unique()
r=read('raw2.csv');r=r[r.event_id.isin(ev)&r.book.eq('fanduel')].copy()
a=read('alt2.csv');a=a[a.event_id.isin(ev)&a.book.eq('fanduel')].copy()
b=read('board.csv');b=b[b.event_id.isin(ev)&b.book.eq('fanduel')&b.side.eq('OVER')].copy()
lookup=q[['event_id','player','case_id','game','team','review_status']]
r=r.merge(lookup,on=['event_id','player'],validate='many_to_one')
a=a.merge(lookup,on=['event_id','player'],validate='many_to_one')
b=b.merge(lookup[['event_id','player','case_id']],on=['event_id','player'],validate='many_to_one')
b=b.rename(columns={'source_market':'base_market','vegas_line':'model_main_line','model_proj':'prism_baseline'})
assert not b.duplicated(['case_id','base_market']).any()
r['base_market']=r.market; r['line_kind']='MAIN'; r['side']='TWO_SIDED'; r['price_american']=None
a['base_market']=a.market.str.replace('_alternate$','',regex=True); a['line_kind']='ALT'; a['over_odds']=None;a['under_odds']=None
cols=['event_id','game','team','player','case_id','book','line_kind','market','base_market','line','side','over_odds','under_odds','price_american','fetched_at','review_status']
m=pd.concat([r[cols],a[cols]],ignore_index=True)
m=m.merge(b[['case_id','base_market','model_main_line','prism_baseline']],on=['case_id','base_market'],how='left',validate='many_to_one')
m['baseline_status']='SAME_PLAYER_SAME_MARKET_BASELINE_ONLY'
m.loc[m.prism_baseline.isna(),'baseline_status']='NO_MATCHED_MAIN_BASELINE'
m.loc[m.review_status.str.contains('QUARANTINE'),'baseline_status']='HOLD_QUARANTINE'
m['market_evaluation_status']='INVENTORY_MAPPED_NOT_LINE_CERTIFIED'
assert len(m)==3346 and m.case_id.nunique()==169
assert m[m.line_kind.eq('MAIN')].prism_baseline.notna().sum()==386
m.to_csv(p/'market_reconciliation.csv',index=False)
print(q.groupby('game').agg(listings=('player','size'),cases=('case_id','nunique'),main=('main_rows','sum'),alt=('alt_rows','sum')).to_string())
print(m.groupby(['line_kind','baseline_status']).size().to_string())
