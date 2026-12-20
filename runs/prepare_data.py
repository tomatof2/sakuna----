"""Rebuild normalized observations and strictly past-only features; no model training."""
from pathlib import Path
import argparse, hashlib, json, re, unicodedata
from collections import defaultdict
from datetime import date
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]

def norm(s):
 s=unicodedata.normalize('NFKC',str(s or '')).casefold()
 return re.sub(r'\s+',' ',''.join(c for c in s if unicodedata.category(c)!='Cf')).strip()
def key(s):return hashlib.sha256(s.encode()).hexdigest()[:20]
def date8(s):
 d=pd.to_datetime(str(s).replace('.','-'),errors='coerce',utc=True)
 return '' if pd.isna(d) else d.tz_convert('Asia/Shanghai').strftime('%Y-%m-%d')
def seconds(s):
 try:
  a=[int(x) for x in str(s).split(':')];return sum(v*60**i for i,v in enumerate(reversed(a)))
 except ValueError:return ''
def load_rows(root):
 src=json.loads((root/'data_raw/medicolle_snapshot.json').read_text(encoding='utf-8'))
 songs={s['id']:s for s in src['songs']};bytitle=defaultdict(list)
 for s in songs.values():bytitle[norm(s['title'])].append(s)
 meta={s['videoId']:s for s in src['video_metadata']};vs={}
 for v in src['videos']:vs.setdefault(v['videoId'],v)
 creators={c['memberId']:c for c in src['creators']};rows=[]
 for p in src['performances']:
  v=meta.get(p['videoId'],{});sv=vs.get(p['videoId'],{});s=songs[p['songId']];c=creators[p['creatorId']]
  start=v.get('startedAt') or sv.get('actualStartAt') or sv.get('publishedAt','')
  title=v.get('originalTitle') or sv.get('title','')
  typ=v.get('videoType') or p.get('videoType','')
  rows.append(dict(source='medicolle',source_record_id=p['singId'],source_url='https://mediacollection.jp/video/'+p['videoId'],
   performer=c['name'],period='aqua' if c['slug']=='minato-aqua' else 'sakuna',date=date8(start),date_basis='site_video_metadata',
   stream_id='youtube_'+p['videoId'],stream_title=title,stream_identity='video_id',
   song_title=s['title'],song_id='mc_'+s['id'],song_identity='source_catalog',artist=s.get('originalArtist',''),
   translated_title='',start_seconds=seconds(p.get('startTime','')),video_type=typ,
   event_type='karaoke' if typ=='歌枠' else 'other',type_basis='source_category',completeness='unknown'))
 df=pd.read_excel(root/'data_raw/akua 歌  2023.08.28.xlsx',sheet_name='汇总',dtype=str).fillna('')
 for i,r in df.iterrows():
  title=r['歌名'].strip();d=date8(r['配信日期（GMT+8）']);st=r['原直播标题 （タイトル）'].strip();artist=r['歌手/制作人 （アーティスト）'].strip()
  matches=bytitle[norm(title)]
  chosen=matches[0] if len(matches)==1 else next((s for s in matches if norm(s.get('originalArtist',''))==norm(artist)),None)
  url=r['直播存档 （URL）'];yt=re.search(r'(?:youtu\.be/|[?&]v=)([\w-]{11})',url)
  stream='youtube_'+yt[1] if yt else 'local_'+key(d+'\0'+norm(st))
  rows.append(dict(source='original_excel',source_record_id='excel_row_'+str(i+2),source_url=url,performer='湊あくあ',period='aqua',
   date=d,date_basis='excel_gmt8',stream_id=stream,stream_title=st,stream_identity='video_id' if yt else 'date_title_provisional',
   song_title=title,song_id='mc_'+chosen['id'] if chosen else 'local_'+key(norm(title)+'\0'+norm(artist)),
   song_identity='unique_title_match' if chosen else 'title_artist_provisional',artist=artist,translated_title=r['译名/英名 （翻訳名）'],start_seconds='',
   video_type='',event_type='karaoke_candidate' if re.search(r'歌枠|歌回|singing|karaoke|うたわく|おうた',st,re.I) else 'unknown',type_basis='title_heuristic',completeness='unknown'))
 return pd.DataFrame(rows)

def build_song_catalog(observations, as_of=None):
 """Resolve metadata using valid observations before as_of, or the whole snapshot."""
 eligible = ~observations.invalid_required
 if as_of is not None:
  # String comparisons are chronological only for zero-padded ISO dates.
  if date.fromisoformat(as_of).isoformat() != as_of:
   raise ValueError('as_of must be YYYY-MM-DD')
  eligible &= observations.date < as_of
 seen = observations.loc[eligible].sort_values(['date', 'stream_id', 'source_record_id'])
 first = seen.drop_duplicates('song_id').set_index('song_id')['song_identity']
 # A mapped Excel ID is not itself evidence of a MediColle performance.
 official = (seen.source == 'medicolle') & (seen.song_identity == 'source_catalog')
 preferred = pd.concat([seen.loc[official], seen.loc[~official]]).drop_duplicates('song_id')
 catalog = preferred[['song_id', 'song_title', 'artist', 'song_identity']].copy()
 catalog['first_song_identity'] = catalog.song_id.map(first)
 return catalog.sort_values('song_id', ignore_index=True)

def features(history,query):
 """Only dates strictly earlier than the query; same-day order is unknown."""
 if query.empty:
  columns=['query_month','query_weekday','hist_singing_streams','hist_total_observed_streams',
           'hist_days_since_last','hist_days_since_first','hist_sakuna_streams','hist_aqua_streams',
           'hist_count_30d','hist_count_90d','hist_count_365d',
           'hist_count_last_5_observed_streams','hist_count_last_10_observed_streams']
  return query.reindex(columns=[*query.columns,*columns])
 h=history.drop_duplicates(['stream_id','song_id']);out=[]
 h=h[h.event_type.isin(['karaoke','karaoke_candidate'])].copy()
 groups={s:g for s,g in h.groupby('song_id')}
 for r in query.to_dict('records'):
  before=h[h.date<r['date']];past=groups.get(r['song_id'],h.iloc[:0]);past=past[past.date<r['date']]
  dates=pd.to_datetime(past.date);cut=pd.Timestamp(r['date']);recent=before.sort_values(['date','stream_id']).drop_duplicates('stream_id').stream_id
  r.update(query_month=cut.month,query_weekday=cut.weekday(),hist_singing_streams=int(past.stream_id.nunique()),hist_total_observed_streams=int(before.stream_id.nunique()),
   hist_days_since_last=(cut-dates.max()).days if len(dates) else '',hist_days_since_first=(cut-dates.min()).days if len(dates) else '',
   hist_sakuna_streams=int(past[past.period=='sakuna'].stream_id.nunique()),hist_aqua_streams=int(past[past.period=='aqua'].stream_id.nunique()))
  for n in (30,90,365):r['hist_count_'+str(n)+'d']=int(past[(cut-dates).dt.days<=n].stream_id.nunique())
  for n in (5,10):r['hist_count_last_'+str(n)+'_observed_streams']=int(past[past.stream_id.isin(recent.tail(n))].stream_id.nunique())
  out.append(r)
 return pd.DataFrame(out)

def run(root=ROOT,as_of='2026-11-03'):
 out=root/'data_processed';out.mkdir(exist_ok=True);a=load_rows(root)
 a['invalid_required']=(a.date=='')|(a.song_title=='')|(a.stream_title=='')
 a['possible_duplicate']=a.duplicated(['stream_id','song_id'],keep=False)
 a['needs_identity_review']=a.song_identity!='source_catalog'
 a['candidate_for_history']=~a.invalid_required & a.event_type.isin(['karaoke','karaoke_candidate'])
 a=a.sort_values(['date','stream_id','song_id','source_record_id'],kind='stable')
 catalog=build_song_catalog(a)
 q=build_song_catalog(a,as_of);q['date']=as_of
 # Merge corroborating observations, retaining evidence and conflicts separately.
 occurrences=[]
 for (_, _),g in a.groupby(['stream_id','song_id'],sort=True):
  preferred=g.sort_values('source',kind='stable').iloc[0].to_dict()
  preferred['source_record_ids']='|'.join(g.source_record_id)
  preferred['sources']='|'.join(sorted(set(g.source)))
  preferred['date_conflict']=g.date.nunique()>1
  preferred['observation_count']=len(g)
  preferred['strict_history_eligible']=(not preferred['date_conflict'] and preferred['source']=='medicolle' and preferred['event_type']=='karaoke' and not preferred['invalid_required'])
  occurrences.append(preferred)
 occ=pd.DataFrame(occurrences)
 occ.to_csv(out/'song_occurrences.csv',index=False,encoding='utf-8-sig',lineterminator='\n')
 valid=occ[occ.strict_history_eligible].copy()
 f=features(valid,valid)
 latest=features(valid,q)
 for name,frame in [('performances',a),('historical_features',f),('next_candidates',latest),('song_catalog',catalog),('review_flags',a[a.possible_duplicate|a.invalid_required|a.needs_identity_review]),('streams',a[['stream_id','date','stream_title','event_type','completeness','stream_identity']].drop_duplicates())]:
  frame.to_csv(out/(name+'.csv'),index=False,encoding='utf-8-sig',lineterminator='\n')
 report={'as_of':as_of,'rows':len(a),'sources':[dict(source=k[0],period=k[1],rows=int(v)) for k,v in a.groupby(['source','period']).size().items()],
  'invalid_required':int(a.invalid_required.sum()),'possible_duplicate_rows':int(a.possible_duplicate.sum()),
  'provisional_identity_rows':int(a.needs_identity_review.sum()),'merged_occurrences':len(occ),'date_conflict_occurrences':int(occ.date_conflict.sum()),'history_rows':len(f),'candidate_songs':len(latest),
  'candidate_identities':{k:int(v) for k,v in latest.song_identity.value_counts().items()},
  'candidates_with_strict_history':int((latest.hist_singing_streams>0).sum()),
  'candidates_with_upgraded_identity':int((latest.song_identity!=latest.first_song_identity).sum()),
  'strict_history_without_catalog_identity':int(((latest.hist_singing_streams>0)&(latest.song_identity!='source_catalog')).sum()),
  'complete_dataset':False,'content_verified_against_audio':False,
  'limitations':['Source coverage and per-stream completeness unknown.','Historical features use source-categorized karaoke with catalog song IDs and no date conflicts; provisional Excel-only rows are excluded.','No absence labels or training set are inferred.','Same-title songs and provisional Excel identities require review.','Same-day rows excluded from history; no within-day ordering assumed.']}
 (out/'validation_report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
 print(json.dumps(report,ensure_ascii=False,indent=2));return a,f,latest
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--as-of',default='2026-11-03');args=p.parse_args();run(as_of=args.as_of)
