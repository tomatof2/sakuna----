"""Attach auditable semantic metadata without guessing from song titles or artist fame."""
from pathlib import Path
import json,re,unicodedata
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]
# Each match retains the exact source excerpt; stream themes never become song genres.
STYLE_RULES={
 '抒情/慢板':r'(?:抒情|慢板|バラード|ballad)',
 '摇滚':r'(?:摇滚|ロック曲|rock\s+(?:song|music))',
 '爵士':r'(?:爵士|ジャズ|jazz)',
 '电子':r'(?:电子音乐|电子舞曲|エレクトロ|electronic\s+(?:song|music)|\bEDM\b)',
 '说唱':r'(?:说唱|ラップ曲|hip[ -]?hop|rap\s+(?:song|music))',
 '民谣':r'(?:民谣|フォークソング|folk\s+(?:song|music))',
}
CATEGORY_RULES={
 'VOCALOID':r'(?:VOCALOID|ボーカロイド|ボカロ)',
 '动画关联':r'(?:アニメ|动画|動漫|动漫|\banime\b)',
 '游戏关联':r'(?:ゲーム|游戏|遊戲|\bgame\b)',
 '影视关联':r'(?:ドラマ|电视剧|电视剧|电影|映画)',
 '作品主题/插曲':r'(?:主题曲|主題歌|插入曲|挿入歌|(?:^|[\s、/])(?:OP|ED)\d*(?:$|[\s、/]))',
}
MOOD_RULES={'励志':r'励志','治愈':r'(?:治愈|治癒)','悲伤':r'(?:悲伤|悲傷|哀しい|悲しい)'}
ROLE_RULES={'OP':r'(?<![A-Za-z])OP\d*(?![A-Za-z])','ED':r'(?<![A-Za-z])ED\d*(?![A-Za-z])','插曲':r'插入曲|挿入歌','主题曲':r'主题曲|主題歌'}
THEME_RULES={
 '抒情歌回':r'バラード|しっとり|抒情|ballad',
 '动漫歌曲':r'アニソン|アニメソング|动漫|动画歌曲',
 'VOCALOID':r'VOCALOID|ボカロ|ボーカロイド',
 '怀旧':r'老人会|懐かし|懐\s*か\s*し|懐メロ|古の|怀旧',
 '生日':r'誕生日|おたんじょうび|birthday|生日',
 '周年纪念':r'周年|anniversary',
 '情人节':r'バレンタイン|ばれんたいん|valentine|情人节',
 '七夕':r'七夕|織姫',
 '圣诞节':r'クリスマス|christmas|圣诞',
 '耐久/目标挑战':r'耐久|目指|[0-9０-９]+曲歌',
 '点歌':r'リクエスト|request|点歌',
 '钢琴伴奏':r'ピアノ|piano',
 '吉他伴奏':r'ギター|guitar',
}
def classify(value,rules):
 return [label for label,pattern in rules.items() if re.search(pattern,value,re.I)]
def join(values):return '|'.join(sorted(set(values)))
def norm(s):return re.sub(r'\s+',' ',unicodedata.normalize('NFKC',str(s)).casefold()).strip()
def genre_matches(title,artists,rows):
 matched=[]
 for b in rows:
  if norm(b['label']['value'])!=norm(title):continue
  name=norm(b['artist_label']['value'])
  if name and any(name==norm(a) or (len(name)>=3 and name in norm(a)) for a in artists if a):matched.append(b)
 return matched
def run(root=ROOT):
 out=root/'data_processed';p=pd.read_csv(out/'performances.csv',keep_default_na=False)
 raw=pd.read_excel(root/'data_raw/akua 歌  2023.08.28.xlsx',dtype=str,sheet_name='汇总').fillna('')
 descriptions={'excel_row_'+str(i+2):r['简介 （说明）'] for i,r in raw.iterrows()}
 snapshot=json.loads((root/'data_raw/medicolle_snapshot.json').read_text())
 source_songs={s['id']:s for s in snapshot['songs']}
 genrepath=root/'data_raw/wikidata_genres.json'
 genredoc=json.loads(genrepath.read_text()) if genrepath.exists() else {'batches':[]}
 genrerows=[b for batch in genredoc['batches'] for b in batch['bindings']]
 creatorids={c['memberId'] for c in snapshot['creators']}
 songrows=[]
 for sid,g in p.groupby('song_id',sort=True):
  info=source_songs.get(sid.removeprefix('mc_'),{}) if sid.startswith('mc_') else {}
  evidence=[];styles=[];categories=[];moods=[];roles=[]
  for r in g[g.source=='original_excel'].itertuples():
   excerpt=descriptions.get(r.source_record_id,'')
   # A repeated observation may have the same note; keep all provenance in evidence.
   found={k:classify(excerpt,rules) for k,rules in [('style',STYLE_RULES),('category',CATEGORY_RULES),('mood',MOOD_RULES),('media_role',ROLE_RULES)]}
   styles+=found['style'];categories+=found['category'];moods+=found['mood'];roles+=found['media_role']
   if any(found.values()):evidence.append(dict(source_record_id=r.source_record_id,source_url=r.source_url,excerpt=excerpt,tags=found))
  matched=genre_matches(g.iloc[0].song_title,[info.get('originalArtist','')]+list(g.artist),genrerows)
  for b in matched:
   styles.append(b['genreLabel']['value'])
  if matched:
   evidence.append(dict(source='wikidata',match='exact_title_and_original_artist_label',assertions=[dict(item=b['item']['value'],genre=b['genre']['value'],genre_label=b['genreLabel']['value'],artist_label=b['artist_label']['value']) for b in matched]))
  if info.get('originalCreatorId') in creatorids:
   categories.append('本人原创曲');evidence.append(dict(source='medicolle_song_catalog',field='originalCreatorId',value=info['originalCreatorId']))
  songrows.append(dict(song_id=sid,song_title=g.iloc[0].song_title,original_artist=info.get('originalArtist') or join(g.artist),
   release_date=info.get('releaseDate',''),song_style_tags=join(styles) or '未知',song_category_tags=join(categories) or '未知',
   song_mood_tags=join(moods) or '未知',media_role_tags=join(roles) or '未知',
   style_status=('wikidata_title_artist_match_unreviewed' if matched else 'source_text_rule_match_unreviewed') if styles else 'unknown_no_explicit_source',
   song_identity='source_catalog' if info else 'title_artist_provisional',tag_evidence=json.dumps(evidence,ensure_ascii=False)))
 songs=pd.DataFrame(songrows);songs.to_csv(out/'song_tags.csv',index=False,encoding='utf-8-sig')
 streamrows=[]
 for sid,g in p.groupby('stream_id',sort=True):
  titles=sorted(set(g.stream_title));tags=join([x for t in titles for x in classify(t,THEME_RULES)])
  streamrows.append(dict(stream_id=sid,stream_dates=join(g.date),stream_titles=json.dumps(titles,ensure_ascii=False),
   stream_theme_tags=tags or '未标明主题',stream_type_tags=join(g.event_type),period_tags=join(g.period),
   theme_status='title_rule_match_unreviewed' if tags else 'unknown',stream_identity=join(g.stream_identity),
   theme_evidence=json.dumps([dict(title=t,tags=classify(t,THEME_RULES)) for t in titles],ensure_ascii=False)))
 streams=pd.DataFrame(streamrows);streams.to_csv(out/'stream_tags.csv',index=False,encoding='utf-8-sig')
 # One row per membership, with all source IDs for tracing corroboration and repeats.
 member=p.groupby(['stream_id','song_id'],sort=True).agg(source_record_ids=('source_record_id',join),source_tags=('source',join),mapping_review_required=('needs_identity_review','max'),date_values=('date',join)).reset_index()
 member['date_conflict']=member.date_values.str.contains('|',regex=False)
 member=member.merge(songs[['song_id','song_title','song_style_tags','song_category_tags','media_role_tags']],on='song_id',validate='many_to_one').merge(streams[['stream_id','stream_dates','stream_titles','stream_theme_tags']],on='stream_id',validate='many_to_one')
 member.to_csv(out/'song_stream_memberships.csv',index=False,encoding='utf-8-sig')
 # Song-level convenience table: all observed sessions for each song, not one forced session.
 assoc=member.groupby('song_id').stream_id.apply(lambda x:json.dumps(sorted(set(x)),ensure_ascii=False)).rename('appeared_in_stream_ids')
 songs=songs.merge(assoc,on='song_id',validate='one_to_one');songs.to_csv(out/'song_tags.csv',index=False,encoding='utf-8-sig')
 report={'songs':len(songs),'streams':len(streams),'memberships':len(member),
  'songs_with_explicit_style':int((songs.song_style_tags!='未知').sum()),'songs_with_category':int((songs.song_category_tags!='未知').sum()),
  'streams_with_title_theme':int((streams.stream_theme_tags!='未标明主题').sum()),
  'all_content_human_verified':False,'style_not_inferred_from_stream_theme':True}
 (out/'semantic_tag_report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2));print(json.dumps(report,ensure_ascii=False,indent=2))
 return songs,streams,member
if __name__=='__main__':run()
