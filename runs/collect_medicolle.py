"""Download public site data assets and retain only the two selected performers."""
import concurrent.futures, hashlib, json, re, urllib.request
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
def download(url):
 if not url.startswith('https://mediacollection.jp/'):raise ValueError('Unexpected source host')
 req=urllib.request.Request(url,headers={'User-Agent':'SakunaSongData/1.0 (research; public data)'})
 with urllib.request.urlopen(req,timeout=60) as r:
  data=r.read(30_000_001)
 if len(data)>30_000_000:raise ValueError('Source asset too large')
 return data

def collect():
 page='https://mediacollection.jp/creator/minato-aqua';html=download(page).decode('utf8')
 urls=[u for u in re.findall(r'<script[^>]+src="([^"]+)"',html) if re.search(r'/(master-data|video-data)\.js(?:\?|$)',u)]
 if len(urls)!=2:raise ValueError('Source schema changed; expected two data assets')
 with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex:assets=dict(zip(urls,ex.map(download,urls)))
 master=next(b.decode('utf8') for u,b in assets.items() if '/master-data.js' in u)
 dec=json.JSONDecoder();d={m[1]:dec.raw_decode(master,m.end())[0] for m in re.finditer(r'window\.(\w+)\s*=',master)}
 creators=[c for c in d['MediColleCreators'] if c.get('slug') in ['minato-aqua','yuuki-sakuna']]
 if len(creators)!=2:raise ValueError('Missing expected creators')
 ids={c['memberId'] for c in creators};ps=[p for p in d['MediCollePerformances'] if p.get('creatorId') in ids]
 vids={p['videoId'] for p in ps};songs={p['songId'] for p in ps}
 video=next(b.decode('utf8') for u,b in assets.items() if '/video-data.js' in u)
 metadata=dec.raw_decode(video,video.index('videos:')+7)[0]
 from datetime import datetime,timezone
 out={'creators':creators,'performances':ps,'songs':[s for s in d['MediColleSongs'] if s['id'] in songs],
  'video_metadata':[v for v in metadata if v['videoId'] in vids], 'videos':[v for v in d['MediColleVideos'] if v.get('videoId') in vids],
  'provenance':{'page':page,'source_scripts':urls,'sha256':{u:hashlib.sha256(b).hexdigest() for u,b in assets.items()},'retrieved_on':datetime.now(timezone.utc).isoformat(),'completeness':'unknown'}}
 path=ROOT/'data_raw/medicolle_snapshot.json';temp=path.with_suffix('.tmp');temp.write_text(json.dumps(out,ensure_ascii=False,indent=2),encoding='utf-8');temp.replace(path)
 print(f'Saved {len(ps)} observations from {len(vids)} videos')
if __name__=='__main__':collect()
