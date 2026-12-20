"""Fetch genre evidence from Wikidata; matching and review status are applied separately."""
import concurrent.futures,json,urllib.request,urllib.parse
from datetime import datetime,timezone
from pathlib import Path
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]
def collect(retry_failed=False):
 titles=sorted(set(pd.read_csv(ROOT/'data_processed/song_tags.csv',keep_default_na=False).song_title))
 prior=[]
 if retry_failed:
  doc=json.loads((ROOT/'data_raw/wikidata_genres.json').read_text(encoding='utf-8'))
  prior=[b for b in doc['batches'] if 'error' not in b]
  completed={t for b in prior for t in b['titles']}
  titles=[t for t in titles if t not in completed]
 def batch(items):
  values=' '.join(json.dumps(t,ensure_ascii=False)+'@'+lang for t in items for lang in ['ja','en','zh'])
  query='''SELECT DISTINCT ?label ?item ?genre ?genreLabel ?artist_label WHERE { VALUES ?label { %s } ?item rdfs:label ?label; wdt:P136 ?genre; wdt:P175 ?artist. ?artist rdfs:label ?artist_label. FILTER(LANG(?artist_label) IN ("ja","en","zh")) SERVICE wikibase:label { bd:serviceParam wikibase:language "zh,ja,en". } }'''%values
  url='https://query.wikidata.org/sparql?'+urllib.parse.urlencode({'query':query,'format':'json'})
  req=urllib.request.Request(url,headers={'User-Agent':'SakunaSongData/1.0 (public music metadata research)'})
  try:
   with urllib.request.urlopen(req,timeout=55) as r:data=json.load(r)
   return {'titles':items,'query':query,'bindings':data['results']['bindings']}
  except Exception as e:return {'titles':items,'query':query,'error':str(e),'bindings':[]}
 with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex:
  batches=list(ex.map(batch,[titles[i:i+10] for i in range(0,len(titles),10)]))
 batches=prior+batches
 out={'source':'https://query.wikidata.org/sparql','license':'CC0','retrieved_at':datetime.now(timezone.utc).isoformat(),'batches':batches}
 path=ROOT/'data_raw/wikidata_genres.json';temp=path.with_suffix('.tmp');temp.write_text(json.dumps(out,ensure_ascii=False,indent=2),encoding='utf-8');temp.replace(path)
 print('batches',len(batches),'failed',sum('error' in x for x in batches),'bindings',sum(len(x['bindings']) for x in batches))
if __name__=='__main__':
 import argparse
 p=argparse.ArgumentParser();p.add_argument('--retry-failed',action='store_true');args=p.parse_args();collect(args.retry_failed)
