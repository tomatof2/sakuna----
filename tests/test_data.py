import unittest
import pandas as pd
from runs.prepare_data import features,load_rows,ROOT
class DataTests(unittest.TestCase):
 def test_strict_past_and_no_same_day_leakage(self):
  h=pd.DataFrame([dict(date=d,stream_id=s,song_id='x',period='aqua',event_type='karaoke') for d,s in [('2020-01-01','a'),('2020-01-02','b'),('2020-01-03','c')]])
  q=pd.DataFrame([dict(date='2020-01-02',song_id='x')])
  f=features(h,q).iloc[0]
  self.assertEqual(f.hist_singing_streams,1);self.assertEqual(f.hist_days_since_last,1)
  pd.testing.assert_frame_equal(features(h,q),features(h[h.date<'2020-01-02'],q))
 def test_unknown_song(self):
  h=pd.DataFrame([dict(date='2020-01-01',stream_id='a',song_id='x',period='aqua',event_type='karaoke')])
  r=features(h,pd.DataFrame([dict(date='2020-01-02',song_id='new')])).iloc[0]
  self.assertEqual(r.hist_singing_streams,0);self.assertEqual(r.hist_days_since_last,'')
 def test_optional_missing_kept_and_references_valid(self):
  d=load_rows(ROOT);self.assertEqual(len(d[d.source=='original_excel']),1757)
  self.assertGreater(len(d[d.source=='medicolle']),0)
  self.assertTrue(d.date.str.match(r'^\d{4}-\d{2}-\d{2}$').all())
  self.assertTrue(d.stream_title.str.len().gt(0).all())
  self.assertFalse(d[['source','source_record_id']].duplicated().any())
 def test_generated_outputs(self):
  p=pd.read_csv(ROOT/'data_processed/performances.csv')
  o=pd.read_csv(ROOT/'data_processed/song_occurrences.csv')
  f=pd.read_csv(ROOT/'data_processed/historical_features.csv')
  self.assertEqual(len(p),len(load_rows(ROOT)))
  self.assertFalse(o[['stream_id','song_id']].duplicated().any())
  self.assertFalse(f.date_conflict.any())
  self.assertTrue(f.strict_history_eligible.all())
  self.assertTrue((f.hist_singing_streams<=f.hist_total_observed_streams).all())
  self.assertTrue((f.hist_count_30d<=f.hist_count_90d).all())
  self.assertTrue((f.hist_count_90d<=f.hist_count_365d).all())
if __name__=='__main__':unittest.main()
