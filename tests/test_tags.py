import unittest
import pandas as pd
from runs.tag_metadata import classify,genre_matches,STYLE_RULES,THEME_RULES,ROOT
class TagTests(unittest.TestCase):
 def test_theme_does_not_claim_song_style(self):
  title='【歌枠】しっとりバラード多めの歌回'
  self.assertIn('抒情歌回',classify(title,THEME_RULES))
  self.assertEqual(classify('',STYLE_RULES),[])
 def test_genre_artist_disambiguation(self):
  b=dict(label={'value':'同名曲'},artist_label={'value':'歌手甲'},genre={'value':'genre'},genreLabel={'value':'摇滚'},item={'value':'item'})
  self.assertEqual(genre_matches('同名曲',['歌手乙'],[b]),[])
  self.assertEqual(len(genre_matches('同名曲',['歌手甲'],[b])),1)
 def test_membership_foreign_keys(self):
  d=ROOT/'data_processed';m=pd.read_csv(d/'song_stream_memberships.csv');s=pd.read_csv(d/'song_tags.csv');t=pd.read_csv(d/'stream_tags.csv')
  self.assertTrue(set(m.song_id)<=set(s.song_id));self.assertTrue(set(m.stream_id)<=set(t.stream_id))
  self.assertFalse(m[['song_id','stream_id']].duplicated().any())
  p=pd.read_csv(d/'performances.csv');self.assertEqual(set(zip(m.stream_id,m.song_id)),set(zip(p.stream_id,p.song_id)))
if __name__=='__main__':unittest.main()
