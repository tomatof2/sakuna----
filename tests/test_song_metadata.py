import json
import unittest

import pandas as pd

from runs.tag_metadata import ROOT, genre_matches, load_media_tables, norm, note_tags


class SongMetadataTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.folder = ROOT / 'data_processed'
        cls.songs = pd.read_csv(cls.folder / 'song_tags.csv', keep_default_na=False, dtype=str).set_index('song_id')
        cls.catalog = pd.read_csv(cls.folder / 'song_catalog.csv', keep_default_na=False).set_index('song_id')
        cls.works, cls.overrides, cls.releases, cls.extra = load_media_tables(
            ROOT / 'data_raw', cls.catalog.song_title.to_dict()
        )

    def test_titles_are_not_media_keywords(self):
        for note in ('《No Game No Life》/《游戏人生》 OP', '《NEW GAME!》 OP'):
            tags, _ = note_tags(note, self.works)
            self.assertIn('动画关联', tags['category'])
            self.assertNotIn('游戏关联', tags['category'])
        for note in ('《游戏人生》 OP', '《NEW GAME!》 OP', '《未知作品》ED'):
            tags, _ = note_tags(note, {})
            self.assertEqual(tags['category'], ['作品主题/插曲'])
        tags, _ = note_tags('BEASTARS/动物狂想曲 第二季 OP', self.works)
        self.assertIn('动画关联', tags['category'])
        self.assertNotIn('动画关联', note_tags('不日常 OP', self.works)[0]['category'])

    def test_matching_requires_a_whole_artist_name(self):
        item = {'label': {'value': 'Pretender'}, 'artist_label': {'value': 'ABC'}}
        self.assertEqual(genre_matches('Pretender', ['ABCDEF'], [item]), [])
        self.assertEqual(genre_matches('Pretender\u202a\u202c', ['ABC、DEF'], [item]), [item])

    def test_current_catalog_and_cutoff_consistency(self):
        self.assertTrue(self.songs.index.is_unique)
        self.assertEqual(set(self.songs.index), set(self.catalog.index))
        for col in ('song_identity', 'song_title'):
            self.assertEqual(self.songs[col].to_dict(), self.catalog[col].to_dict())
        q = pd.read_csv(self.folder / 'next_candidates.csv', keep_default_na=False)
        strict = q[q.hist_singing_streams > 0]
        self.assertTrue(strict.song_identity.eq('source_catalog').all())

    def test_song_id_disambiguates_orange_and_overrides_wrong_role(self):
        spyair, toradora = self.songs.loc['mc_song_0360'], self.songs.loc['mc_song_0420']
        self.assertEqual(norm(spyair.song_title), norm(toradora.song_title))
        self.assertIn('ハイキュー', spyair.work_titles)
        self.assertEqual(spyair.media_role_tags, '主题曲')
        self.assertEqual(toradora.media_role_tags, 'ED')
        self.assertEqual(toradora.work_titles, 'とらドラ！')
        self.assertEqual(self.songs.loc['mc_song_1757'].media_role_tags, 'OP')
        self.assertEqual(self.songs.loc['mc_song_0508'].work_titles, 'ノーゲーム・ノーライフ')
        self.assertNotIn('游戏关联', self.songs.loc['mc_song_0508'].song_category_tags)

    def test_song_sources_and_dates_survive_export(self):
        for sid, refs in self.overrides.items():
            r = self.songs.loc[sid]
            self.assertEqual(r.media_basis, 'song_reference')
            evidence = json.loads(r.tag_evidence)
            for ref in refs:
                self.assertIn(ref['work_title'], r.work_titles.split('|'))
                self.assertIn(ref['media_type'] + '关联', r.song_category_tags.split('|'))
                self.assertIn(dict(source='song_media_overrides', **ref), evidence)
        for sid, ref in self.releases.items():
            r = self.songs.loc[sid]
            self.assertEqual(r.release_date, ref['release_date'])
            self.assertEqual(r.release_year, r.release_date[:4])
            self.assertEqual(r.release_decade, r.release_year[:3] + '0s')
            self.assertIn(dict(source='release_overrides', **ref), json.loads(r.tag_evidence))
        for sid, refs in self.extra.items():
            r = self.songs.loc[sid]
            for ref in refs:
                self.assertIn(dict(source='song_tag_references', **ref), json.loads(r.tag_evidence))
                for col, field in [('style', 'song_style_tags'), ('category', 'song_category_tags')]:
                    if ref[col]:
                        self.assertLessEqual(set(ref[col].split('|')), set(r[field].split('|')))

    def test_membership_rows_and_three_anime_shows(self):
        m = pd.read_csv(self.folder / 'song_stream_memberships.csv', dtype=str, keep_default_na=False)
        for col in ['work_titles', 'media_role_tags', 'song_category_tags', 'song_style_tags', 'release_decade']:
            self.assertTrue(m[col].eq(m.song_id.map(self.songs[col])).all(), col)
        ids = {'youtube_FeSuhfZ9AI4', 'youtube_KkZ4H7d4WOc', 'youtube_K-od-aY-ZI4'}
        anime = m[m.stream_id.isin(ids)]
        self.assertEqual(anime.song_id.nunique(), 30)
        self.assertTrue(anime.media_basis.eq('song_reference').all())
        self.assertTrue(anime.song_category_tags.str.contains('动画关联').all())


if __name__ == '__main__':
    unittest.main()
