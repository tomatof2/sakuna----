import unittest

import pandas as pd

from runs.prepare_data import ROOT, build_song_catalog, features


class IdentityTests(unittest.TestCase):
    def setUp(self):
        # Use unsorted inputs so physical row order cannot pick the song metadata.
        self.rows = pd.DataFrame([
            ('mc_x', '2024-03-01', 'medicolle', 'source_catalog', 'Song', 'Artist', False),
            ('mc_x', '2024-01-01', 'original_excel', 'unique_title_match', 'SONG', 'Alias', False),
            ('mc_x', '2024-02-01', 'medicolle', 'source_catalog', 'Bad', 'Bad', True),
            ('mc_y', '2024-03-02', 'medicolle', 'source_catalog', 'New', 'Artist', False),
            ('mc_z', '2024-01-02', 'medicolle', 'source_catalog', 'Bad', 'Bad', True),
            ('local_x', '2024-01-02', 'original_excel', 'title_artist_provisional', 'Song', 'Other', False),
        ], columns=['song_id', 'date', 'source', 'song_identity', 'song_title', 'artist', 'invalid_required'])
        self.rows['stream_id'] = self.rows['source_record_id'] = self.rows.index.astype(str)

    def test_as_of_keeps_prior_identity_and_excludes_invalid_observations(self):
        cutoff = '2024-03-01'
        current = build_song_catalog(self.rows, cutoff)
        past = self.rows[self.rows.date < cutoff]
        pd.testing.assert_frame_equal(current, build_song_catalog(past))
        self.assertEqual(set(current.song_id), {'mc_x', 'local_x'})
        x = current.set_index('song_id').loc['mc_x']
        self.assertEqual((x.song_title, x.artist), ('SONG', 'Alias'))
        self.assertEqual(x.song_identity, 'unique_title_match')
        self.assertEqual(x.first_song_identity, 'unique_title_match')

    def test_prefer_catalog_metadata_preserving_first_match(self):
        for cutoff in (None, '2024-03-02'):
            with self.subTest(cutoff=cutoff):
                catalog = build_song_catalog(self.rows, cutoff).set_index('song_id')
                self.assertTrue(catalog.index.is_unique)
                self.assertNotIn('mc_z', catalog.index)
                self.assertEqual('mc_y' in catalog.index, cutoff is None)
                x = catalog.loc['mc_x']
                self.assertEqual((x.song_title, x.artist), ('Song', 'Artist'))
                self.assertEqual(x.song_identity, 'source_catalog')
                self.assertEqual(x.first_song_identity, 'unique_title_match')
                self.assertEqual(catalog.loc['local_x', 'song_identity'], 'title_artist_provisional')

    def test_no_history_and_unmatched_candidates(self):
        self.assertTrue(build_song_catalog(self.rows, '2024-01-01').empty)
        query = build_song_catalog(self.rows, '2024-03-02').assign(date='2024-03-02')
        history = pd.DataFrame(columns=['song_id', 'stream_id', 'period', 'event_type', 'date'])
        result = features(history, query)
        self.assertEqual(set(result.song_id), {'local_x', 'mc_x'})
        self.assertTrue((result.hist_singing_streams == 0).all())
        self.assertTrue((result.hist_days_since_last == '').all())

    def test_reject_ambiguous_date(self):
        with self.assertRaises(ValueError):
            build_song_catalog(self.rows, '2024-3-1')

    def test_god_knows_in_snapshot(self):
        rows = pd.read_csv(ROOT / 'data_processed/performances.csv', keep_default_na=False)
        history = pd.read_csv(ROOT / 'data_processed/historical_features.csv')
        catalog = build_song_catalog(rows, '2026-11-03')
        query = catalog.loc[catalog.song_id == 'mc_song_0137'].assign(date='2026-11-03')
        song = features(history, query).iloc[0]
        self.assertEqual(song.song_title, 'God knows...')
        self.assertEqual(song.first_song_identity, 'unique_title_match')
        self.assertEqual(song.song_identity, 'source_catalog')
        self.assertEqual(song.artist, '涼宮ハルヒ(C.V.平野綾)')
        self.assertEqual((song.hist_singing_streams, song.hist_sakuna_streams), (11, 3))


if __name__ == '__main__':
    unittest.main()
