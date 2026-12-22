"""Offline panel builder checks using synthetic data only."""
import csv
import json
from pathlib import Path
import tempfile
import unittest

from runs.build_panel import build_panel


AQUA, SAKUNA, PEER = 'member_0001', 'member_0002', 'member_0003'


class PanelTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.headers = []
        self.tables = {
            'Creators': [dict(memberId=AQUA, slug='minato-aqua'),
                         dict(memberId=SAKUNA, slug='yuuki-sakuna'),
                         dict(memberId=PEER, slug='other')],
            'Songs': [dict(id=f'song_{i:04}', title=f'曲{i}', originalArtist='作曲者')
                      for i in range(1, 5)],
            'Videos': [], 'Performances': [],
        }

    def show(self, i, creator=PEER, songs=(1, 2, 3), start='2020-01-01T20:00:00Z'):
        vid = f'v{i:010}'
        self.headers.append(dict(videoId=vid, creatorId=creator, videoType='歌枠',
                                 startedAt=start, originalTitle='アニソン老人会'))
        self.tables['Performances'].extend(
            dict(creatorId=creator, videoId=vid, videoType='歌枠', songId=f'song_{s:04}')
            for s in songs)
        return vid

    def build(self, conflicts=''):
        master, video, flags = [self.root / name for name in ('m.js', 'v.js', 'flags.csv')]
        master.write_text(''.join(f'window.MediColle{k} = {json.dumps(v)};\n'
                                  for k, v in self.tables.items()), encoding='utf-8')
        video.write_text('const header = {videos: ' + json.dumps(self.headers) + '};', encoding='utf-8')
        flags.write_text('date,period,stream_id,song_id,date_conflict\n' + conflicts, encoding='utf-8')
        build_panel(master, video, '2020-01-03', self.root, flags)
        with (self.root / 'panel.csv').open(encoding='utf-8', newline='') as f:
            return list(csv.DictReader(f))

    def test_shanghai_boundary_and_both_karaoke_labels(self):
        kept = self.show(1, AQUA, (1,))
        self.show(2, AQUA, (2,), '2020-01-02T16:00:00Z')  # Shanghai midnight
        self.show(3, AQUA, (3,), None)
        self.show(4, AQUA, (4,))
        self.headers[-1]['videoType'] = 'LIVE'
        self.show(5, AQUA, (4,))
        self.tables['Performances'][-1]['videoType'] = 'LIVE'
        row, = self.build()
        self.assertEqual((row['video'], row['day'], row['period']), (kept, '2020-01-02', 'aqua'))
        self.assertEqual(set(row['themes'].split('|')), {'动漫歌曲', '怀旧'})

    def test_peer_exclusion_uses_all_credit_sources(self):
        self.show(1)
        self.headers[-1]['creatorId'] = AQUA
        vid = self.show(2)
        self.tables['Videos'].append(dict(videoId=vid, creatorId=SAKUNA))
        vid = self.show(3)
        self.tables['Performances'].append(dict(videoId=vid, creatorId=AQUA, videoType='LIVE'))
        kept = self.show(4)
        self.assertEqual([r['video'] for r in self.build()], [kept])

    def test_peer_threshold_counts_distinct_songs(self):
        self.show(1, songs=(4, 4, 2))
        self.show(2, songs=(3, 1, 2, 3))
        row, = self.build()
        self.assertEqual(row['songs'], 'mc_song_0001|mc_song_0002|mc_song_0003')
        with (self.root / 'panel_songs.csv').open(encoding='utf-8', newline='') as f:
            self.assertEqual([r['song_title'] for r in csv.DictReader(f)], ['曲1', '曲2', '曲3'])

    def test_conflict_excludes_only_one_song_video_pair(self):
        first = self.show(1, SAKUNA, (1, 2, 2))
        self.show(2, SAKUNA, (1,))
        rows = self.build(f'2020-01-02,sakuna,youtube_{first},mc_song_0001,True\n')
        self.assertEqual([r['songs'] for r in rows], ['mc_song_0002', 'mc_song_0001'])

    def test_missing_or_duplicate_used_song_rejected(self):
        self.show(1)
        songs = self.tables['Songs']
        for bad in (songs[1:], songs + [songs[0]]):
            self.tables['Songs'] = bad
            with self.assertRaisesRegex(ValueError, 'song IDs'):
                self.build()

    def test_duplicate_header_rejected(self):
        self.show(1)
        self.show(1)
        with self.assertRaisesRegex(ValueError, 'duplicate karaoke video'):
            self.build()
