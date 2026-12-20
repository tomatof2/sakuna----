"""Exercise the public prediction commands without importing the model."""
import json
import math
import subprocess
import sys
import unittest
from datetime import date
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
AS_OF = '2026-11-03'


def run_cli(command, *options, as_of=AS_OF):
    return subprocess.run(
        [sys.executable, '-B', '-X', 'utf8', 'runs/predict.py', command,
         '--as-of', as_of, *options],
        cwd=ROOT, capture_output=True, encoding='utf-8', timeout=120,
    )


class PredictionCliTests(unittest.TestCase):
    def read_result(self, command, *options):
        process = run_cli(command, *options)
        self.assertEqual(process.returncode, 0, process.stderr)
        result = json.loads(process.stdout)
        self.assertEqual(result['as_of'], AS_OF)
        return result

    def test_train_returns_weights(self):
        weights = self.read_result('train')['weights']
        self.assertIsInstance(weights, dict)
        self.assertTrue(weights)

    def test_themed_prediction_is_reproducible(self):
        options = ('--theme', '怀旧', '--theme', '动漫歌曲')
        result = self.read_result('predict', *options)
        self.assertCountEqual(result['themes'], ['怀旧', '动漫歌曲'])
        songs = result['top10']
        self.assertEqual(len(songs), 10)
        self.assertGreaterEqual(result['candidate_count'], len(songs))
        self.assertEqual(len({s['song_id'] for s in songs}), len(songs))
        for song in songs:
            self.assertTrue(song['song_id'])
            self.assertTrue(song['song_title'])
            self.assertTrue(math.isfinite(song['score']))
            self.assertTrue(song['reason'])
        self.assertEqual(self.read_result('predict', *options)['top10'], songs)

    def test_backtest_reports_only_earlier_shows(self):
        shows = self.read_result('backtest')['shows']
        self.assertTrue(shows)
        self.assertEqual(len({s['stream_id'] for s in shows}), len(shows))
        for show in shows:
            self.assertLess(date.fromisoformat(show['date']), date.fromisoformat(AS_OF))
            self.assertGreater(show['actual_count'], 0)
            self.assertTrue({'covered', 'hits', 'baseline_hits'} <= show.keys())

    def test_predict_rejects_invalid_or_empty_cutoffs_cleanly(self):
        for cutoff in ('2026-02-30', '1900-01-01'):
            with self.subTest(as_of=cutoff):
                process = run_cli('predict', as_of=cutoff)
                self.assertNotEqual(process.returncode, 0)
                message = process.stdout + process.stderr
                self.assertTrue(message.strip())
                self.assertNotIn('Traceback', message)


if __name__ == '__main__':
    unittest.main()
