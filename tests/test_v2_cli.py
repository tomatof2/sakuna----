"""Black-box checks for the v2 prediction CLI."""
import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[1]
CUTOFF = '2026-12-21'
VERSION = 'sakuna-hybrid-v2'


def invoke(command, *options, as_of=CUTOFF):
    return subprocess.run(
        [sys.executable, '-B', '-X', 'utf8', 'runs/predict.py', command,
         '--variant', 'v2', '--as-of', as_of, *options],
        cwd=ROOT, capture_output=True, encoding='utf-8', timeout=120,
    )


class HybridCliTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        folder = tempfile.TemporaryDirectory()
        cls.addClassCleanup(folder.cleanup)
        cls.model = Path(folder.name) / 'model.json'
        cls.training = invoke('train', '--output', cls.model)

    def result(self, process):
        self.assertEqual(process.returncode, 0, process.stderr)
        data = json.loads(process.stdout)
        self.assertEqual(data['version'], VERSION)
        self.assertEqual(data['as_of'], CUTOFF)
        return data

    def test_saved_model_matches_training_output(self):
        trained = self.result(self.training)
        self.assertEqual(json.loads(self.model.read_text(encoding='utf-8-sig')), trained)

    def test_reloaded_model_reproduces_themed_ranking(self):
        themes = ('--theme', '怀旧', '--theme', '动漫歌曲')
        direct = self.result(invoke('predict', *themes))
        loaded = self.result(invoke('predict', '--model', self.model, *themes))
        self.assertCountEqual(loaded['themes'], ['怀旧', '动漫歌曲'])
        self.assertEqual(loaded['top10'], direct['top10'])
        songs = loaded['top10']
        self.assertEqual(len(songs), 10)
        self.assertEqual(len({song['song_id'] for song in songs}), 10)
        self.assertGreaterEqual(loaded['candidate_count'], len(songs))
        for song in songs:
            self.assertTrue(song['song_id'] and song['song_title'] and song['reason'])
            self.assertTrue(math.isfinite(song['score']))

    def assert_rejected(self, path, as_of=CUTOFF):
        self.assertTrue(path.is_file())
        process = invoke('predict', '--model', path, as_of=as_of)
        self.assertNotEqual(process.returncode, 0)
        self.assertTrue(process.stderr.strip())
        self.assertNotIn('Traceback', process.stderr)

    def test_rejects_other_model_version(self):
        model = self.result(self.training)
        model['version'] = 'sakuna-mixture-v1'
        wrong = self.model.with_name('other-version.json')
        wrong.write_text(json.dumps(model), encoding='utf-8')
        self.assert_rejected(wrong)

    def test_rejects_other_cutoff(self):
        self.assert_rejected(self.model, as_of='2026-12-20')

    def test_backtest_coverage_and_hits_reconcile(self):
        report = self.result(invoke('backtest'))
        shows = report['shows']
        self.assertTrue(shows)
        self.assertEqual(report['show_count'], len(shows))
        self.assertEqual(len({s['stream_id'] for s in shows}), len(shows))
        for show in shows:
            self.assertLess(show['date'], CUTOFF)
            self.assertLessEqual(show['covered'], show['actual_count'])
            for key in ('hits', 'baseline_hits', 'conditional_hits'):
                self.assertGreaterEqual(show[key], 0)
                self.assertLessEqual(show[key], min(10, show['covered']))
        covered = sum(s['covered'] for s in shows)
        observed = sum(s['actual_count'] for s in shows)
        self.assertEqual(report['covered'], covered)
        self.assertEqual(report['observed'], observed)
        self.assertAlmostEqual(report['candidate_coverage'], covered / observed, places=5)
        for metric, key in [('model', 'hits'), ('frequency', 'baseline_hits'),
                            ('if_theme_known', 'conditional_hits')]:
            self.assertEqual(report['metrics'][metric]['hits'], sum(s[key] for s in shows))


if __name__ == '__main__':
    unittest.main()
