"""Small chronological fixtures for the transfer ranker, independent of the CSV snapshot."""
import unittest
from dataclasses import replace

import numpy as np
import runs.transfer as tr


def event(day, video, period, *songs, themes=()):
    return tr.Event(day, 'creator_' + period, video, period,
                    frozenset(themes), frozenset(songs))


class TransferTests(unittest.TestCase):
    def setUp(self):
        self.history = [
            event('2024-01-01', 'a1', 'aqua', 'one', 'two'),
            event('2024-01-02', 'p1', 'peer', 'one', 'peer_only'),
            event('2024-01-03', 's1', 'sakuna', 'two', 'three'),
        ]

    def test_empty_history(self):
        with self.assertRaises(ValueError):
            tr.predict([], '2024-01-04')

    def test_candidates_are_unique_personal_history(self):
        result = tr.predict(self.history, '2024-01-04')
        self.assertEqual(result['candidate_count'], 3)
        self.assertCountEqual([r['song_id'] for r in result['top10']], ['one', 'two', 'three'])

    def test_same_day_and_future_are_invisible_even_with_a_theme(self):
        later = [
            event('2024-01-04', 'p2', 'peer', 'one', 'two', themes=['动漫歌曲']),
            event('2024-01-04', 's2', 'sakuna', 'one', 'today', themes=['动漫歌曲']),
            event('2024-01-05', 's3', 'sakuna', 'future', 'two'),
        ]
        themes = frozenset(['动漫歌曲'])
        before = tr.predict(self.history, '2024-01-04', themes=themes)
        after = tr.predict(self.history + later, '2024-01-04', themes=themes)
        self.assertEqual(before['top10'], after['top10'])
        self.assertEqual(before['candidate_count'], after['candidate_count'])

    def test_only_sakuna_is_evaluated_and_pool_expands_after_each_day(self):
        events = self.history + [
            event('2024-01-04', 's2', 'sakuna', 'three', 'four'),
            event('2024-01-05', 's3', 'sakuna', 'four'),
        ]
        rows = tr.backtest(events, '2024-01-05')['shows']
        self.assertEqual([(r['date'], r['video']) for r in rows],
                         [('2024-01-03', 's1'), ('2024-01-04', 's2')])
        self.assertCountEqual(rows[0]['predicted_ids'], ['one', 'two'])
        self.assertCountEqual(rows[1]['predicted_ids'], ['one', 'two', 'three'])
        self.assertEqual([(r['hits'], r['baseline_hits']) for r in rows], [(1, 1), (1, 1)])

    def test_changing_target_setlist_changes_hits_but_not_blind_ranking(self):
        past = [event('2024-01-01', 'a1', 'aqua', *[f's{i}' for i in range(14)])]

        def evaluate(songs):
            target = event('2024-01-02', 's1', 'sakuna', *songs)
            return tr.backtest(past + [target], '2024-01-03')['shows'][0]

        first = evaluate(['unseen'])
        second = evaluate(first['predicted_ids'])
        self.assertEqual(first['predicted_ids'], second['predicted_ids'])
        self.assertEqual(len(set(first['predicted_ids'])), 10)
        self.assertEqual((first['hits'], second['hits']), (0, 10))

    def test_repeatable_scores_and_order(self):
        def ranking():
            rows = tr.predict(self.history, '2024-01-04')['top10']
            return [(r['song_id'], r['score']) for r in rows]

        self.assertEqual(ranking(), ranking())

    def test_network_freeze_fingerprint_and_forward_replay(self):
        events = [event(f'2024-01-0{i+1}', f'a{i}', 'aqua', *[f's{j}' for j in range(i, i+12)])
                  for i in range(6)]
        target = event('2024-11-11', 's1', 'sakuna', 's3', 's13')
        events.append(target)
        model = tr.train(events, '2025-01-01')
        self.assertEqual(model['training_lists'], 3)
        self.assertEqual(model, tr.train(events[:-1], target.day))
        result = tr.predict(events, target.day, model=model)
        ids = [r['song_id'] for r in result['top10']]
        row = tr.backtest(events, '2025-01-01', model=model)['shows'][0]
        self.assertEqual(ids, row['predicted_ids'])
        with self.assertRaises(ValueError):
            tr.predict(events[1:], target.day, model=model)
        with self.assertRaises(ValueError):
            tr.predict(events, target.day, model=dict(model, scale=[0]*len(tr.FEATURES)))
        changed = events[:-1] + [replace(target, songs=frozenset(ids))]
        self.assertEqual(tr.backtest(changed, '2025-01-01', model=model)['shows'][0]['hits'], 10)

    def test_listwise_gradient(self):
        rng = np.random.default_rng(42)
        x = rng.normal(size=(5, 3))
        params = [rng.normal(size=shape) for shape in [(3, 4), (4,), (4,)]]
        y = np.array([0., 1., 0.5, 0., 0.5])
        grad = tr.gradient(x, y, np.array([2, 3]), params)

        def loss():
            scores = tr.forward(x, params)[1]
            normalizers = sum(np.log(np.exp(s).sum()) for s in (scores[:2], scores[2:]))
            return (normalizers - scores @ y) / 2

        for p, g in zip(params, grad):
            for i in np.ndindex(p.shape):
                old = p[i]
                p[i] = old + 1e-5
                plus = loss()
                p[i] = old - 1e-5
                minus = loss()
                p[i] = old
                self.assertAlmostEqual(g[i], (plus-minus)/2e-5, places=7)
