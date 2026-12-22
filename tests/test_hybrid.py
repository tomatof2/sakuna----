import json
import math
import unittest

import numpy as np

from runs import hybrid as net, predict as base


def show(day, sid, ids, period='sakuna', themes=()):
    return base.Show(day, sid, period, {s: (s, s) for s in ids}, frozenset(themes))


class HybridTests(unittest.TestCase):
    def setUp(self):
        self.history = [
            show('2024-01-01', 'a', 'pq', 'aqua', ['怀旧']),
            show('2024-01-02', 'b', 'pr', 'aqua'),
            show('2024-02-20', 'c', 'pqrst', 'aqua'),
            show('2025-01-01', 'd', 'qx', themes=['怀旧']),
            show('2025-01-01', 'e', 'xy'),
            show('2025-02-01', 'f', 'xp'),
        ]
        self.day = '2025-01-01'
        self.end = '2025-03-01'

    def test_prequential_em_equals_short_mixture(self):
        choices, samples, _ = net.replay(self.history, None)
        for i, (_, prior, target) in enumerate(samples):
            np.testing.assert_allclose(net.em_weights(choices[:i]), base.fit(choices[:i]), atol=1e-9)
            self.assertAlmostEqual(float(np.exp(prior).sum()), 1)
            self.assertAlmostEqual(float(target.sum()), 1)
        reference = base.train(self.history, self.end, 3)
        np.testing.assert_allclose(net.em_weights(choices), list(reference['weights'].values()))
        self.assertEqual(reference['training_choices'], 7)

    def test_future_and_same_day_are_hidden(self):
        prior = self.history[:3]
        model = net.train(prior, self.day)
        self.assertEqual(net.train(self.history, self.day), model)
        blind = net.predict(self.history, self.day, model)
        self.assertEqual(blind, net.predict(prior, self.day, model))
        picks = [s['song_id'] for s in blind['top10']]
        report = net.backtest(list(reversed(self.history)), self.end)
        for row in report['shows'][:2]:
            self.assertEqual(row['predicted_ids'], picks)
            self.assertNotIn('x', row['predicted_ids'])
        self.assertEqual([r['covered'] for r in report['shows']], [1, 0, 2])
        # Changing a later setlist must not even change early training inputs.
        changed = self.history[:-1] + [show('2025-02-01', 'f', 'abc')]
        for original, alternate in zip(net.replay(self.history, None)[1], net.replay(changed, None)[1]):
            np.testing.assert_array_equal(original[0], alternate[0])
            np.testing.assert_array_equal(original[1], alternate[1])

    def test_model_cannot_silently_mix_label_modes(self):
        tag = (('摇滚乐',), (), (), (), ('2000s',))
        tags = {'x': tag, 'q': tag}
        m = net.train(self.history, self.day, tags)
        self.assertEqual(m, net.train(self.history, self.day, {'q': tag}))
        net.predict(self.history, self.day, m, tags=tags)
        for other in (None, {}, {'p': tag}):
            with self.assertRaises(ValueError):
                net.predict(self.history, self.day, m, tags=other)

    def test_cooccurrence_is_from_older_shows_and_excludes_self(self):
        history = [show('2020-01-01', 'a', 'ab'), show('2020-01-02', 'b', 'cd'),
                   show('2020-01-03', 'c', 'd'), show('2020-01-04', 'd', 'a')]
        h = base.History(history, 'sakuna', 3)
        x = net.features(h, 'sakuna')
        co = dict(zip(h.songs, x[:, net.SIGNALS.index('co_occurrence')]))
        self.assertEqual(co['a'], 0)
        self.assertGreater(co['b'], 0)
        self.assertEqual(co['c'], 0)

    def test_cold_start_bounded_adjustments_and_invalid_parameters(self):
        for rows in (self.history[:1], self.history):
            model = net.train(rows, self.end)
            result = net.predict(rows, self.end, model)
            self.assertAlmostEqual(sum(x['score'] for x in result['top10']), 1000, places=4)
            for row in result['top10']:
                self.assertLessEqual(abs(row['neural_log_adjustment']), net.CAP * net.STRENGTH)
            for corrupt in ([float('nan')] * net.HIDDEN, [0]):
                broken = json.loads(json.dumps(model))
                broken['network']['v'] = corrupt
                with self.assertRaises(ValueError):
                    net.predict(rows, self.end, broken)

    def test_grouped_softmax_derivatives_match_finite_differences(self):
        params = net.fit_network([], 2)
        params['v'] = np.linspace(-0.1, 0.1, net.HIDDEN)
        x = np.array([[0., 1.], [1., 0.], [0.2, 0.4], [0.5, 0.7], [0.1, 0.3]])
        args = (x, np.log([0.2, 0.8, 0.1, 0.2, 0.7]),
                np.array([1., 0., 0.5, 0.5, 0.]), np.array([0, 2]))
        loss, grad = net.loss_grad(params, *args)
        self.assertTrue(math.isfinite(loss))
        for key, arr in params.items():
            for index in np.ndindex(arr.shape):
                old = arr[index]
                arr[index] = old + 1e-5
                plus = net.loss_grad(params, *args)[0]
                arr[index] = old - 1e-5
                minus = net.loss_grad(params, *args)[0]
                arr[index] = old
                self.assertAlmostEqual(grad[key][index], (plus - minus) / 2e-5, places=6)
