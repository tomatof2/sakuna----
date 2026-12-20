import json
import unittest

from runs.predict import DATA, EXPERTS, History, Show, backtest, fit, load_shows, predict, train


def show(day, sid, songs, period='sakuna', themes=()):
    return Show(day, sid, period, {s: (s, 'artist_' + s) for s in songs}, frozenset(themes))


class PredictionTests(unittest.TestCase):
    def setUp(self):
        self.shows = [
            show('2024-01-01', 'a', ['p', 'q'], 'aqua', ['怀旧']),
            show('2024-01-02', 'b', ['p', 'r'], 'aqua'),
            show('2025-02-01', 'c', ['q', 'x'], themes=['怀旧']),
            show('2025-02-01', 'd', ['x', 'y']),
            show('2025-02-02', 'e', ['x', 'p']),
        ]
        self.day = '2025-02-01'
        self.end = '2025-02-03'

    def test_fit_learns_from_observed_choices(self):
        prior = fit([])
        self.assertEqual(prior, [1 / len(EXPERTS)] * len(EXPERTS))
        weights = fit([[(0.1, 0.8, 0.2, 0.1)]] * 6)
        self.assertAlmostEqual(sum(weights), 1)
        self.assertGreater(weights[1], 0.25)
        self.assertTrue(all(w > 0 for w in weights))

    def test_no_same_day_or_future_history_in_training_or_prediction(self):
        past = self.shows[:2]
        model = train(self.shows, self.day)
        self.assertEqual(model, train(past, self.day))
        forecast = predict(self.shows, self.day, model)
        self.assertEqual(forecast, predict(past, self.day, model))
        self.assertEqual({s['song_id'] for s in forecast['top10']}, {'p', 'q', 'r'})
        report = backtest(list(reversed(self.shows)), self.end)
        self.assertEqual([s['candidate_count'] for s in report['shows']], [3, 3, 5])
        self.assertEqual([s['covered'] for s in report['shows']], [1, 0, 2])
        self.assertEqual(train(self.shows, self.end)['training_choices'], 4)

    def test_blind_list_independent_of_target_title_and_song_list(self):
        row = backtest(self.shows, self.end)['shows'][0]
        changed = self.shows[:2] + [show(self.day, 'c', ['new'], themes=['生日'])]
        other = backtest(changed, self.end)['shows'][0]
        self.assertEqual(row['predicted_ids'], other['predicted_ids'])
        self.assertEqual(other['covered'], 0)
        self.assertEqual(other['hits'], 0)

    def test_theme_uses_only_matching_past_shows_once(self):
        history = [show('2025-01-01', 's', ['z'], themes=['动漫歌曲', '怀旧']),
                   show('2025-01-02', 't', ['a'])]
        model = train(history, self.day)
        blind = predict(history, self.day, model)
        no_match = predict(history, self.day, model, {'生日'})
        themed = predict(history, self.day, model, {'动漫歌曲', '怀旧'})
        self.assertEqual(blind['top10'], no_match['top10'])
        self.assertEqual(themed['matching_history'], 1)
        self.assertEqual(themed['top10'][0]['song_id'], 'z')
        self.assertEqual(blind['top10'][0]['song_id'], 'a')
        self.assertAlmostEqual(sum(s['score'] for s in themed['top10']), 1000, places=4)

    def test_model_round_trip_and_mismatch(self):
        model = train(self.shows, self.end)
        self.assertEqual(predict(self.shows, self.end, model),
                         predict(self.shows, self.end, json.loads(json.dumps(model))))
        with self.assertRaises(ValueError):
            predict(self.shows, self.day, model)
        with self.assertRaises(ValueError):
            predict(self.shows[:-1], self.end, model)
        with self.assertRaises(ValueError):
            predict(self.shows, self.end, dict(model, weights=dict.fromkeys(EXPERTS, -1)))

    def test_all_component_distributions_are_normalized(self):
        for prefix in (self.shows[:2], self.shows):
            history = History(prefix, 'sakuna')
            for column in zip(*history.vectors.values()):
                self.assertAlmostEqual(sum(column), 1.0)

    def test_snapshot_predictions_match_walk_forward_and_baseline(self):
        day = '2026-11-03'
        shows = load_shows(DATA, day)
        report = backtest(shows, day)
        for row in report['shows']:
            cutoff = row['date']
            prior = [s for s in shows if s.day < cutoff]
            actual = next(s for s in shows if s.stream_id == row['stream_id'])
            model = train(prior, cutoff)
            got = predict(prior, cutoff, model)
            self.assertEqual(row['predicted_ids'], [r['song_id'] for r in got['top10']])
            # Recompute the comparator independently of the ranking implementation.
            dates = {}
            for s in prior:
                for song in s.songs:
                    dates.setdefault(song, []).append(s.day)
            ids = sorted(dates)
            ids.sort(key=lambda s: (len(dates[s]), max(dates[s])), reverse=True)
            self.assertEqual(row['baseline_hits'], len(set(ids[:10]) & actual.songs.keys()))
            self.assertEqual(row['covered'], len(dates.keys() & actual.songs.keys()))
