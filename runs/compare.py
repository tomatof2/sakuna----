"""Reproduce the Aqua-only scale check and compare CPU timings and rankings."""
import argparse
import json
import sys
from time import perf_counter

import numpy as np

if __package__:
    from . import hybrid, predict
else:
    import hybrid
    import predict


def aqua_check(shows):
    """Last 40 Aqua shows, four blocks with frozen networks and expanding EM priors."""
    aqua = [s for s in shows if s.period == 'aqua']
    if len(aqua) <= 40 or len({s.day for s in aqua}) != len(aqua):
        return None  # The reference experiment assumes distinct dates.
    _, samples, _ = hybrid.replay(aqua, None)
    contributing, seen = [], set()
    for i, show in enumerate(aqua):
        if seen.intersection(show.songs):
            contributing.append(i)
        seen.update(show.songs)
    if len(samples) != len(contributing):
        raise ValueError('训练列表与日期不匹配')
    hits = {str(k): 0 for k in (0, 0.125, 0.25, 0.5, 0.75, 1)}
    for start in range(len(aqua) - 40, len(aqua), 10):
        train_size = sum(i < start for i in contributing)
        params = hybrid.fit_network(samples[:train_size], len(hybrid.SIGNALS))
        for i, (x, prior, _) in zip(contributing, samples):
            if not start <= i < start + 10:
                continue
            h = predict.History(aqua[:i], 'aqua', 3)
            _, residual = hybrid.forward(x, params)
            for key in hits:
                scores = np.exp(prior + float(key) * residual)
                picks = h.sort(dict(zip(h.songs, scores)))
                hits[key] += len(set(picks).intersection(aqua[i].songs))
    return dict(show_count=40, first_day=aqua[-40].day, last_day=aqua[-1].day, hits_by_scale=hits)


def compare(shows, day, tags=None):
    variants = [('v1', predict, 10), ('em3', predict, 3), ('v2', hybrid, None)]
    if tags is not None:
        variants.append(('v2_static_tags', hybrid, tags))
    report = {}
    for name, module, config in variants:
        start = perf_counter()
        model = module.train(shows, day, config)
        trained = perf_counter()
        forecast = module.predict(shows, day, model, frozenset(), config)
        ranked = perf_counter()
        scores = module.backtest(shows, day, config)
        end = perf_counter()
        report[name] = dict(
            train_seconds=round(trained - start, 4), predict_seconds=round(ranked - trained, 4),
            backtest_seconds=round(end - ranked, 4),
            hits=scores['metrics']['model']['hits'],
            conditional_hits=scores['metrics']['if_theme_known']['hits'],
            top10=[s['song_title'] for s in forecast['top10']],
            per_show=[dict(day=s['date'], hits=s['hits'], conditional=s['conditional_hits'])
                      for s in scores['shows']],
        )
    return dict(as_of=day, history_shows=len(shows), sakuna_shows=scores['show_count'],
                observed=scores['observed'], covered=scores['covered'], variants=report)


if __name__ == '__main__':
    sys.stdout.reconfigure(encoding='utf-8')
    parser = argparse.ArgumentParser(description='在同一快照上计时和比较回测结果')
    parser.add_argument('--as-of', required=True, type=predict.iso_day)
    parser.add_argument('--catalog-tags', action='store_true', help='附加静态标签实验')
    parser.add_argument('--check-scale', action='store_true', help='复现 Aqua 历史验证')
    args = parser.parse_args()
    try:
        data = predict.load_shows(predict.DATA, args.as_of)
        metadata = hybrid.load_tags(predict.DATA) if args.catalog_tags else None
        result = compare(data, args.as_of, metadata)
        if args.check_scale:
            result['aqua_check'] = aqua_check(data)
        print(json.dumps(result, indent=2, ensure_ascii=False))
    except (OSError, KeyError, ValueError) as exc:
        parser.error(str(exc))
