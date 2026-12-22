"""Cross-performer listwise ranking. Freeze the network before Sakuna's first show."""
import argparse
import csv
import hashlib
import json
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import date
from itertools import groupby
from pathlib import Path

import numpy as np

if __package__:
    from . import hybrid, predict as base
else:
    import hybrid
    import predict as base

VERSION = 'sakuna-transfer-v3'
FREEZE = '2024-11-11'
HIDDEN = 32
EPOCHS = 12
BATCH = 48
BLEND = 1.0
FEATURES = ('count', 'rate', 'gap_shows', 'last', 'last3', 'last10', 'last30',
            'gap_days', 'age', 'decay60', 'decay365', 'annual', 'holiday',
            'short_show', 'experience', 'break', 'popularity', 'reach',
            'month', 'quarter', 'year', 'trend', 'annual_lift', 'holiday_lift')


@dataclass(frozen=True)
class Event:
    day: str
    creator: str
    video: str
    period: str
    themes: frozenset
    songs: frozenset


def load(folder, as_of):
    events, seen, owners, peers = [], set(), set(), set()
    with (folder / 'panel.csv').open(encoding='utf-8-sig', newline='') as f:
        for r in csv.DictReader(f):
            day = base.iso_day(r['day'])
            if day >= as_of:
                continue
            key = r['creator'], r['video']
            songs = r['songs'].split('|')
            if (key in seen or '' in songs or len(set(songs)) != len(songs)
                    or r['period'] not in ('peer', 'aqua', 'sakuna')):
                raise ValueError(f'数据重复或异常 {key}')
            seen.add(key)
            (peers if r['period'] == 'peer' else owners).add(r['video'])
            events.append(Event(day, *key, r['period'], frozenset(r['themes'].split('|')) - {''},
                                frozenset(songs)))
    if peers & owners:
        raise ValueError('本人歌回不能计入其他歌手')
    with (folder / 'panel_songs.csv').open(encoding='utf-8-sig', newline='') as f:
        catalog = {r['song_id']: (r['song_title'], r['artist']) for r in csv.DictReader(f)}
    if any(s not in catalog for e in events for s in e.songs):
        raise ValueError('曲库缺少歌曲')
    return events, catalog


def before(events, cutoff):
    cutoff = base.iso_day(cutoff)
    return sorted((e for e in events if e.day < cutoff), key=lambda e: (e.day, e.creator, e.video))


def ordinal(day):
    return date.fromisoformat(day).toordinal()


class Panel:
    """Lists contain only performances already observed. All columns are history-derived."""
    def __init__(self):
        self.dates = defaultdict(list)
        self.singers = defaultdict(set)
        self.people = defaultdict(list)

    def add(self, e):
        day = ordinal(e.day)
        self.people[e.creator].append(e)
        for s in e.songs:
            self.dates[s].append(day)
            self.singers[s].add(e.creator)

    def matrix(self, history, ids, day):
        now = ordinal(day)
        n = len(history)
        index = {s: i for i, s in enumerate(ids)}
        records = [(index[s], n-j, now-ordinal(e.day), 1/len(e.songs))
                   for j, e in enumerate(history) for s in sorted(e.songs)]
        ix, lag, age, size = np.array(records).T
        ix = ix.astype(int)
        def total(values):
            return np.bincount(ix, weights=values, minlength=len(ids))

        count = np.bincount(ix)
        last = np.zeros(len(ids), dtype=int)
        np.maximum.at(last, ix, np.arange(len(ix)))
        first = np.full(len(ids), len(ix), dtype=int)
        np.minimum.at(first, ix, np.arange(len(ix)))
        annual = abs((age + 182.625) % 365.25 - 182.625)
        # Shared statistics include the performer's own past appearances, both
        # during pretraining and at inference. No other performer's songs enter ids.
        lengths = [len(self.dates[s]) for s in ids]
        group = np.repeat(np.arange(len(ids)), lengths)
        ages = now - np.fromiter((t for s in ids for t in self.dates[s]), int)
        def shared(mask):
            return np.bincount(group, weights=mask, minlength=len(ids))

        phase = abs((ages + 182.625) % 365.25 - 182.625)
        pop = np.array(lengths)
        reach = np.array([len(self.singers[s]) for s in ids])
        month, quarter, year = (shared(ages <= k) for k in (30, 90, 365))
        log = np.log1p
        return np.column_stack((
            log(count), log(20 * count / n), log(lag[last]), lag[last] == 1,
            total(lag <= 3), log(total(lag <= 10)), log(total(lag <= 30)),
            log(age[last]), log(age[first]), log(total(np.exp2(-age/60))),
            log(total(np.exp2(-age/365))), total(annual <= 30)/(count+1),
            total(annual <= 8)/(count+1), log(10 * total(size) / count),
            np.full(len(ids), log(n)), np.full(len(ids), log(now-ordinal(history[-1].day))),
            log(pop), log(reach), log(month), log(quarter), log(year),
            log(4 * quarter) - log(year),
            log(6 * shared((phase <= 30) & (ages > 180))) - log(pop),
            log(20 * shared((phase <= 8) & (ages > 180))) - log(pop),
        ))


def samples(events):
    panel, examples = Panel(), []
    for day, batch in groupby(events, key=lambda e: e.day):
        today = list(batch)
        for e in today:
            past = panel.people[e.creator]
            if len(past) < 3:
                continue
            ids = sorted(set().union(*(p.songs for p in past)))
            mask = np.array([s in e.songs for s in ids])
            if mask.any() and len(ids) > base.K:
                x = panel.matrix(past, ids, day)
                examples.append((x, mask / mask.sum()))
        for e in today:
            panel.add(e)
    return examples


def forward(x, params):
    w, b, v = params
    hidden = np.tanh(np.einsum('ij,jk->ik', x, w) + b)
    return hidden, np.einsum('ij,j->i', hidden, v)


def gradient(x, y, lengths, params):
    """Equal weight per setlist, softmax over that day's entire personal repertoire."""
    hidden, scores = forward(x, params)
    offsets = np.cumsum(lengths) - lengths
    scores -= np.repeat(np.maximum.reduceat(scores, offsets), lengths)
    p = np.exp(scores)
    p /= np.repeat(np.add.reduceat(p, offsets), lengths)
    d = (p - y) / len(lengths)
    dh = d[:, None] * params[2] * (1 - hidden**2)
    return [np.einsum('ij,ik->jk', x, dh), dh.sum(axis=0), np.einsum('ij,i->j', hidden, d)]


def fit(examples, hidden):
    rng = np.random.default_rng(42)
    width = len(FEATURES)
    params = [rng.normal(0, 1/np.sqrt(width), (width, hidden)), np.zeros(hidden), np.zeros(hidden)]
    if not examples:
        return np.zeros(width), np.ones(width), params
    all_x = np.concatenate([x for x, _ in examples])
    mean, scale = all_x.mean(axis=0), np.maximum(all_x.std(axis=0), 0.15)
    train = [(np.clip((x-mean)/scale, -4, 4), y) for x, y in examples]
    m, v = [[np.zeros_like(p) for p in params] for _ in range(2)]
    step = 0
    for _ in range(EPOCHS):
        order = rng.permutation(len(train))
        for start in range(0, len(train), BATCH):
            xs, ys = zip(*(train[i] for i in order[start:start+BATCH]))
            grads = gradient(np.concatenate(xs), np.concatenate(ys), np.array(list(map(len, ys))), params)
            step += 1
            for i, g in enumerate(grads):
                g += 0.0005 * params[i]
                m[i] = 0.9*m[i] + 0.1*g
                v[i] = 0.999*v[i] + 0.001*g*g
                params[i] -= 0.008 * (m[i]/(1-0.9**step)) / (np.sqrt(v[i]/(1-0.999**step)) + 1e-8)
    return mean, scale, params


def training_set(events, as_of):
    # Use one fixed trunk for the entire Sakuna evaluation, including normalization.
    cutoff = min(as_of, FREEZE)
    return [e for e in before(events, cutoff) if e.period != 'sakuna']


def fingerprint(events):
    rows = [(e.day, e.creator, e.video, e.period, sorted(e.songs)) for e in events]
    return hashlib.sha256(json.dumps(rows).encode()).hexdigest()


def train(events, as_of, hidden=HIDDEN):
    if hidden not in (HIDDEN, 128):
        raise ValueError('隐藏层宽度须为 32 或 128')
    past = training_set(events, as_of)
    examples = samples(past)
    mean, scale, params = fit(examples, hidden)
    return dict(version=VERSION, before=min(as_of, FREEZE), history_sha256=fingerprint(past),
                training_events=len(past), training_lists=len(examples),
                training_candidates=sum(len(y) for _, y in examples),
                training_repeats=int(sum(np.count_nonzero(y) for _, y in examples)),
                features=list(FEATURES), hidden=hidden, mean=mean.tolist(), scale=scale.tolist(),
                network=[p.tolist() for p in params])


def unpack(model, events, as_of):
    if (model['version'] != VERSION or model['features'] != list(FEATURES)
            or model['before'] != min(as_of, FREEZE)
            or fingerprint(training_set(events, as_of)) != model['history_sha256']):
        raise ValueError('预训练历史或版本改变，请重新训练')
    width = len(FEATURES)
    hidden = model['hidden']
    arrays = [np.asarray(a, dtype=float) for a in [model['mean'], model['scale'], *model['network']]]
    if (hidden not in (HIDDEN, 128)
            or [a.shape for a in arrays] != [(width,), (width,), (width, hidden), (hidden,), (hidden,)]
            or np.any(arrays[1] <= 0) or not all(np.isfinite(a).all() for a in arrays)):
        raise ValueError('神经网络参数无效')
    return arrays[0], arrays[1], arrays[2:]


def as_show(e, catalog):
    return base.Show(e.day, 'youtube_' + e.video, e.period,
                     {s: catalog.get(s, (s, '')) for s in sorted(e.songs)}, e.themes)


def distributions(past, as_of, network, catalog):
    personal = [e for e in past if e.period != 'peer']
    if not personal:
        raise ValueError('截止日前没有本人歌回')
    shows = [as_show(e, catalog) for e in personal]
    h = base.History(shows, 'sakuna', recent_n=3)
    choices, _ = base.replay(shows, recent_n=3)
    weights = hybrid.em_weights([np.asarray(c) for c in choices])
    em = np.array([h.vectors[s] for s in h.songs]) @ weights
    panel = Panel()
    for e in past:
        panel.add(e)
    mean, scale, params = network
    x = panel.matrix(personal, h.songs, as_of)
    _, logits = forward(np.clip((x-mean)/scale, -4, 4), params)
    p = np.exp(logits - logits.max())
    p /= p.sum()
    return h, em, p


def scores(h, em, neural, blend):
    return dict(zip(h.songs, ((1-blend)*em + blend*neural).tolist()))


def themed_scores(past, h, blind, themes):
    """Smooth peer theme affinity towards independence, then pool own matching shows."""
    matching = [e for e in past if e.period == 'peer' and themes & e.themes]
    if not matching:
        return h.rank_scores(blind, themes)
    all_counts = Counter(s for e in past if e.period == 'peer' for s in e.songs)
    themed = Counter(s for e in matching for s in e.songs)
    rate = sum(themed.values()) / sum(all_counts.values())
    adjusted = {s: p * np.sqrt((themed[s] + 2) / (rate*all_counts[s] + 2))
                for s, p in blind.items()}
    mass = sum(adjusted.values())
    return h.rank_scores({s: float(p/mass) for s, p in adjusted.items()}, themes)


def predict(events, as_of, themes=frozenset(), catalog=None, model=None):
    past = before(events, as_of)
    model = model or train(past, as_of)
    network = unpack(model, past, as_of)
    h, em, neural = distributions(past, as_of, network, catalog or {})
    alpha = BLEND if model['training_lists'] else 0
    top, matched = themed_scores(past, h, scores(h, em, neural, alpha), themes)
    return dict(version=VERSION, as_of=as_of, latest_show=h.past[-1].day,
                candidate_count=len(h.songs), training_lists=model['training_lists'], hidden=model['hidden'],
                neural_weight=alpha, themes=sorted(themes), matching_history=matched, top10=top)


def backtest(events, as_of, catalog=None, model=None):
    events = before(events, as_of)
    catalog = catalog or {}
    targets = [e for e in events if e.period == 'sakuna']
    if not targets:
        raise ValueError('截止日前没有可评估的 Sakuna 歌回')
    cutoff = targets[0].day
    model = model or train(events, cutoff)
    network = unpack(model, events, cutoff)
    predictions = []
    for e in targets:
        past = before(events, e.day)
        h, em, neural = distributions(past, e.day, network, catalog)
        blind = scores(h, em, neural, BLEND if model['training_lists'] else 0)
        top, _ = h.rank_scores(blind)
        themed, matched = themed_scores(past, h, blind, e.themes)
        predictions.append((h, top, themed, matched, h.sort(scores(h, em, neural, 0)),
                            h.sort(scores(h, em, neural, 0.5))))
    rows = []
    for e, (h, top, themed, matched, em_ids, blend_ids) in zip(targets, predictions):
        row = base.evaluate_show(as_show(e, catalog), h, e.songs & h.total.keys(), top, themed, matched)
        row.update(video=e.video, em3_hits=len(e.songs.intersection(em_ids)),
                   blend_hits=len(e.songs.intersection(blend_ids)),
                   conditional_ids=[s['song_id'] for s in themed])
        rows.append(row)
    report = base.summarize(rows, as_of, VERSION)
    for name in ('em3', 'blend'):
        hits = sum(r[name + '_hits'] for r in rows)
        report['metrics'][name] = dict(hits=hits, hits_per_show=round(hits/len(rows), 4),
                                       observed_recall=round(hits/report['observed'], 6))
    report['slots'] = len(rows)*base.K
    report['hidden'] = model['hidden']
    for m in report['metrics'].values():
        m['precision_at_10'] = round(m['hits']/report['slots'], 6)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=('train', 'predict', 'backtest'))
    parser.add_argument('--as-of', required=True, type=base.iso_day)
    parser.add_argument('--data-dir', type=Path, default=base.DATA)
    parser.add_argument('--theme', action='append', default=[])
    parser.add_argument('--model', type=Path)
    parser.add_argument('--hidden', type=int, choices=(HIDDEN, 128), help='训练时选择隐藏层宽度')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    if args.hidden and args.command != 'train':
        parser.error('--hidden 仅适用于 train，预测和回测请使用 --model')
    if (args.theme and args.command != 'predict') or (args.model and args.command == 'train'):
        parser.error('仅预测支持主题，仅预测和回测支持复用预训练模型')
    if args.model and args.output and args.model.resolve() == args.output.resolve():
        parser.error('输出文件不能覆盖输入模型')
    try:
        events, catalog = load(args.data_dir, args.as_of)
        model = json.loads(args.model.read_text(encoding='utf-8-sig')) if args.model else None
        if args.command == 'train':
            result = train(events, args.as_of, args.hidden or HIDDEN)
        elif args.command == 'backtest':
            result = backtest(events, args.as_of, catalog, model)
        else:
            result = predict(events, args.as_of, frozenset(args.theme), catalog, model)
        content = json.dumps(result, ensure_ascii=False, allow_nan=False, indent=2)
        if args.output:
            args.output.parent.mkdir(exist_ok=True, parents=True)
            args.output.write_bytes((content + '\n').encode())
        else:
            print(content)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.error(str(exc))


if __name__ == '__main__':
    main()
