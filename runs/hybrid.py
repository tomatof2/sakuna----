"""CPU-only residual ranker. All feature rows describe a pre-show candidate pool."""
import csv
import hashlib
import json
import math
from collections import Counter, defaultdict
from datetime import date
from itertools import groupby

import numpy as np

if __package__:
    from . import predict as base
else:
    import predict as base


VERSION = 'sakuna-hybrid-v2'
NAMES = base.mixture_spec(3)[1]
HIDDEN = 8
STEPS = 24
SEED = 42
CAP = 0.7
# Selected on forward validation of Aqua shows only. Shrink the learned log
# correction at inference to avoid large jumps with a small number of shows.
STRENGTH = 0.125
L2 = 0.003
FIELDS = ('song_style_tags', 'song_category_tags', 'media_role_tags', 'work_titles', 'release_decade')
SIGNALS = ('frequency', 'within_period', 'recent_3', 'recent_10', 'last_show',
           'log_gap', 'time_decay', 'annual_proximity', 'artist_recent',
           'co_occurrence', 'theme_overlap')


def load_tags(folder):
    """Explicitly opt in to static content attributes. Never read membership lists as features."""
    tags = {}
    with (folder / 'song_tags.csv').open(encoding='utf-8-sig', newline='') as f:
        for row in csv.DictReader(f):
            sid = row['song_id']
            if sid in tags:
                raise ValueError(f'曲目标签重复 {sid}')
            tags[sid] = tuple(tuple(sorted(set(row[key].split('|')) - {'', '未知'}))
                              for key in FIELDS)
    return tags


def tag_digest(shows, tags):
    if tags is None:
        return None
    ids = sorted({s for show in shows for s in show.songs})
    data = [(s, tags.get(s)) for s in ids]
    return hashlib.sha256(json.dumps(data, ensure_ascii=False).encode()).hexdigest()


def tag_features(h, tags):
    """Compare the last three shows' tag frequencies to the longer-run profile."""
    n = len(h.past)
    out = np.zeros((len(h.songs), len(FIELDS)))
    for k in range(len(FIELDS)):
        pool = {s: tags[s][k] if s in tags else () for s in h.songs}
        long = Counter()
        short = Counter()
        for j, show in enumerate(h.past):
            # At most one vote per label per show.
            labels = {tag for song in show.songs for tag in pool[song]}
            long.update(labels)
            if j >= n - 3:
                short.update(labels)
        for i, s in enumerate(h.songs):
            out[i, k] = max((short[t] / min(3, n) - long[t] / n for t in pool[s]), default=0)
    return out


def features(h, period, tags=None):
    """Use the last observed date as the clock. The next air date need not be known."""
    if not h.songs:
        return np.empty((0, len(SIGNALS) + (len(FIELDS) if tags is not None else 0)))
    recent = h.past[-3:]
    context = {s for show in recent for s in show.songs}
    themes = {t for show in recent for t in show.themes}
    recent10 = Counter(s for show in h.past[-10:] for s in show.songs)
    artists = {s: h.names[s][1] or s for s in h.songs}
    by_artist = Counter(artists[s] for show in recent for s in show.songs)
    last = date.fromisoformat(h.past[-1].day)
    times, common, thematic = defaultdict(list), Counter(), Counter()
    for j, show in enumerate(h.past):
        age = (last - date.fromisoformat(show.day)).days
        overlap = len(context.intersection(show.songs))
        for s in show.songs:
            times[s].append(age)
            if j < len(h.past) - 3:
                # Mean historic co-occurrence with recent songs, excluding self-edges.
                common[s] += (overlap - int(s in context)) / max(1, len(show.songs) - 1)
                thematic[s] += int(bool(themes & show.themes))
    rows = []
    for s in h.songs:
        ages = times[s]
        n = len(ages)
        older = n - h.recent[s]
        rows.append([
            math.log1p(n) / 3, math.log1p(h.counts[period][s]) / 3,
            h.recent[s] / 3, math.log1p(recent10[s]) / 2, float(ages[-1] == 0),
            math.log1p(ages[-1]) / 8,
            sum(2 ** (-a / 120) for a in ages) / n,
            sum(math.cos(math.tau * a / 365.25) for a in ages) / (n + 2),
            math.log1p(by_artist[artists[s]] - h.recent[s]) / 2,
            common[s] / (older + 1), thematic[s] / (older + 1),
        ])
    x = np.asarray(rows)
    return np.column_stack((x, tag_features(h, tags))) if tags is not None else x


def em_weights(choices):
    """Vectorized equivalent of base.fit for the expanding, previous-only EM prior."""
    if not choices:
        return np.full(len(NAMES), 1 / len(NAMES))
    v = np.concatenate(choices)
    share = np.concatenate([np.full(len(c), 1 / len(c)) for c in choices])
    w = np.full(len(NAMES), 1 / len(NAMES))
    for _ in range(100):
        new = (1 + w * (v.T @ (share / (v @ w)))) / (len(NAMES) + len(choices))
        if np.max(np.abs(new - w)) < 1e-9:
            return new
        w = new
    return w


def forward(x, params):
    # These are tall, very narrow matrices. Avoid spawning a large BLAS pool.
    hidden = np.tanh(np.einsum('ij,jk->ik', x, params['w']) + params['b'])
    raw = np.einsum('ij,j->i', hidden, params['v'])
    return hidden, CAP * np.tanh(raw)


def loss_grad(params, x, log_prior, target, offsets):
    """One listwise loss per show. The targets sum to one within each list."""
    hidden, delta = forward(x, params)
    logits = log_prior + delta
    n = len(offsets)
    counts = np.diff(np.append(offsets, len(x)))
    centered = logits - np.repeat(np.maximum.reduceat(logits, offsets), counts)
    denom = np.repeat(np.add.reduceat(np.exp(centered), offsets), counts)
    log_probs = centered - np.log(denom)
    loss = -np.sum(target * log_probs) / n
    d = (np.exp(log_probs) - target) / n * CAP * (1 - (delta / CAP) ** 2)
    dh = d[:, None] * params['v'] * (1 - hidden ** 2)
    grad = {'w': np.einsum('ij,ik->jk', x, dh), 'b': dh.sum(axis=0),
            'v': np.einsum('ij,i->j', hidden, d)}
    for key, value in params.items():
        loss += 0.5 * L2 * np.sum(value ** 2)
        grad[key] += L2 * value
    return loss, grad


def fit_network(samples, width):
    """Small, fixed-budget, full-batch Adam fit. A cold start leaves EM unchanged."""
    rng = np.random.default_rng(SEED)
    params = {'w': rng.normal(0, 1 / math.sqrt(width), (width, HIDDEN)),
              'b': np.zeros(HIDDEN), 'v': np.zeros(HIDDEN)}
    if not samples:
        return params
    x, prior, y = (np.concatenate(col) for col in zip(*samples))
    offsets = np.cumsum([0] + [len(s[0]) for s in samples[:-1]])
    m = {key: np.zeros_like(val) for key, val in params.items()}
    v = {key: np.zeros_like(val) for key, val in params.items()}
    for t in range(1, STEPS + 1):
        _, grad = loss_grad(params, x, prior, y, offsets)
        for key, g in grad.items():
            m[key] = 0.9 * m[key] + 0.1 * g
            v[key] = 0.999 * v[key] + 0.001 * g ** 2
            params[key] -= 0.02 * (m[key] / (1 - 0.9 ** t)) / (
                np.sqrt(v[key] / (1 - 0.999 ** t)) + 1e-8)
    return params


def make_pool(past, period, weights, tags):
    h = base.History(past, period, recent_n=3)
    vectors = np.asarray([h.vectors[s] for s in h.songs]).reshape(-1, len(NAMES))
    return h, vectors, features(h, period, tags), np.log(vectors @ weights)


def ranking(h, x, prior, params, themes):
    _, delta = forward(x, params)
    delta = STRENGTH * delta
    corrected = np.exp(prior + delta)
    scores = dict(zip(h.songs, (corrected / corrected.sum()).tolist()))
    top, matched = h.rank_scores(scores, themes)
    changes = dict(zip(h.songs, delta.tolist()))
    for item in top:
        item['neural_log_adjustment'] = round(changes[item['song_id']], 6)
    return top, matched


def replay(shows, tags, evaluate=False):
    """Build causal training matrices once. Do not fit on any part of the held-out day."""
    past, choices, samples, results = [], [], [], []
    for _, batch in groupby(shows, key=lambda show: show.day):
        today = list(batch)
        weights = em_weights(choices)
        pools = {p: make_pool(past, p, weights, tags) for p in {s.period for s in today}}
        network = None
        if evaluate and 'sakuna' in pools:
            network = fit_network(samples, pools['sakuna'][2].shape[1])
        pending = []
        for show in today:
            h, vectors, x, prior = pools[show.period]
            mask = np.array([s in show.songs for s in h.songs], dtype=bool)
            if evaluate and show.period == 'sakuna':
                blind, _ = ranking(h, x, prior, network, frozenset())
                conditional, matched = ranking(h, x, prior, network, show.themes)
                repeated = h.total.keys() & show.songs.keys()
                results.append(base.evaluate_show(show, h, repeated, blind, conditional, matched))
            if mask.any():
                pending.append((vectors[mask], (x, prior, mask / mask.sum())))
        for observed, sample in pending:
            choices.append(observed)
            samples.append(sample)
        past.extend(today)
    return choices, samples, results


def train(shows, as_of, tags=None):
    shows = base.before(shows, as_of)
    choices, samples, _ = replay(shows, tags)
    names = SIGNALS + (FIELDS if tags is not None else ())
    params = fit_network(samples, len(names))
    return dict(version=VERSION, as_of=as_of, history_sha256=base.fingerprint(shows),
                catalog_sha256=tag_digest(shows, tags), catalog_tags=tags is not None,
                history_shows=len(shows), training_shows=len(samples),
                training_choices=sum(map(len, choices)), features=list(names),
                weights=dict(zip(NAMES, em_weights(choices).tolist())),
                residual_strength=STRENGTH, network={key: arr.tolist() for key, arr in params.items()})


def predict(shows, as_of, model, themes=frozenset(), tags=None):
    shows = base.before(shows, as_of)
    if not shows:
        raise ValueError('截止日前没有可用的歌回记录')
    names = SIGNALS + (FIELDS if tags is not None else ())
    if (model['version'] != VERSION or model['as_of'] != as_of or
            model['history_sha256'] != base.fingerprint(shows) or
            model['catalog_sha256'] != tag_digest(shows, tags) or
            model['features'] != list(names) or model['residual_strength'] != STRENGTH):
        raise ValueError('模型版本、截止日、标签选项或数据不匹配，请重新训练')
    weights = np.array([model['weights'][name] for name in NAMES], dtype=float)
    if (weights.shape != (len(NAMES),) or not np.all(weights > 0)
            or not math.isclose(float(weights.sum()), 1)):
        raise ValueError('模型权重无效')
    params = {}
    for key, shape in [('w', (len(names), HIDDEN)), ('b', (HIDDEN,)), ('v', (HIDDEN,))]:
        arr = np.asarray(model['network'][key], dtype=float)
        if arr.shape != shape or not np.isfinite(arr).all():
            raise ValueError('神经网络参数无效')
        params[key] = arr
    h, _, x, prior = make_pool(shows, 'sakuna', weights, tags)
    top, matched = ranking(h, x, prior, params, themes)
    return dict(version=VERSION, as_of=as_of, latest_show=shows[-1].day,
                catalog_tags=tags is not None, candidate_count=len(h.songs),
                themes=sorted(themes), matching_history=matched,
                weights=model['weights'], top10=top)


def backtest(shows, as_of, tags=None):
    _, _, results = replay(base.before(shows, as_of), tags, evaluate=True)
    report = base.summarize(results, as_of, VERSION)
    report['catalog_tags'] = tags is not None
    return report
