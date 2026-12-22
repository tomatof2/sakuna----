"""Positive-only, chronological mixture ranker for the next Sakuna karaoke stream."""
import argparse
import csv
import hashlib
import json
import math
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import date
from itertools import groupby
from pathlib import Path

DATA = Path(__file__).resolve().parents[1] / 'data_processed'
VERSION = 'sakuna-mixture-v1'
SHORT_VERSION = 'sakuna-mixture-em3'
EXPERTS = ('frequency', 'period', 'recent_10', 'artist')
K = 10
THEME_PRIOR = 2.0


@dataclass(frozen=True)
class Show:
    day: str
    stream_id: str
    period: str
    songs: dict  # ID -> (title, original artist) as observed at that show
    themes: frozenset


def iso_day(value):
    if date.fromisoformat(value).isoformat() != value:
        raise ValueError('日期格式应为 YYYY-MM-DD')
    return value


def load_shows(folder, cutoff):
    """Ignore future rows and precomputed feature columns, including all-time totals."""
    grouped = {}
    with (folder / 'historical_features.csv').open(encoding='utf-8-sig', newline='') as f:
        for r in csv.DictReader(f):
            if iso_day(r['date']) >= cutoff:
                continue
            sid, song = r['stream_id'], r['song_id']
            if r['strict_history_eligible'].lower() != 'true' or r['period'] not in ('aqua', 'sakuna'):
                raise ValueError(f'严格历史表中存在异常记录 {sid}')
            key = (r['date'], r['period'])
            old_key, songs = grouped.setdefault(sid, (key, {}))
            if old_key != key or song in songs or not song:
                raise ValueError(f'同场记录重复或不一致 {sid} {song}')
            songs[song] = (r['song_title'], r['artist'])
    with (folder / 'stream_tags.csv').open(encoding='utf-8-sig', newline='') as f:
        themes = {r['stream_id']: frozenset(r['stream_theme_tags'].split('|')) - {'', '未标明主题'}
                  for r in csv.DictReader(f) if r['stream_id'] in grouped}
    shows = [Show(day, sid, period, songs, themes[sid])
             for sid, ((day, period), songs) in grouped.items()]
    return sorted(shows, key=lambda s: (s.day, s.stream_id))


class History:
    """A candidate exists only after its first qualifying show."""

    def __init__(self, past, period, recent_n=10):
        self.past = past
        self.recent_n = recent_n
        self.names, self.last = {}, {}
        self.counts = {'aqua': Counter(), 'sakuna': Counter()}
        for show in past:
            self.names.update(show.songs)
            for song in show.songs:
                self.last[song] = show.day
                self.counts[show.period][song] += 1
        self.total = self.counts['aqua'] + self.counts['sakuna']
        self.songs = sorted(self.total)
        self.recent = Counter(song for show in past[-recent_n:] for song in show.songs)
        # Split the artist's accumulated mass evenly over their known songs.
        # A missing artist gets a separate bucket, never a shared "unknown" superstar.
        artists = {song: self.names[song][1] or song for song in self.songs}
        artist_total, artist_size = Counter(), Counter(artists.values())
        for song, artist in artists.items():
            artist_total[artist] += self.total[song]
        artist = {s: artist_total[a] / artist_size[a] for s, a in artists.items()}
        sources = (self.total, self.counts[period] or self.total, self.recent, artist)
        sizes = [sum(source.values()) for source in sources]
        self.vectors = {s: tuple(source.get(s, 0) / n for source, n in zip(sources, sizes))
                        for s in self.songs}

    def sort(self, scores):
        return sorted(self.songs, key=lambda s: (
            -scores[s], -self.total[s], -date.fromisoformat(self.last[s]).toordinal(), s
        ))[:K]

    def rank(self, weights, themes=frozenset()):
        scores = {s: sum(w * p for w, p in zip(weights, vec)) for s, vec in self.vectors.items()}
        return self.rank_scores(scores, themes)

    def rank_scores(self, scores, themes=frozenset()):
        """Pool a blind distribution with past shows matching an explicitly supplied theme."""
        scores = dict(scores)
        matching = [show for show in self.past if themes & show.themes]
        support = Counter()
        if matching:
            mass = Counter()
            for show in matching:
                for s in show.songs:
                    mass[s] += 1 / len(show.songs)
                    support[s] += 1
            for s in scores:
                scores[s] = (THEME_PRIOR * scores[s] + mass[s]) / (THEME_PRIOR + len(matching))
        top = []
        for s in self.sort(scores):
            title, artist = self.names[s]
            reason = (f"Aqua {self.counts['aqua'][s]} 场，Sakuna {self.counts['sakuna'][s]} 场，"
                      f"最近 {self.recent_n} 场出现 {self.recent[s]} 次")
            if matching:
                reason += f'，同主题 {support[s]}/{len(matching)} 场'
            top.append(dict(song_id=s, song_title=title, artist=artist,
                            score=round(1000 * scores[s], 6), reason=reason))
        return top, len(matching)


def fit(examples):
    """EM on observed repeat choices, giving each contributing show unit weight."""
    size = len(EXPERTS)
    weights = [1 / size] * size
    for _ in range(100):
        counts = [1.0] * size  # symmetric Dirichlet(2) MAP, even with little history
        for choices in examples:
            for vector in choices:
                mass = [w * p for w, p in zip(weights, vector)]
                denominator = sum(mass) * len(choices)
                for i, value in enumerate(mass):
                    counts[i] += value / denominator
        updated = [v / (size + len(examples)) for v in counts]
        converged = max(abs(w - v) for w, v in zip(weights, updated)) < 1e-9
        weights = updated
        if converged:
            break
    return weights


def replay(shows, evaluate=False, recent_n=10):
    """Hold out a whole date, generate predictions, then add that date to training."""
    past, examples, results = [], [], []
    for _, batch in groupby(shows, key=lambda s: s.day):
        today = list(batch)
        pending = []
        for show in today:
            h = History(past, show.period, recent_n)
            repeated = sorted(show.songs.keys() & h.total.keys())
            if evaluate and show.period == 'sakuna':
                weights = fit(examples)
                blind, _ = h.rank(weights)
                # This isolated scenario is conditional on a preannounced title.
                themed, matched = h.rank(weights, show.themes)
                results.append(evaluate_show(show, h, repeated, blind, themed, matched))
            if repeated:
                pending.append([h.vectors[s] for s in repeated])
        examples.extend(pending)
        past.extend(today)
    return examples, results


def evaluate_show(show, history, repeated, blind, themed, matched):
    actual = set(show.songs)
    baseline = history.sort(history.total)
    picks = [row['song_id'] for row in blind]
    conditional = [row['song_id'] for row in themed]
    return dict(
        date=show.day, stream_id=show.stream_id, actual_count=len(actual),
        candidate_count=len(history.songs), covered=len(repeated),
        hits=len(actual.intersection(picks)), baseline_hits=len(actual.intersection(baseline)),
        themes=sorted(show.themes), matching_history=matched,
        conditional_hits=len(actual.intersection(conditional)),
        predicted_ids=picks, hit_titles=[show.songs[s][0] for s in picks if s in actual],
    )


def before(shows, as_of):
    """Apply the same boundary for library callers supplying their own shows."""
    cutoff = iso_day(as_of)
    return sorted((s for s in shows if s.day < cutoff), key=lambda s: (s.day, s.stream_id))


def summarize(rows, as_of, version):
    if not rows:
        raise ValueError('截止日前没有可评估的 Sakuna 歌回')
    total = sum(row['actual_count'] for row in rows)
    covered = sum(row['covered'] for row in rows)
    metrics = {}
    for name, key in [('model', 'hits'), ('frequency', 'baseline_hits'),
                      ('if_theme_known', 'conditional_hits')]:
        hits = sum(row[key] for row in rows)
        metrics[name] = dict(hits=hits, hits_per_show=round(hits / len(rows), 4),
                             observed_recall=round(hits / total, 6))
    return dict(version=version, as_of=as_of, show_count=len(rows), observed=total,
                covered=covered, candidate_coverage=round(covered / total, 6),
                tagged_shows=sum(bool(r['themes']) for r in rows), metrics=metrics, shows=rows)


def mixture_spec(recent_n):
    if recent_n == 10:
        return VERSION, EXPERTS
    if recent_n == 3:
        return SHORT_VERSION, ('frequency', 'period', 'recent_3', 'artist')
    raise ValueError('近期窗口须为 3 或 10')


def backtest(shows, as_of, recent_n=10):
    version, _ = mixture_spec(recent_n)
    _, rows = replay(before(shows, as_of), evaluate=True, recent_n=recent_n)
    return summarize(rows, as_of, version)


def fingerprint(shows):
    rows = [(s.day, s.stream_id, s.period, sorted(s.songs.items()), sorted(s.themes)) for s in shows]
    return hashlib.sha256(json.dumps(rows, ensure_ascii=False).encode('utf-8')).hexdigest()


def train(shows, as_of, recent_n=10):
    shows = before(shows, as_of)
    version, experts = mixture_spec(recent_n)
    examples, _ = replay(shows, recent_n=recent_n)
    return dict(version=version, as_of=as_of, history_sha256=fingerprint(shows),
                history_shows=len(shows), training_shows=len(examples),
                training_choices=sum(map(len, examples)), weights=dict(zip(experts, fit(examples))))


def predict(shows, as_of, model, themes=frozenset(), recent_n=10):
    shows = before(shows, as_of)
    version, experts = mixture_spec(recent_n)
    if (model['version'] != version or model['as_of'] != as_of or
            model['history_sha256'] != fingerprint(shows)):
        raise ValueError('模型版本、日期或历史快照不匹配，请重新训练')
    weights = [model['weights'][name] for name in experts]
    if not all(math.isfinite(w) and w >= 0 for w in weights) or not math.isclose(sum(weights), 1):
        raise ValueError('模型权重无效')
    h = History(shows, 'sakuna', recent_n)
    if not h.songs:
        raise ValueError('截止日前没有可用的候选歌曲')
    top, matched = h.rank(weights, themes)
    return dict(version=version, as_of=as_of, latest_show=shows[-1].day,
                candidate_count=len(h.songs), themes=sorted(themes),
                matching_history=matched, weights=model['weights'], top10=top)


def main():
    parser = argparse.ArgumentParser(description='预测下一场 Sakuna 歌回，日期按上海时区计算')
    parser.add_argument('command', choices=['train', 'predict', 'backtest'])
    parser.add_argument('--variant', choices=('v1', 'em3', 'v2'), default='v1',
                        help='原版 EM、最近三场 EM 或三场 EM 加轻量神经网络')
    parser.add_argument('--catalog-tags', action='store_true',
                        help='V2 实验选项，使用现有曲库标签，不能还原历史标签可用时间')
    parser.add_argument('--as-of', required=True, help='YYYY-MM-DD，仅用此前已记录的歌回')
    parser.add_argument('--theme', action='append', default=[], help='预测时已知的主题，可重复')
    parser.add_argument('--model', type=Path, help='预测时读取同一快照下训练的 JSON')
    parser.add_argument('--output', type=Path, help='另存 UTF-8 JSON')
    parser.add_argument('--data-dir', type=Path, default=DATA)
    args = parser.parse_args()
    if args.catalog_tags and args.variant != 'v2':
        parser.error('--catalog-tags 仅适用于 --variant v2')
    if args.command != 'predict' and (args.theme or args.model):
        parser.error('--theme 和 --model 仅适用于 predict')
    if args.model and args.output and args.model.resolve() == args.output.resolve():
        parser.error('输出文件不能覆盖输入模型')
    try:
        day = iso_day(args.as_of)
        shows = load_shows(args.data_dir, day)
        if not shows:
            raise ValueError('截止日前没有可用的歌回记录')
        themes = frozenset(t.strip() for t in args.theme if t.strip())
        saved = json.loads(args.model.read_text(encoding='utf-8-sig')) if args.model else None
        if args.model and not isinstance(saved, dict):
            raise ValueError('模型文件必须是 JSON 对象')
        if args.variant == 'v2':
            if __package__:
                from . import hybrid
            else:
                import hybrid
            tags = hybrid.load_tags(args.data_dir) if args.catalog_tags else None
            if args.command == 'backtest':
                result = hybrid.backtest(shows, day, tags)
            else:
                model = saved if args.model else hybrid.train(shows, day, tags)
                result = hybrid.predict(shows, day, model, themes, tags) if args.command == 'predict' else model
        else:
            window = 3 if args.variant == 'em3' else 10
            if args.command == 'backtest':
                result = backtest(shows, day, window)
            else:
                model = saved if args.model else train(shows, day, window)
                result = predict(shows, day, model, themes, window) if args.command == 'predict' else model
        content = json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False)
        if args.output:
            args.output.parent.mkdir(exist_ok=True, parents=True)
            args.output.write_bytes((content + '\n').encode('utf-8'))
        print(content)
    except (OSError, ValueError, TypeError, KeyError, ImportError) as error:
        parser.error(str(error))


if __name__ == '__main__':
    sys.stdout.reconfigure(encoding='utf-8')
    main()
