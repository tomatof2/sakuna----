"""Build a dated karaoke panel from two local MediColle assets, without executing JS."""
import argparse
import csv
import json
import re
from collections import defaultdict
from datetime import date, datetime
from pathlib import Path
from zoneinfo import ZoneInfo

if __package__:
    from .tag_metadata import THEME_RULES, classify
else:
    from tag_metadata import THEME_RULES, classify


DATA = Path(__file__).resolve().parents[1] / 'data_processed'
PERIODS = {'minato-aqua': 'aqua', 'yuuki-sakuna': 'sakuna'}
SHANGHAI = ZoneInfo('Asia/Shanghai')


def read_array(text, pattern):
    match = re.search(pattern + r'\s*(?=\[)', text)
    if not match:
        raise ValueError(f'Expected a JSON array after {pattern}')
    return json.JSONDecoder().raw_decode(text, match.end())[0]


def read_headers(path, before):
    text = path.read_text(encoding='utf-8-sig')
    headers = {}
    for v in read_array(text, r'\bvideos\s*:'):
        if not v.get('startedAt'):
            continue
        start = datetime.fromisoformat(v['startedAt'].replace('Z', '+00:00'))
        if start.tzinfo is None:
            continue
        day = start.astimezone(SHANGHAI).date().isoformat()
        if day >= before or v.get('videoType') != '歌枠':
            continue
        video = v['videoId']
        if not re.fullmatch(r'[A-Za-z0-9_-]{11}', video) or video in headers:
            raise ValueError('Invalid or duplicate karaoke video ID')
        headers[video] = (day, v)
    return headers


def known_conflicts(path, before):
    with path.open(encoding='utf-8-sig', newline='') as f:
        return {(r['stream_id'], r['song_id']) for r in csv.DictReader(f)
                if r['date'] < before and r['period'] in PERIODS.values()
                and r['date_conflict'].lower() == 'true'}


def write_csv(path, columns, rows):
    with path.open('w', encoding='utf-8', newline='') as f:
        writer = csv.writer(f, lineterminator='\n')
        writer.writerow(columns)
        writer.writerows(rows)


def build_panel(master, video, before, output_dir=DATA, conflicts=DATA / 'song_occurrences.csv'):
    if date.fromisoformat(before).isoformat() != before:
        raise ValueError('--before must be YYYY-MM-DD')
    headers = read_headers(video, before)
    excluded = known_conflicts(conflicts, before)
    text = master.read_text(encoding='utf-8-sig')

    def table(name):
        return read_array(text, r'\bwindow\.MediColle' + name + r'\s*=')

    owners = {c['memberId']: PERIODS[c['slug']] for c in table('Creators')
              if c.get('slug') in PERIODS}
    if len(owners) != 2 or set(owners.values()) != set(PERIODS.values()):
        raise ValueError('Expected one creator for each target period')

    # Hold out the entire video from peers, including collaborations and
    # non-karaoke credits. Apply this before filtering individual song rows.
    own_videos = {vid for vid, (_, v) in headers.items() if v.get('creatorId') in owners}
    own_videos.update(v['videoId'] for v in table('Videos')
                      if v.get('videoId') in headers and v.get('creatorId') in owners)
    sets = defaultdict(set)
    for p in table('Performances'):
        vid = p['videoId']
        if vid not in headers:
            continue
        creator = p['creatorId']
        if creator in owners:
            own_videos.add(vid)
        if p.get('videoType') != '歌枠' or not re.fullmatch(r'member_\d+', creator):
            continue
        song = 'mc_' + p['songId']
        if creator in owners and ('youtube_' + vid, song) in excluded:
            continue
        sets[creator, vid].add(song)

    rows, used = [], set()
    for (creator, vid), songs in sets.items():
        period = owners.get(creator, 'peer')
        if period == 'peer' and (vid in own_videos or len(songs) < 3):
            continue
        day, header = headers[vid]
        title = header.get('originalTitle') or ''
        if period != 'peer' and not title:
            continue
        themes = '|'.join(sorted(set(classify(title, THEME_RULES))))
        rows.append((day, creator, vid, period, themes, '|'.join(sorted(songs))))
        used.update(songs)

    catalog = [('mc_' + s['id'], s['title'], s.get('originalArtist') or '')
               for s in table('Songs') if 'mc_' + s['id'] in used]
    if len(catalog) != len(used) or {s[0] for s in catalog} != used:
        raise ValueError('Missing or duplicate panel song IDs in master data')
    output_dir.mkdir(parents=True, exist_ok=True)
    write_csv(output_dir / 'panel.csv', ['day', 'creator', 'video', 'period', 'themes', 'songs'],
              sorted(rows))
    write_csv(output_dir / 'panel_songs.csv', ['song_id', 'song_title', 'artist'], sorted(catalog))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--master', required=True, type=Path, help='Local master-data.js')
    parser.add_argument('--video', required=True, type=Path, help='Local video-data.js')
    parser.add_argument('--before', required=True, help='Exclusive date in Asia/Shanghai (YYYY-MM-DD)')
    parser.add_argument('--output-dir', type=Path, default=DATA)
    parser.add_argument('--conflicts', type=Path, default=DATA / 'song_occurrences.csv')
    args = parser.parse_args()
    build_panel(args.master, args.video, args.before, args.output_dir, args.conflicts)
