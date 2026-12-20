"""Build auditable, offline song tags and stream associations from a single snapshot."""
import csv
import json
import re
import unicodedata
from collections import defaultdict
from datetime import date
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
# Each match retains the exact source excerpt; stream themes never become song genres.
STYLE_RULES={
 '抒情/慢板':r'(?:抒情|慢板|バラード|ballad)',
 '摇滚':r'(?:摇滚|ロック曲|rock\s+(?:song|music))',
 '爵士':r'(?:爵士|ジャズ|jazz)',
 '电子':r'(?:电子音乐|电子舞曲|エレクトロ|electronic\s+(?:song|music)|\bEDM\b)',
 '说唱':r'(?:说唱|ラップ曲|hip[ -]?hop|rap\s+(?:song|music))',
 '民谣':r'(?:民谣|フォークソング|folk\s+(?:song|music))',
}
CATEGORY_RULES={
 'VOCALOID':r'(?:VOCALOID|ボーカロイド|ボカロ)',
 'UTAU':r'\bUTAU',
 '动画关联':r'(?:アニメ|动画|動畫|動漫|动漫|\banime\b)',
 '游戏关联':r'(?:ゲーム|游戏|遊戲|\bgame\b)',
 '影视关联':r'(?:ドラマ|电视剧|電視劇|电影|映画)',
}
MOOD_RULES={'励志':r'励志','治愈':r'(?:治愈|治癒)','悲伤':r'(?:悲伤|悲傷|哀しい|悲しい)'}
ROLE_RULES={
 'OP': r'(?<![A-Za-z])OP\d*(?![A-Za-z])|片[头頭]曲|オープニング',
 'ED': r'(?<![A-Za-z])ED\d*(?![A-Za-z])|片尾曲|エンディング',
 '插曲': r'插入曲|挿入歌|插曲', '主题曲': r'主[题題][歌曲]',
}
THEME_RULES={
 '抒情歌回':r'バラード|しっとり|抒情|ballad',
 '动漫歌曲':r'アニソン|アニメソング|动漫|动画歌曲|anime singing|anime songs?',
 'VOCALOID':r'VOCALOID|ボカロ|ボーカロイド',
 '怀旧':r'老人会|懐かし|懐\s*か\s*し|懐メロ|古の|怀旧',
 '生日':r'誕生日|おたんじょうび|birthday|生日',
 '周年纪念':r'周年|anniversary|アニバーサリー',
 '偶像歌曲':r'アイドルソング',
 '新年':r'新年|お正月|あけまして',
 '情人节':r'バレンタイン|ばれんたいん|valentine|情人节',
 '七夕':r'七夕|織姫',
 '圣诞节':r'クリスマス|christmas|圣诞',
 '耐久/目标挑战':r'耐久|目指|[0-9０-９]+曲歌',
 '点歌':r'リクエスト|request|点歌',
 '钢琴伴奏':r'ピアノ|piano',
 '吉他伴奏':r'ギター|guitar',
}

# Keep Wikidata labels and item URIs in tag_evidence even when folding spelling variants.
STYLE_NAMES = {
    '日本流行音樂': 'J-POP', '日本流行音乐': 'J-POP', '流行音樂': '流行音乐',
    '動畫歌曲': '动画歌曲', '電子舞曲': '电子舞曲', '搖滾樂': '摇滚乐',
    '日本搖滾樂': '日本摇滚乐', '流行搖滾': '流行摇滚', '混合搖滾': '混合摇滚',
    '朋克搖滾': '朋克摇滚', '搖滾舞曲': '摇滚舞曲', '另類搖滾': '另类摇滚',
    '靈魂樂': '灵魂乐', '饒舌': '说唱', '迴響貝斯': '回响贝斯', '瞪鞋搖滾': '瞪鞋摇滚',
}
QUOTED = re.compile(r'《([^》]+)》|「([^」]+)」|『([^』]+)』|【([^】]+)】')
MEDIA = {'动画', '游戏', '影视'}
UNKNOWN = '未知'


def classify(value, rules):
    return [label for label, pattern in rules.items() if re.search(pattern, value, re.I)]


def join(values):
    return '|'.join(sorted(set(values)))


def norm(value):
    value = unicodedata.normalize('NFKC', str(value)).casefold()
    return ' '.join(''.join(c for c in value if unicodedata.category(c) != 'Cf').split())


def genre_matches(title, artists, rows):
    """Match whole names or credited components, never an arbitrary substring."""
    names = set()
    for artist in artists:
        name = norm(artist)
        names.add(name)
        names.update(part.strip() for part in re.split(r'、|×|\bfeat\.?|[()]', name))
    names.discard('')
    return [b for b in rows if norm(b['label']['value']) == norm(title)
            and norm(b['artist_label']['value']) in names]


def load_media_tables(folder, catalog):
    works = {}
    by_song = defaultdict(list)
    releases = {}
    extra_tags = defaultdict(list)
    for name in ('work_media', 'song_media_overrides', 'release_overrides', 'song_tag_references'):
        with (folder / (name + '.csv')).open(encoding='utf-8-sig', newline='') as f:
            for row in csv.DictReader(f):
                url = row['source_url']
                if not url.startswith(('https://', 'http://')):
                    raise ValueError(f'Missing source in {name}: {row}')
                if name in ('work_media', 'song_media_overrides'):
                    if row['media_type'] not in MEDIA or not row['work_title'].strip():
                        raise ValueError(f'Invalid work mapping: {row}')
                if name == 'work_media':
                    key = norm(row['work_title'])
                    if key in works:
                        raise ValueError(f'Duplicate work: {key}')
                    works[key] = row
                    continue
                sid = row['song_id']
                if sid not in catalog or norm(row['song_title']) != norm(catalog[sid]):
                    raise ValueError(f'Check song ID/title in {name}: {row}')
                if name == 'song_tag_references':
                    if not (row['style'] or row['category']) or row in extra_tags[sid]:
                        raise ValueError(f'Invalid song tags: {row}')
                    extra_tags[sid].append(row)
                elif name == 'release_overrides':
                    if sid in releases or date.fromisoformat(row['release_date']).isoformat() != row['release_date']:
                        raise ValueError(f'Invalid release: {row}')
                    releases[sid] = row
                else:
                    if row['role'] not in {*ROLE_RULES, ''} or row in by_song[sid]:
                        raise ValueError(f'Invalid or duplicate song mapping: {row}')
                    by_song[sid].append(row)
    return works, by_song, releases, extra_tags


def work_keys(note):
    # Excel uses mixtures of Japanese/Chinese titles, with and without quotes.
    keys = {norm(m.group(0)[1:-1]) for m in QUOTED.finditer(note)}
    prefix = re.split('|'.join(ROLE_RULES.values()), note, maxsplit=1, flags=re.I)[0]
    for part in re.split(r'[/／、]', prefix):
        part = re.sub(r'\s*(第?[一二三四五\d]+[期季]|第?\d+話)\s*$', '', part.strip())
        if part:
            keys.add(norm(part))
    return keys


def note_tags(note, works):
    """Match work names exactly. Never derive a medium from words in a title."""
    matched = [works[k] for k in sorted(work_keys(note) & works.keys())]
    roles = classify(note, ROLE_RULES)
    # Quoted work names and album names can contain words like GAME or 映画.
    prose = QUOTED.sub(' ', note)
    categories = [x for x in classify(prose, CATEGORY_RULES) if not x.endswith('关联')]
    categories.extend(m['media_type'] + '关联' for m in matched)
    if not matched:
        # Only accept explicit medium descriptions, e.g. "TVアニメ「…」".
        medium = re.match(r'^\s*(?:TV\s*)?(アニメ|动画|動畫|动漫|ゲーム|游戏|ドラマ|电视剧|电影|映画)(?=\s|《|「|『|【)', note, re.I)
        if medium:
            categories.extend(classify(medium.group(1), CATEGORY_RULES))
    if roles:
        categories.append('作品主题/插曲')
    return dict(style=classify(prose, STYLE_RULES), category=sorted(set(categories)),
                mood=classify(prose, MOOD_RULES), media_role=roles), matched


def source_file(path):
    return json.loads(path.read_text(encoding='utf-8'))


def build_song(row, group, descriptions, info, creators, genre_index, tables):
    works, by_song, releases, extra_tags = tables
    sid = row.song_id
    explicit = by_song.get(sid, [])
    evidence = []
    styles, categories, moods, roles, titles = set(), set(), set(), set(), set()
    for obs in group[group.source == 'original_excel'].itertuples():
        excerpt = descriptions.get(obs.source_record_id, '')
        found, matched = note_tags(excerpt, works)
        styles.update(found['style'])
        moods.update(found['mood'])
        # A curated record can correct the original note. Retain the note for audit.
        if explicit:
            categories.update(c for c in found['category'] if not c.endswith('关联'))
            if any(ref['role'] for ref in explicit):
                categories.discard('作品主题/插曲')
            else:
                roles.update(found['media_role'])
        else:
            categories.update(found['category'])
            roles.update(found['media_role'])
            titles.update(m['work_title'] for m in matched)
        if any(found.values()):
            evidence.append(dict(source_record_id=obs.source_record_id, source_url=obs.source_url,
                                 excerpt=excerpt, tags=found, work_matches=matched))
    for ref in explicit:
        categories.add(ref['media_type'] + '关联')
        titles.add(ref['work_title'])
        if ref['role']:
            roles.add(ref['role'])
            categories.add('作品主题/插曲')
        evidence.append(dict(source='song_media_overrides', **ref))

    for ref in extra_tags.get(sid, []):
        styles.update(filter(None, ref['style'].split('|')))
        categories.update(filter(None, ref['category'].split('|')))
        evidence.append(dict(source='song_tag_references', **ref))

    matched = genre_matches(row.song_title, group.artist, genre_index.get(norm(row.song_title), []))
    if matched:
        assertions = []
        for b in matched:
            label = b['genreLabel']['value']
            style = STYLE_NAMES.get(label, label)
            styles.add(style)
            if not explicit and (b['genre']['value'].endswith('/Q608862') or style == '动画歌曲'):
                categories.add('动画关联')
            if style == 'VOCALOID流派':
                categories.add('VOCALOID')
            assertion = dict(item=b['item']['value'], genre=b['genre']['value'],
                             genre_label=label, artist_label=b['artist_label']['value'])
            if assertion not in assertions:
                assertions.append(assertion)
        evidence.append(dict(source='wikidata', match='title_and_credited_artist', assertions=assertions))
    if info.get('originalCreatorId') in creators or (
            not info.get('originalCreatorId') and info.get('originalArtist') in creators.values()):
        categories.add('本人原创曲')
        field = 'originalCreatorId' if info.get('originalCreatorId') else 'originalArtist'
        evidence.append(dict(source='medicolle_song_catalog', field=field, value=info[field]))

    raw_release = info.get('releaseDate', '')
    release = raw_release
    if sid in releases:
        release = releases[sid]['release_date']
        evidence.append(dict(source='release_overrides', **releases[sid]))
    year = date.fromisoformat(release).year if release else None
    if explicit:
        media_basis = 'song_reference'
    elif titles:
        media_basis = 'excel_work_mapping_unreviewed'
    elif any(t.endswith('关联') for t in categories):
        media_basis = 'source_rule_unreviewed'
    else:
        media_basis = 'unknown'
    return dict(
        song_id=sid, song_title=row.song_title, original_artist=row.artist,
        release_date=release, source_release_date=raw_release,
        release_year=str(year) if year else '', release_decade=f'{year // 10 * 10}s' if year else '',
        song_style_tags=join(styles) or UNKNOWN, song_category_tags=join(categories) or UNKNOWN,
        song_mood_tags=join(moods) or UNKNOWN, media_role_tags=join(roles) or UNKNOWN,
        work_titles=join(titles), media_basis=media_basis,
        style_status=('song_reference' if any(r['style'] for r in extra_tags.get(sid, [])) else
                      'wikidata_title_artist_match_unreviewed' if matched else
                      'source_text_rule_match_unreviewed' if styles else 'unknown_no_explicit_source'),
        song_identity=row.song_identity, tag_evidence=json.dumps(evidence, ensure_ascii=False, separators=(',', ':')),
    )


def build_streams(performances):
    records = []
    for sid, g in performances.groupby('stream_id', sort=True):
        titles = sorted(set(g.stream_title))
        evidence = [dict(title=t, tags=classify(t, THEME_RULES)) for t in titles]
        tags = join(tag for e in evidence for tag in e['tags'])
        records.append(dict(
            stream_id=sid, stream_dates=join(g.date),
            stream_titles=json.dumps(titles, ensure_ascii=False),
            stream_theme_tags=tags or '未标明主题', stream_type_tags=join(g.event_type),
            period_tags=join(g.period), theme_status='title_rule_match_unreviewed' if tags else 'unknown',
            stream_identity=join(g.stream_identity), theme_evidence=json.dumps(evidence, ensure_ascii=False),
        ))
    return pd.DataFrame(records)


def run(root=ROOT):
    out, raw = root / 'data_processed', root / 'data_raw'
    p = pd.read_csv(out / 'performances.csv', keep_default_na=False)
    catalog = pd.read_csv(out / 'song_catalog.csv', keep_default_na=False)
    tables = load_media_tables(raw, dict(zip(catalog.song_id, catalog.song_title)))
    notes = pd.read_excel(raw / 'akua 歌  2023.08.28.xlsx', dtype=str, sheet_name='汇总').fillna('')
    descriptions = {'excel_row_' + str(i+2): x for i, x in notes['简介 （说明）'].items()}
    snapshot = source_file(raw / 'medicolle_snapshot.json')
    source_songs = {'mc_' + s['id']: s for s in snapshot['songs']}
    creators = {c['memberId']: c['name'] for c in snapshot['creators']}
    genrepath = raw / 'wikidata_genres.json'
    batches = source_file(genrepath)['batches'] if genrepath.exists() else []
    genre_index = defaultdict(list)
    for batch in batches:
        for b in batch['bindings']:
            genre_index[norm(b['label']['value'])].append(b)

    groups = {sid: g for sid, g in p.groupby('song_id')}
    songs = pd.DataFrame([
        build_song(row, groups[row.song_id], descriptions, source_songs.get(row.song_id, {}),
                   creators, genre_index, tables)
        for row in catalog.itertuples()
    ])
    streams = build_streams(p)
    member = p.groupby(['stream_id', 'song_id'], sort=True).agg(
        source_record_ids=('source_record_id', join), source_tags=('source', join),
        mapping_review_required=('needs_identity_review', 'max'), date_values=('date', join)
    ).reset_index()
    member['date_conflict'] = member.date_values.str.contains('|', regex=False)
    columns = ['song_id', 'song_title', 'song_style_tags', 'song_category_tags', 'media_role_tags',
               'work_titles', 'media_basis', 'release_year', 'release_decade']
    member = member.merge(songs[columns], on='song_id', how='left', validate='many_to_one')
    member = member.merge(streams[['stream_id', 'stream_dates', 'stream_titles', 'stream_theme_tags']],
                          on='stream_id', validate='many_to_one')
    # The full list of appearances is for browsing only. Do not use as a prediction input.
    assoc = member.groupby('song_id').stream_id.apply(
        lambda x: json.dumps(sorted(set(x)), ensure_ascii=False)
    ).rename('appeared_in_stream_ids')
    songs = songs.merge(assoc, on='song_id', validate='one_to_one')
    for name, frame in [('song_tags', songs), ('stream_tags', streams), ('song_stream_memberships', member)]:
        frame.to_csv(out / (name + '.csv'), index=False, encoding='utf-8-sig', lineterminator='\n')

    report = dict(
        songs=len(songs), streams=len(streams), memberships=len(member),
        songs_with_explicit_style=int((songs.song_style_tags != UNKNOWN).sum()),
        songs_with_category=int((songs.song_category_tags != UNKNOWN).sum()),
        songs_with_known_work=int(songs.work_titles.ne('').sum()),
        songs_by_medium={k: int(songs.song_category_tags.str.contains(k + '关联').sum()) for k in sorted(MEDIA)},
        songs_by_media_basis={k: int(v) for k, v in songs.media_basis.value_counts().items()},
        songs_with_release_year=int(songs.release_year.ne('').sum()),
        release_overrides=len(tables[2]), streams_with_title_theme=int((streams.stream_theme_tags != '未标明主题').sum()),
        all_content_human_verified=False, style_not_inferred_from_stream_theme=True,
    )
    content = json.dumps(report, ensure_ascii=False, indent=2)
    (out / 'semantic_tag_report.json').write_text(content, encoding='utf-8')
    print(content)
    return songs, streams, member


if __name__ == '__main__':
    run()
