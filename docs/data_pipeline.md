# 数据来源、清洗与特征

## 本次范围

- 原 Excel 汇总表 1,757 行全量保留，日期 2018-08-30 至 2021-09-10。
- 从 MediColle 页面实际引用的 master-data.js / video-data.js 自动提取两个选定 creatorId 的全部 1,049 条记录：湊あくあ 920 条、結城さくな 129 条，共 135 个视频；包括翻唱 MV、LIVE 等，不全是歌回。
- JSON 快照保留歌曲字典、视频元数据、原始来源 ID、采集日期、源资源 URL 与 SHA-256。采集脚本重新运行时会更新快照，若网站结构变化会报错，不执行网页 JavaScript。
- 先前从网页正文取得的 13 场记录由本次完整结构化快照替代，避免重复导入。此站自身覆盖不完整；不能据此宣布收齐全部歌回，也未逐段听音核实歌单。

## 输出

| 文件 | 用途 |
|---|---|
| performances.csv | 全部 2,806 条来源记录，保留缺失可选字段 |
| song_occurrences.csv | 按 stream_id + song_id 合并来源，2,460 条；保留所有来源记录 ID、日期冲突、严格历史资格 |
| historical_features.csv | 951 条符合严格规则的已观察到的歌曲出现记录，附过去信息特征；不是完整训练样本表 |
| next_candidates.csv | 截止日期之前已出现的候选歌曲、当时可用的曲目元数据及历史特征，未计算预测分数 |
| song_catalog.csv | 曲目字典，包含待确认的临时歌曲 ID |
| streams.csv | 场次及来源类型、完整性与临时身份字段 |
| review_flags.csv | 来源记录中的身份待确认、缺失字段或候选重复 |
| validation_report.json | 数量、冲突与验证边界 |

## 规则与质量标记

- NFKC、大小写和空格规范化仅用于匹配；song_title 保留原文。网站歌曲使用 `mc_song_*` ID，避免直接按译名合并。同名不同曲保留网站不同歌曲 ID。
- Excel 原曲名只有在网站目录中唯一，或同名候选中原唱精确匹配时才关联到网站 ID；否则使用原曲名+原唱的临时哈希 ID。所有 Excel 匹配仍保留 needs_identity_review，避免把自动关联视为内容确认。别名未做模糊强行合并。
- YouTube 存档链接可提取视频 ID；其他 Excel 行以日期+标题生成临时场次 ID，标记 date_title_provisional。没有直播链接的行也保留。
- 同一场同一首歌的多条记录合并为一次出现，适合“这场是否唱过”的目标；原始重唱记录留在 performances，合并后不表示演唱次数或顺序。
- 689 条 possible_duplicate 来源行包含跨来源相互印证，并非 689 条错误。11 个合并后的场次歌曲项出现来源日期不一致，标记 date_conflict 并排除在严格历史之外。
- 歌回类型：网站明确标注的 歌枠 为 karaoke；Excel 只能依据标题启发式标为 karaoke_candidate，其他类型保留 unknown/other。
- 严格特征只统计网站目录歌曲、网站标注歌回且日期无冲突的记录；临时身份、MV、LIVE、标题推测等不进入严格统计。complete_dataset 与 content_verified_against_audio 均为 false。
- completeness 均为 unknown。未记录不等于没唱，不能自动作为负样本。
- 日期转到 GMT+8：网站使用 startedAt，其次 actualStartAt，再其次 publishedAt；原表日期使用其 GMT+8 日期。来源本身的错误仍可能存在。

## 历史特征

每条样本只使用日期严格早于样本日期的记录；同一天的场次先后不作猜测。按场次去重计数，跨 aqua/sakuna 时期保留同一歌曲身份。

| 特征 | 含义 |
|---|---|
| hist_singing_streams | 过去可观察歌回中唱过该曲的场次数 |
| hist_total_observed_streams | 过去收录的可用歌回总场次 |
| hist_days_since_last / first | 距离上次/首次已记录演唱的天数；没有历史则留空 |
| hist_count_30d / 90d / 365d | 对应过去时间窗内出现的场次数 |
| hist_count_last_5 / 10_observed_streams | 最近收录的 5/10 场可用歌回中出现的场次数；不是现实中完整的最近场次 |
| hist_aqua_streams / hist_sakuna_streams | 两个时期各自的过去出现次数 |
| query_month / query_weekday | 计算日期的月份、星期，星期一为 0；下一场日期未知时只是截止日期特征 |

historical_features 只有正向出现记录。直接用它做二分类会缺少负例；训练前需由使用者决定完整歌单审核、候选集与标签构造，并按时间回测。禁止随机拆分导致未来信息泄漏。next_candidates 中含临时身份曲目。筛选有严格歌回历史的歌曲用 `hist_singing_streams > 0`。网站目录也收录了 MV 等内容，`source_catalog` 本身不能证明有过歌回记录。

### 曲目身份与日期

- `song_catalog.csv` 在整个快照中选用最佳有效记录。`next_candidates.csv` 先以 `date < as_of` 过滤有效记录，再按相同逻辑选用曲名、原唱和 `song_identity`。网站收录的正式曲目优先，否则保留最早的 Excel 匹配。最早有效记录的匹配方式写入 `first_song_identity`。
- 截至 2026-11-03，645 个候选中 343 首有网站记录、302 首仍是临时 ID。214 首从早期 Excel 匹配更新到正式网站身份，其中 212 首有严格歌回历史。328 首有严格历史的候选全部对应网站曲目。原始来源行的身份标记和待审核状态独立保留。
- 歌曲 ID 的跨源关联仍用当前快照中可见的目录。日期过滤保证后来的表演记录不会提前提供正式曲名或正式身份，无法复原过去某天网站实际收录了哪些条目。历史回测仍应避免使用后来补充的资料。

## 验证

自动检查必要字段、来源记录 ID 唯一性、原表保留数量，并用人工构造的过去/同日/未来样本检验特征计算；修改未来或同日记录不会改变当前日期特征。验证只证明这些程序规则通过，不代表全网覆盖或所有曲目内容已获确认。


## 内容标签（歌曲风格与所属歌回）

- song_tags.csv：每首歌的原唱、发行日期、song_style_tags（音乐风格）、song_category_tags（作品关联/VOCALOID/本人原创曲）、song_mood_tags（源资料明确写明的情绪）、media_role_tags（OP/ED/插曲/主题曲）、appeared_in_stream_ids（唱过的所有场次 ID）。风格与类别允许多标签。
- stream_tags.csv：歌回标题、日期、时期、歌回主题（抒情、动漫歌曲、VOCALOID、怀旧、生日、周年、情人节、七夕、圣诞、点歌、耐久等）。仅从标题匹配，保留 theme_evidence 和未人工核对状态。
- song_stream_memberships.csv：一行对应一首歌在一个歌回/视频中出现，外键连接 song_id 与 stream_id，包含日期、主题和歌曲标签，保留多场关联，不能把一首歌硬分配给唯一歌回。
- semantic_tag_report.json：内容标签覆盖率，缺失标签不补猜测。

### 标签来源与审核

歌曲标签以 `song_catalog.csv` 的曲名与歌手为准。以下四张 UTF-8 表可独立维护。修改后运行 `py runs/tag_metadata.py`，再运行单元测试。若更新来源后 ID 与曲名不再匹配，脚本会报错，需先核对对应条目。

| 文件 | 规则 |
|---|---|
| [song_media_overrides.csv](../data_raw/song_media_overrides.csv) | 按曲目 ID 保存作品名、媒体类型、用途与来源。逐曲证据优先于 Excel 备注。用途为空时保留原表用途。支持同曲多个作品。 |
| [work_media.csv](../data_raw/work_media.csv) | 原表作品名与媒体类型对照。精确匹配书名号内或中日文并列的作品名。网址仅佐证作品类型，歌曲归属与用途仍依赖原表。 |
| [song_tag_references.csv](../data_raw/song_tag_references.csv) | 按曲目补充有来源的曲风或类别，多标签用竖线分隔。 |
| [release_overrides.csv](../data_raw/release_overrides.csv) | 按曲目补充官方单曲或数字发行日。保留原始 `source_release_date`，用调整后的 `release_date` 派生 `release_year` 和 `release_decade`。首演可能早于发行。 |

`work_titles` 保存匹配到的作品名，空白表示缺少明确作品信息。`media_basis` 说明媒体关联的依据。逐曲来源为 `song_reference`，原表作品映射为 `excel_work_mapping_unreviewed`，仅有明确类型文字或知识库类型时为 `source_rule_unreviewed`，未匹配为 `unknown`。所有证据可查 `tag_evidence`，保留原表行号及原始备注，即使原始备注和逐曲证据不同也可追溯。

- OP、ED、插曲和主题曲只表示歌曲用途。标题含“游戏”或 GAME 不能用来判定作品类型。例如《This game》来自电视动画《ノーゲーム・ノーライフ》，保留动画关联和 OP。
- 规则先规范化标题和演唱者的大小写、宽度、空格及不可见格式字符。Wikidata 风格要求同名且原唱匹配完整署名或独立署名成分，保留原始标签和实体 URI。部分繁简写法归一，动画歌曲和 VOCALOID 类别按明确证据补录。自动匹配仍需复核。歌手获原始目录的创作者 ID 确认，或该 ID 缺失但原唱全名与采集对象完全相同时，标记本人原创曲。
- 歌回标题识别到的主题只标到场次。没有歌曲级证据的曲风或情绪保留未知。静态标签和 `appeared_in_stream_ids` 都基于整个快照。回测时不能把待预测场次的实际演唱关联或尚未公开的预告用作模型输入。
