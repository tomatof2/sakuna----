# Sakuna 歌回预测

目标是预测下一场歌回最可能演唱的 10 首歌曲。当前版本提供采集、清洗、历史特征和带来源的歌曲标签。模型设计和训练由仓库所有者完成。

## 离线重建

仓库已包含所需快照。在仓库根目录运行以下命令可以重建已提交的数据，并检查处理规则。

```powershell
py -m pip install -r requirements.txt
py sakuna.py --as-of 2026-11-03
py -m unittest discover -s tests -v
```

`--as-of` 使用上海时区，候选及其历史统计仅使用该日期之前的记录。快照回放时可换成目标日期。歌曲 ID 仍基于现有资料匹配，完整曲库和标签表包含全量信息。

## 更新外部资料

先更新演唱记录和本地曲库，再查询风格，保证这一轮新增的歌曲也能被查询。两个采集脚本需要联网，执行时会替换对应快照。

```powershell
py runs/collect_medicolle.py
py sakuna.py --as-of 2026-11-03
py runs/collect_genres.py
py runs/tag_metadata.py
py -m unittest discover -s tests -v
```

## 如何选表

- [候选歌曲](data_processed/next_candidates.csv) 的 `first_song_identity` 保留最早的匹配方式，`song_identity` 使用截止日前最佳有效来源。筛选有严格歌回历史的歌曲用 `hist_singing_streams > 0`。
- [歌曲标签](data_processed/song_tags.csv) 包含作品名、类别、曲风、发行年代、OP/ED 等用途与证据。需要核对时可以查阅 [曲目级作品来源](data_raw/song_media_overrides.csv) 和 [作品类型映射](data_raw/work_media.csv)。
- [歌回标签](data_processed/stream_tags.csv) 记录标题中出现的主题。[逐场关联表](data_processed/song_stream_memberships.csv) 记录每首歌在哪些场次出现。
- [数据检查](data_processed/validation_report.json) 和 [标签覆盖率](data_processed/semantic_tag_report.json) 由脚本生成。

详见 [数据说明](docs/data_pipeline.md)。原始 Excel 与旧版 `third.csv` 均保留。历史歌单完整性未知，未收录曲目不可直接视作负样本。
