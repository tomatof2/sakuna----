# Sakuna 歌回预测：数据准备

目标是预测下一场歌回最可能演唱的前 10 首。此提交提供采集、清洗、来源追溯与历史特征，模型设计和训练由仓库所有者完成。

```powershell
py -m pip install -r requirements.txt
py runs/collect_medicolle.py
py runs/tag_metadata.py
py runs/collect_genres.py
py sakuna.py --as-of 2026-11-03
py -m unittest discover -s tests -v
```

采集命令联网更新公开站点快照；清洗命令可离线运行。命令在仓库根目录执行；路径也支持从其他目录启动。`--as-of` 是候选特征的计算截止日期（Asia/Shanghai），不是已知的下一场开播日期。截止日当天的记录不参与特征。

数据说明、字段和质量限制见 [docs/data_pipeline.md](docs/data_pipeline.md)。原始 Excel 和旧 third.csv 留作历史文件；新入口不会覆盖 third.csv。

歌曲风格、类别、原唱、歌回主题和逐场关联见 `data_processed/song_tags.csv`、`stream_tags.csv`、`song_stream_memberships.csv`。`tag_metadata.py` 可离线重建；`collect_genres.py` 联网更新 Wikidata 风格证据。首次采集风格前先生成 song_tags.csv。
