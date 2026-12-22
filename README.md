# Sakuna 歌回预测

从 Aqua 和 Sakuna 以前的歌回中，预测 Sakuna 下一场最可能重唱的 10 首歌。默认按没有主题预告的情形预测，开播前已有预告时可以指定主题。

## V3 跨歌手神经网络

2026-12-23 快照含 73 场 Aqua、17 场 Sakuna 歌回，最近一场为 2026-11-09。每场盲猜 10 首，同一份新数据上 EM3 命中 15/170，V2 命中 14/170，V3 命中 **22/170（12.9%）**。看过结果后追加的 128 单元实验版命中 **23/170（13.5%）**。两个版本都未达到 30%。历史回测无法保证下一场表现。

```powershell
py -m pip install -r requirements.txt
py runs/transfer.py predict --as-of 2026-12-23 --model results/v3/model.json
py runs/transfer.py predict --as-of 2026-12-23 --model results/v3/wide/model.json
py runs/transfer.py backtest --as-of 2026-12-23 --model results/v3/model.json
```

换成实际预测日即可复用预训练权重。V3 另用 `panel.csv` 和 `panel_songs.csv`，下方 V1、EM3、V2 的示例和数据更新命令仍使用原快照。

[方法、局限和复现步骤](docs/transfer.md) · [V3 前十](results/v3/top10.json) · [逐场回测](results/v3/backtest.json) · [加宽版前十](results/v3/wide/top10.json)

## 旧版直接预测

在仓库根目录运行以下命令。使用 Python 3.10+，默认保留原版 V1。V1 和 EM3 只用标准库，V2 额外需要 NumPy。所有版本都能离线运行，省略 `--model` 时会先训练再预测。

```powershell
py runs/predict.py predict --as-of 2026-12-21
py runs/predict.py predict --as-of 2026-12-21 --theme 动漫歌曲 --theme 怀旧
```

将日期换成实际的预测截止日。截止日当天及之后的记录均不参与。分数用于比较排名，不能解读成某首歌在下一场出现的百分比。

### 快速试用 V2

V2 用 3 场近期窗口和一个 104 参数的小型神经网络调整排名。只需 CPU。要复用随仓库提供的模型，保留示例中的日期。改日期或更新数据后，请移除 `--model` 重新训练。

```powershell
py -m pip install -r requirements.txt
py runs/predict.py predict --variant v2 --as-of 2026-12-23 --model results/v2/model.json
py runs/predict.py predict --variant v2 --as-of 2026-12-23 --theme 动漫歌曲 --theme 怀旧
py runs/predict.py predict --variant em3 --as-of 2026-12-23
py runs/compare.py --as-of 2026-12-23 --check-scale
```

同一份快照里，10 场 Sakuna 歌回的 100 个预测名额中，V1 命中 9 首，EM3 和 V2 各命中 10 首。若优先考虑速度，推荐 `--variant em3`。目前没有证据表明神经网络能稳定超过三场窗口的 EM。

[V2 方法和耗时](docs/hybrid.md) · [V2 前十名](results/v2/top10.json) · [V2 逐场回测](results/v2/backtest.json)

### 原版 V1 快照

截至 2026-12-21，仓库中最近的严格歌回为 **2026-10-15**。基于 83 场歌回的 328 首候选，[无预告预测](results/top10.json) 前三名为 **God knows...、花の塔、スパークル**。该快照未核实 10 月 15 日后是否有新歌回。

| 逐场回测，每场选 10 首 | 10 场合计命中 | 场均命中 |
|---|---:|---:|
| 累计演唱场次基线 | 8 | 0.8 |
| 模型，无预告 | 9 | 0.9 |
| 假设预告已知，有主题时调整排名 | 15 | 1.5 |

10 场 Sakuna 歌回共有 126 条演唱记录，按每场当时的候选池计算，能覆盖 90 条（71.4%）。同场同曲只算一次。盲猜比基线共多中 1 首，样本很少。仅 5 场有标题主题，主题带来的 6 次额外命中集中在两场，不能把这个结果当作未来表现的保证。

### 训练、复用模型和回测

```powershell
py runs/predict.py train --as-of 2026-12-21 --output results/model.json
py runs/predict.py predict --as-of 2026-12-21 --model results/model.json --output results/top10.json
py runs/predict.py backtest --as-of 2026-12-21 --output results/backtest.json
```

模型文件保存学习到的权重和历史快照指纹。日期或输入记录改变后请重新训练，或直接省略 `--model`。[模型说明](docs/prediction.md) · [训练权重](results/model.json) · [逐场结果](results/backtest.json)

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
