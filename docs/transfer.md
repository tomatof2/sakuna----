# V3 跨歌手歌回预测

## 结果

按上海日历逐日回放。每场从本人以前唱过的歌中猜 10 首，分母固定为 17 × 10。命中以同场同曲去重后的收录记录为准。

| 同一份新快照 | 无预告命中 | Precision@10 |
|---|---:|---:|
| 累计频次 | 14/170 | 8.2% |
| V1 | 16/170 | 9.4% |
| EM3 | 15/170 | 8.8% |
| V2 | 14/170 | 8.2% |
| EM3 与 V3 等权 | 21/170 | 12.4% |
| V3，32 个隐藏单元 | 22/170 | 12.9% |
| V3，事后尝试的 128 个隐藏单元 | 23/170 | 13.5% |

V3 在补录的前六场命中 7/60，原来十场对应日期在新快照上命中 13/100，最新的 2026-11-09 命中 2/10。新增七场合计 9/70，同期 EM3 为 7/70。只有最后一场晚于原快照中的最后一场，且是事后回放。32 单元版本先固定模型、保存各场盲猜，再核对新增歌单。128 单元结果仅供探索。30% 需要命中 51 首。

17 场共收录 219 条，其中 163 条在相应历史候选池内。未知歌曲和漏记会影响评分。主模型命中 22/219 条收录记录，召回率为 10.0%。8 场标题有主题，若假设提前知道这些主题，主模型合计 25/170。标题可能在直播后修改，因此单列。所有回放均使用当前资料按演唱日期截断，无法还原收录或更正记录的真实时间。

## 学习和预测

- 预训练仅使用 2024-11-11 之前的 73 场 Aqua 与 89 位其他歌手的 2,067 场歌回。每位歌手至少已有三场、超过十首候选且本场有重唱时才构造训练列表。1,789 个列表共 296,683 个候选位置、12,100 个已收录重唱。开发时以 Aqua 最后 24 场为验证集，在 2023-04-02 前拟合，32 单元网络命中 40/240，EM3 命中 28/240。
- 24 个输入包括个人演唱次数、最近几场、间隔、时间衰减、周年邻近程度及全体歌手中该曲的传播范围和热度变化。当前日仅作为预测时钟，同日记录全部排除。未输入目标歌单、标题、歌曲 ID 数值或全期曲库统计。
- 单隐藏层 tanh 网络对同场候选做 softmax。每场已收录重唱平均分配一个单位的目标权重，整场等权交叉熵，Adam 训练 12 轮。未收录曲目参与排序竞争，数据缺失仍会造成偏差。输出为相对排序分数。
- 进入 Sakuna 时期后固定标准化和网络权重，按日更新本人跨时期演唱史和全体歌手热度。只有本人历史扩充候选。指定主题时先按其他歌手的主题曲目分布平滑加权，再结合自己的同主题场次。CPU 上两版实测训练约 4.5 秒和 12.6 秒。
- 下一次验证应在直播前保存日期、版本和前十名。保留当时快照，等歌单收录后评分。17 场样本不足以判定加宽有稳定收益。

## 复现

在根目录安装 requirements.txt 后运行。复用随仓库附带的模型可跳过训练。只有预训练时间范围内的数据改变才需要重训。

```powershell
py runs/transfer.py train --as-of 2026-12-23 --output results/v3/model.json
py runs/transfer.py train --hidden 128 --as-of 2026-12-23 --output results/v3/wide/model.json
py runs/transfer.py backtest --as-of 2026-12-23 --model results/v3/model.json --output results/v3/backtest.json
py runs/transfer.py backtest --as-of 2026-12-23 --model results/v3/wide/model.json --output results/v3/wide/backtest.json
py runs/transfer.py predict --as-of 2026-12-23 --model results/v3/model.json --theme 动漫歌曲
py -m unittest discover -s tests
```

在相同数据上回放其他模型可运行以下 Python 代码。

```python
from runs import transfer as t
day = '2026-12-23'
events, catalog = t.load(t.base.DATA, day)
shows = [t.as_show(e, catalog) for e in events if e.period != 'peer']
for model in (t.base, t.hybrid):
    print(model.backtest(shows, day)['metrics'])
```

## 数据来源

[MediColle](https://mediacollection.jp/creator/minato-aqua) 的 20261222-034431 发布快照。仓库保留派生的日期、歌手与场次标识、主题、歌曲 ID 和曲目索引。原始文件未提交。

- [master-data.js](https://mediacollection.jp/wp-content/themes/swell_child/data-releases/20261222-034431/master-data.js?v=1797885126) SHA256 `0757ef4f0b99e3cd3b5070b3e2cfa3175ebd28b770a78c228ebff636c260867b`
- [video-data.js](https://mediacollection.jp/wp-content/themes/swell_child/data-releases/20261222-034431/video-data.js?v=1797885126) SHA256 `68e6a65cab38e35621d43e7dd5bd66bba427b1453087f667bc15ba22f7e2aa02`

视频及演唱记录均标为歌枠，有带时区的开始时间。本人保留有标题的场次并排除原表已知日期冲突。其他歌手至少收录三首，排除本人参与的视频。完整面板有 Aqua 73 场 841 条，Sakuna 17 场 219 条，其他 255 位歌手共 4,419 个歌手场次、45,212 条。旧版严格表的 951 条均保留。重建时把两个原文件放在同一目录，按需指定路径，Windows 若缺时区库可安装 tzdata。

```powershell
py runs/build_panel.py --master master-data.js --video video-data.js --before 2026-12-23
```
