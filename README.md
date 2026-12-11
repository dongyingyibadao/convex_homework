# 凸优化与非线性优化 · 语言模型预训练竞速

本组 run-1868 在 4 张 H200 上训练 717 步，正式训练及验证用时 **15.679149 秒**，前 1,000 万个验证目标的 loss 为 **3.27976938**。已登记为课程日志 207，单卡独立复评 loss 为 **3.27976801**。[结果与来源](results/README.md)

## 拉取和复现

在 QZ 的共享工作目录中执行。训练需要单机 4 张 H200 和 Python 3.12/CUDA 环境。

```bash
git pull
python3 -m cplm.replay --prepare-only
python3 -m cplm.replay run-1901 --print-command
```

按复现说明备好环境后，在训练作业中执行 `python3 -m cplm.replay run-1901`，并替换为组内分配的新编号。入口从课程归档还原冻结源码，使用 QB 公共盘的 FineWeb 和原运行的依赖。[run-1868 复现说明](cplm/README.md) · [QZ 平台申请指南](QZ平台使用.md)

## 课程要求与历史配方

- 统一使用原始验证分片的前 1,000 万目标，按首次验证 loss ≤ 3.28 计算正式用时。预热、日志和共享盘要求以 12 月 10 日补充通知为准。[课程作业要求](课程作业要求.md) · [原始出处](references/README.md)
- [ANVIL2 run-833](anvil/README.md) 的正式成绩是 39.705803 秒。
- 先前的 SpeedrunGPT v9 四卡配方按前 1,000 万目标评测，实测 149.244 秒。另附使用整片评测的 ANVIL2 run-350。[SpeedrunGPT v9](speedrun/README.md) · [run-350 实验记录](results/run-350.md)

训练数据从课程共享盘读取。权重、内核缓存和本地运行产物由 Git 忽略规则管理。

另见 [`longling-refine`](https://github.com/dongyingyibadao/convex_homework/tree/longling-refine) 分支：包含 `ultimate_speedrun/`（MoE + CPLM + SSMax + 因果检索 + ExactCounts/DocChain/ChainFit）、纯神经备用版 `super_speedrun/` 与《大白话实战指南》。
