# 凸优化与非线性优化 · 语言模型预训练竞速

本组最新最佳配方 **run-833** 在 4 张 H200 上从随机初始化训练 1,310 步，正式用时 **39.705803 秒**，验证 loss **3.27762989**。评测覆盖原始 FineWeb 验证分片前 10,000,000 个预测目标。已登记为课程日志 125，单卡重建索引复评为 **3.27831778**。[结果与来源](results/README.md)

## 拉取和运行

在 QZ 共享工作目录下进入仓库，使用 Python 3.12 环境准备源码和依赖。

```bash
git pull
bash anvil/setup.sh
bash anvil/run.sh run-501 --print-command
```

在 QZ 的「分布式训练」中选择课程项目下的单机 4×H200，使用实际工作目录及组内分配的新编号。

```bash
cd /path/to/convex_homework
exec bash anvil/run.sh run-501
```

输出默认存放在 `local-output/run-501/`。训练使用课程 QB 公共盘的 FineWeb 分片及公开运行时。GitHub 中的差分和校验清单会从课程日志还原 run-833 的冻结源码。[run-833 复现说明](anvil/README.md) · [QZ 平台申请指南](QZ平台使用.md)

## 课程要求与历史配方

- 统一使用原始验证分片的前 1,000 万目标，按首次验证 loss ≤ 3.28 计算正式用时。预热、日志和共享盘要求以 12 月 10 日补充通知为准。[课程作业要求](课程作业要求.md) · [原始出处](references/README.md)
- 先前的 SpeedrunGPT v9 四卡配方按前 1,000 万目标评测，实测 149.244 秒。另附使用整片评测的 ANVIL2 run-350。[SpeedrunGPT v9](speedrun/README.md) · [run-350 实验记录](results/run-350.md)

训练数据从课程共享盘读取。权重、内核缓存和本地运行产物由 Git 忽略规则管理。

另见 [`longling-refine`](https://github.com/dongyingyibadao/convex_homework/tree/longling-refine) 分支：包含 `ultimate_speedrun/`（MoE + CPLM + SSMax + 因果检索 + ExactCounts/DocChain/ChainFit）、纯神经备用版 `super_speedrun/` 与《大白话实战指南》。
