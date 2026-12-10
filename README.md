# 凸优化与非线性优化 · 语言模型预训练竞速

本组最新四卡达标实验 run-1160 在第 3,455 步取得验证 loss **3.279761**，累计训练及验证 **149.244 秒（2 分 29.244 秒）**。模型有 1,996,682,049 个参数，按 12 月 10 日新规则评测原始 FineWeb 验证分片的前 10,000,000 个预测目标。该运行已通过本地核验，课程榜单登记及官方审核尚待完成。[结果与来源](results/README.md)

## 最新课程要求

从随机初始化训练，单机 4×H200，总参数严格大于 500M、小于 2B，首次达到 loss ≤ 3.28 的正式训练及验证用时用于排名。12 月 10 日补充公告规定统一评测前 1,000 万目标，并明确开表前预热及共享盘迁移要求。[课程作业要求](课程作业要求.md) · [补充公告原文](references/sources/2026-12-10/competition-supplement.md)

## 快速复现最新配方

组员先拉取仓库，进入共享工作目录中的项目根目录，在兼容的 Python 3.10/CUDA 环境准备源码、依赖和代码扩展缓存。

```bash
git pull
bash speedrun/setup.sh
bash speedrun/run.sh run-501 --print-command
```

在 QZ 的分布式训练入口申请课程项目下单机 4×H200，正常进入运行状态后，填写以下启动命令（替换代码目录和组内分配的运行编号）。

```bash
cd /path/to/convex_homework
exec bash speedrun/run.sh run-501
```

训练读取课程 QB 公共盘的 FineWeb，输出到 `local-output/run-501/`。源码恢复、FA3 与编译环境细节、训练参数和离线日志/权重核验命令见 [SpeedrunGPT 使用说明](speedrun/README.md) 和 [QZ 分布式训练指南](QZ平台使用.md)。

## 历史配方与优化记录

- [最新实验成绩及架构说明](results/README.md)
- [run-350](results/run-350.md) 是上一版公开的整片验证配方。它的训练入口保留在 `recipe/train.py`，原始配置为 `configs/run-350.json`。历史复跑使用 `bash runtime/setup.sh` 和 `.runtime/venv/bin/python launch.py --run-id run-501`，适用于旧的 99,999,999 目标评测口径。
- [课程原材料索引](references/README.md)

训练数据、权重、编译缓存和运行产物留在各自的共享工作目录，本仓库使用 Git 忽略规则排除这些文件。
