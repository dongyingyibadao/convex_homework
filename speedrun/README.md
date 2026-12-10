# 最新 SpeedrunGPT v9 复现配方（run-1160）

4 张 H200 正式训练，于第 3,455 步达到前 10,000,000 个目标的 loss 3.279760965，训练及验证用时 149.243731 秒。计划日程为 3,480 步，随机种子 42。来源与独立本地核验见 [实测记录](../results/README.md)。

## 环境与源码准备

在仓库根目录执行以下命令。

```bash
bash speedrun/setup.sh
```

需要 Linux、Python 3.10、PyTorch 2.10.0+cu128、Triton、NumPy、Ninja、tiktoken、patch 和 CUDA 12.x 开发工具链。1160 使用 CUDA 12.4 编译器与 Torch 2.10.0+cu128。已有配套环境可通过 `SPEEDRUN_PYTHON=/path/to/python` 复用，编译器通过 `SPEEDRUN_CUDA_HOME` 指定。环境及提前编译的七个 CUDA 扩展位于 `.runtime/`，准备阶段可以在 CPU 节点完成。

`prepare.py` 从公共盘或官网本队 run-812 / log 108 还原基础代码，并应用本仓库的差分补丁。原始架构取自少年先疯队公开 log 39，原归档未附代码独立再分发许可证。本仓库发布团队后续改动和源码校验清单，组员从课程原始出处还原源码。准备脚本逐文件验证还原后的 28 个文件与 run-1160 日志中 [Code] 的 SHA-256 一致。生成的 `.runtime/speedrun-source/` 可作为后续改动的源目录。若已保存原始日志，也可用 `python speedrun/prepare.py --log PATH` 离线准备。[基础日志](https://sii-speedrun-course.maskyuanzh.com/api/course?action=ranked-log&id=108) · [原架构日志](https://sii-speedrun-course.maskyuanzh.com/api/course?action=ranked-log&id=39) · [补丁](adaptation.patch) · [来源清单](source.json)

训练使用课程共享盘上的以下依赖，公开 FA3 共享库由启动器按原训练的 SHA-256 验证。

- FineWeb 数据 `/inspire/qb-ilm2/project/convex-and-nonlinear-optimization/public/fineweb10B`
- 同一公共目录下的 `submissions/dual-ascent/run-012/fa3pkg/fa3_local`（FA3）
- `submissions/course-assigned-15/run-027/runtime/`（CUDA 13 用户库及对应驱动兼容库）
- `submissions/crazy-children/run-100/model`（核验 GPT-2 词表及合并规则 SHA-256）

## 在 QZ 四卡启动

```bash
bash speedrun/run.sh run-501 --print-command
bash speedrun/run.sh run-501
```

运行编号由组内统一分配。可通过 `--data`、`--tokenizer`、`--fa3-dir` 或 `--out` 覆盖路径。输出默认是 `local-output/run-501/`。

想复现 1161 的略长日程，可以使用新编号并添加 `--steps 3530 --eval-start 3480`。默认配置保存真实达标检查点，移除了历史运行使用的保存时间上限，以便不同节点复跑。

## 提交前检查

```bash
.runtime/speedrun-venv/bin/python -m race.precheck local-output/run-501/*.txt
.runtime/speedrun-venv/bin/python speedrun/audit.py \
  --run local-output/run-501 --output local-output/run-501/audit.json
```

检查项包括完整 TXT 源码与冻结源码匹配、训练设备、验证范围、权重参数量、词表 SHA-256，以及 CPU 离线推理。正式日志保留开训前的准备和预热记录、每步损失与同步评测时钟。[课程补充通知](../references/sources/2026-12-10/competition-supplement.md)
