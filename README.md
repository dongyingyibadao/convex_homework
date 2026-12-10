# 凸优化与非线性优化 · 语言模型预训练竞速

2026 年 12 月 10 日北京时间 11:42 整理。本组最快已发布配方 run-350 在单机 4×H200 上从随机参数训练，3,150 步完成整片 FineWeb 验证，loss **3.276678**，累计 **362.717 秒（6 分 2.717 秒）**，官网回执 102。模型有 1,595,734,819 个参数，计分覆盖全部 99,999,999 个下一 token 目标。[成绩与配方来源](results/README.md)

课程竞速以首次验证 Loss ≤ 3.28 的实际累计用时排名。课程的正式要求和原材料归档见 [课程作业要求](课程作业要求.md) 和 [原材料索引](references/README.md)。

## 快速使用

在本仓库根目录执行。PyTorch 2.10.0+cu128、Triton 3.6.0、Python 3.10。首次需准备环境和编译 FA3，随后同一份运行时可供该环境内各次实验使用。

```bash
bash runtime/setup.sh
.runtime/venv/bin/python launch.py --run-id run-501 --dry-run
```

上述依赖安装、源码编译可以在 CPU 节点的共享目录中完成。需要 Python 3.10、Git、C++17 编译器、CUDA Toolkit（历史构建使用 12.4 的 nvcc）及网络连接。通过 `PYTHON310` 和 `FA3_CUDA_ROOT` 指定本机 Python 与 CUDA Toolkit。也可以在已有的配套 Python 环境直接执行 `python runtime/build.py`，用 `launch.py --fa3-package-root` 指向其 `vendor` 目录。[运行时说明](runtime/README.md)

在 QZ 平台申请课程项目下的单机四张 H200 分布式训练作业，把以下命令填写到启动命令中。先确认路径与运行编号，`run-501` 是示例，组内应分配未使用的编号。

```bash
cd /path/to/team_share
exec .runtime/venv/bin/python launch.py --run-id run-501
```

默认数据位于 `/inspire/qb-ilm2/project/convex-and-nonlinear-optimization/public/fineweb10B`。如果公共盘故障，可通过 `--data-dir` 指向组员自己的原数据备份。每次运行的文件写入 `local-output/run-501/`，含训练日志、评测 JSONL 及达标时的完整权重和推理代码。不同队伍可使用 `--team-slug` 指定自己的站点英文队伍标识，默认是本组的 `concave-pessimization`。[QZ 申请、启动与释放资源](QZ平台使用.md)

## 接着做实验

- 历史配方的训练选项存于 [run-350.json](configs/run-350.json)。`launch.py --config configs/your-trial.json` 可指定新的实验配置。每次启动生成独立的输出目录。`--output-dir` 可指定其他共享存储目录。
- 快速诊断可加 `--pilot-steps 192`，保持正式日程并在训练分片 103 的预留开发集上评估，使用独立运行编号。正式模式遍历整个官方验证分片 000。
- [recipe/](recipe/) 包含实际训练入口、模型、双轨 Muon、稀疏优化器、分层输出头、注意力和 Triton 内核、离线推理与 GPT-2 tokenizer。保留上游 MIT 许可及固定源码归属。训练从进程入口计时，自动核验四张不同的 H200，参数量在课程规定范围内。[原始成绩](results/README.md)

## 提交及独立复验

在生成正式输出后，从本仓库根目录运行以下命令。

```bash
.runtime/venv/bin/python -m race.precheck local-output/run-501/*.txt
.runtime/venv/bin/python -m race.audit --run-dir local-output/run-501
```

`race.audit` 核对日志、配置、推理依赖、tokenizer 与参数量，以 CPU 离线推理和少量验证窗口抽查。同一权重的整片复评可在 CUDA 环境独立运行，需要 GPU 时间。

```bash
.runtime/venv/bin/python -m race.full_score \
  --run local-output/run-501 --batch-size 4 \
  --output local-output/run-501/full-rescore.json
```

按课程要求把达标实验的 TXT、推理文件和 `model/` 放到课程公共盘的 `submissions/<队伍>/<运行编号>/`。课程网站登录、预检并登记相应路径。[课程提交说明](课程作业要求.md) · [课程榜单](https://sii-speedrun-course.maskyuanzh.com/)

## 放到 GitHub

将当前文件夹作为队友共享仓库的根目录。代码、参数配置、任务资料和结果摘要均可直接提交。本地运行时、训练输出、缓存和账号文件已有 Git 忽略规则。全量数据从课程共享盘读取，训练自行生成权重。
