# Compact ANVIL2 检索配方 · run-833

单机 4 张 H200，从随机初始化训练 1,310 步。正式训练和验证用时 **39.705803 秒**，原始 FineWeb 验证分片前 10,000,000 个 next-token 目标的 loss 为 **3.27762989**。单卡重建索引复评为 **3.27831778**。历史该次运行从启动至验证结束耗时约 453 秒，包含编译、捕图和状态恢复。[课程榜单日志 125](https://sii-speedrun-course.maskyuanzh.com/api/course?action=ranked-log&id=125) · [运行记录](../results/run-833.json)

## 准备环境

在 QZ 共享工作目录的仓库根目录执行。

```bash
git pull
bash anvil/setup.sh
bash anvil/run.sh run-501 --print-command
```

安装使用 Linux x86-64、Python 3.12、PyTorch 2.10.0+cu128 和 Triton 3.6.0。训练节点需有 C++ 编译器与 CUDA Toolkit，原实验用 CUDA 12.4。已有环境可将 `ANVIL_PYTHON` 设为 Python 的绝对路径。设定后供安装、查看命令与正式训练共用。[Python 依赖](requirements.txt)

`setup.sh` 从共享盘的课程 log 115 恢复基础源码，自动应用本组的差分补丁，再逐文件校验至 run-833 提交时的 68 份源码。也可在仓库根目录运行 `python3 -m anvil.prepare --log /path/to/log115.txt` 使用本地归档。生成的 `.runtime/anvil-source/` 含训练、推理和检索代码。GPT-2 词表取自仓库，检索扩展使用本队公开提交中与该训练一致的 Python 3.12 构建。预留可写空间供运行时、内核缓存及模型权重使用。[源码清单](source.json) · [本组补丁](adaptation.patch) · [基础日志 115](https://sii-speedrun-course.maskyuanzh.com/api/course?action=ranked-log&id=115)

## 启动四卡训练

按课程项目申请单机四张 H200，在启动命令里填入实际仓库路径和组内新运行编号。[QZ 平台指南](../QZ平台使用.md)

```bash
cd /path/to/convex_homework
exec bash anvil/run.sh run-501
```

默认以 seed 1、1,300 个主训练步加 10 个收尾步、2,097,152 个 n-gram 行和 48 个索引构建线程运行。使用课程公共盘中原始 FineWeb 的 103 个训练分片。原日志估算索引构建峰值约 295 GiB 主存，索引表约 96 GiB。启动后在 `stdout.txt` 中核对资源预检的 `selected_shards` 和 `selected_threads`，与历史值 103 和 48 一致即使用同一索引规模及线程配置。

默认数据与公开 FA3、CUDA 13 运行库来自课程 QB 共享盘。可用 `COURSE_PUBLIC_DIR` 覆盖公共盘根路径，`COURSE_FA3_DIR`、`ANVIL_CUDA13_RUNTIME`、`ANVIL_CUDA_HOME` 分别覆盖 FA3、CUDA 13 兼容库和本机 Toolkit。启动器在分配到 H200 后运行自己的四个 rank。成功后在 `local-output/run-501/` 写入课程 TXT、`model/` 以及冻结源码 `source/`。

## 检查输出

```bash
python3 -m race.precheck local-output/run-501/*.txt
```

提交时使用本次训练生成的源码、权重与日志。训练侧和验证侧索引均在正式计时内建立。开表前的训练捕图使用训练批次及零权重检索提示，恢复模型、优化器、稀疏状态、RNG 和数据游标后开始训练。验证预热使用合成 token。生成的 `warmup_audit.json` 与 `validation_audit.json` 记录用时、状态核验和实际计分目标数。[课程补充公告](../references/sources/2026-12-10/competition-supplement.md)
