# CPLM run-1868

run-1868 在 4 张 H200 上从随机初始化训练 717 步，正式训练及验证用时 **15.679149 秒**。原始 FineWeb 分片前 1,000 万个 next-token 目标的 loss 为 **3.27976938**，单张 H200 独立复评为 **3.27976801**。模型含拟合门控及联合校正共 1,976,344,738 个参数。开表前环境准备和捕图约 333.36 秒，正式计时包含训练语料的索引构建、门控拟合和验证。[课程日志 207](https://sii-speedrun-course.maskyuanzh.com/api/course?action=ranked-log&id=207) · [实测记录](../results/run-1868.json)

## 准备与运行

在 QZ 的共享工作目录下进入仓库。以下命令校验课程归档，并将 104 份冻结源码和 3 个配套文件还原到 `.runtime/cplm-1868-source/`。源码保留课程日志中的许可证与归因。相对 run-1173 的代码差分也一并提供。冻结源码中的 README 由课程归档恢复。[源码清单](source.json) · [差分](changes-from-1173.patch) · [基础日志 168](https://sii-speedrun-course.maskyuanzh.com/api/course?action=ranked-log&id=168)

```bash
git pull
python3 -m cplm.replay --prepare-only
python3 -m cplm.replay run-1901 --print-command
```

运行需要 Linux x86-64、CPython 3.12、CUDA Toolkit 12.4、C++ 编译器和课程 QB 共享盘。若已准备好 Python 运行时，将 `PROJECT2_PYTHON_RUNTIME` 指向包含 `venv/bin/python` 和 `cuda12_site/nvidia` 的目录。也可以在仓库根目录配置默认运行时。

```bash
rt="$PWD/.runtime/cplm-python"
python3.12 -m venv "$rt/venv"
"$rt/venv/bin/python" -m pip install --index-url https://download.pytorch.org/whl/cu128 'torch==2.10.0+cu128'
"$rt/venv/bin/python" -m pip install 'triton==3.6.0' 'numpy==2.5.5' 'tiktoken==0.12.0' 'ninja==1.13.0'
mkdir -p "$rt/cuda12_site"
ln -sfn ../venv/lib/python3.12/site-packages/nvidia "$rt/cuda12_site/nvidia"
```

在 QZ「分布式训练」中申请本课程项目下的单机 4 张 H200。在工作目录使用组内新编号启动，默认写入 `local-output/run-1901/`。输出可以通过 `--output` 指向共享盘上的私有目录，目录名需匹配编号。冻结入口会核验公开 FA3 和 CUDA 库的散列及四张不同的 H200。复评使用生成目录中的 `infer.py` 和同次训练的 `model/`。[QZ 平台指南](../QZ平台使用.md)

```bash
python3 -m cplm.replay run-1901
```
