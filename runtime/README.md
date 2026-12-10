# run-350 环境与 FlashAttention-3

历史运行日志记录 Python 3.10.19、PyTorch 2.10.0+cu128、CUDA runtime 12.8、NumPy 1.26.4、Triton 3.6.0、C++11 ABI。FA3 使用 CUDA Toolkit 12.4 编译的 SM90a BF16 内核，支持 64/128 头维度、局部因果窗口和可变长序列。

## 安装编译

从仓库根目录运行

```bash
FA3_CUDA_ROOT=/usr/local/cuda-12.4 bash runtime/setup.sh
```

`runtime/setup.sh` 建立独立 Python 环境并安装固定版本的依赖，调用 `runtime/build.py`。编译需要 nvcc、g++、Python 开发头文件、Git、足够 CPU/内存和访问 GitHub 与 PyPI 的网络。环境和源码缓存保存在 `.runtime/`。已有配套环境时可直接运行

```bash
python runtime/build.py --output-dir .runtime/fa3
```

编译器位置支持 `FA3_CUDA_ROOT` 或 `CUDA_HOME`。如果使用 CUDA 12.8 等其他 toolkit 编译，先检查导入和一次开发集小步数训练。不同环境重新生成的扩展 SHA-256 可能改变。构建脚本固定上游提交、检查源文件 Git blob 和 PyPI 归档散列，并记录新生成的扩展、适配器及其依赖的源码散列。训练入口读取这些真实构建信息并写入日志。

上游来源与许可证

- FlashAttention 固定提交 `5231d95fe13733fb534c01895f7ea88c6a6c7793`，原版 Hopper 实现及变量序列长度接口。[上游源码](https://github.com/Dao-AILab/flash-attention/tree/5231d95fe13733fb534c01895f7ea88c6a6c7793/hopper) · [BSD-3-Clause](LICENSE.flash-attention)
- CUTLASS 固定提交 `c506e16788cb08416a4a57e11a9067beeee29420`。[上游源码](https://github.com/NVIDIA/cutlass/tree/c506e16788cb08416a4a57e11a9067beeee29420) · [BSD-3-Clause](LICENSE.cutlass)
- [编译入口](build.py) · [FA3 接口适配](adapter.py)

训练脚本在正式进程内从空的 Triton、Inductor 和 CUDA 编译缓存开始计时，包含训练所需的内核编译、模型初始化、训练和正式验证。
