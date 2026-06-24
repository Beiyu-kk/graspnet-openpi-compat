# OpenPI 环境兼容说明

本文档记录为了让 `graspnet-baseline` 在 OpenPI 风格的 Python 环境中运行所做的修改和后续安装步骤。

目标环境大致为：

- Python 3.11
- PyTorch 2.x，OpenPI 当前固定为 `torch==2.7.1`
- NumPy `<2.0`
- CUDA 12.x runtime/toolkit

原始 GraspNet baseline 面向较老版本的 PyTorch，因此在编译自定义算子之前，需要先做几处源码兼容修改。

## 源码修改

### Python API 兼容

`dataset/graspnet_dataset.py` 不再从已经被移除的 `torch._six` 模块中导入 `container_abcs`。

旧写法：

```python
from torch._six import container_abcs
```

新写法：

```python
import collections.abc as container_abcs
```

这是 PyTorch 2.x 环境下必须修改的地方，否则导入数据集代码时会直接报错。

### Checkpoint 加载兼容

`demo.py`、`test.py` 和 `train.py` 中的 `torch.load` 已经改为显式传入 OpenPI/PyTorch 2.6+ 兼容参数：

```python
torch.load(path, map_location=device, weights_only=False)
```

其中：

- `map_location=device`：让 checkpoint 加载位置和当前选择的运行设备一致。
- `weights_only=False`：兼容 GraspNet 老 checkpoint。它们通常不是单纯的权重文件，而是包含 `model_state_dict`、`optimizer_state_dict`、`epoch` 等字段的字典。

### C++/CUDA 扩展兼容

自定义 PointNet++ 和 KNN 算子已经改为使用 PyTorch 2.x 推荐的 tensor 访问接口。

旧写法：

```cpp
tensor.data<float>()
```

新写法：

```cpp
tensor.data_ptr<float>()
```

涉及文件包括：

- `pointnet2/_ext_src/src/ball_query.cpp`
- `pointnet2/_ext_src/src/cylinder_query.cpp`
- `pointnet2/_ext_src/src/group_points.cpp`
- `pointnet2/_ext_src/src/interpolate.cpp`
- `pointnet2/_ext_src/src/sampling.cpp`
- `knn/src/knn.h`

CUDA tensor 判断也从旧写法：

```cpp
tensor.type().is_cuda()
```

改为：

```cpp
tensor.is_cuda()
```

涉及文件：

- `pointnet2/_ext_src/include/utils.h`
- `knn/src/knn.h`

## 新增验证

新增了一个静态兼容性测试：

```text
tests/test_openpi_compat_static.py
```

它会检查：

- 不再使用 `torch._six`。
- C++ 扩展中不再使用 `.data<T>()`。
- C++ 扩展中不再使用 `.type().is_cuda()`。
- `torch.load(...)` 调用显式包含 `weights_only=False`。

运行方式：

```bash
python -m unittest tests.test_openpi_compat_static -v
```

## OpenPI 环境安装建议

不要在 OpenPI 环境里直接安装 GraspNet 的 `requirements.txt`，因为它可能破坏 OpenPI 已经固定好的 `torch`、`numpy`、`pillow` 等版本。

建议只在 OpenPI 环境中补装 GraspNet 缺少的运行依赖：

```bash
cd /home/ubun/project/VLA/PiPER/openpi/openpi
uv pip install scipy open3d tensorboard tqdm
```

然后把 `graspnetAPI` 安装到同一个环境：

```bash
git clone https://github.com/graspnet/graspnetAPI.git
cd graspnetAPI
uv pip install -e .
```

## CUDA Toolkit 要求

当前机器的 NVIDIA 驱动可以正常工作，但 GraspNet 的自定义扩展需要 `nvcc` 编译器，不能只依赖 PyTorch 自带的 CUDA runtime。

编译前需要安装与 OpenPI PyTorch 构建兼容的 CUDA 12.x Toolkit，然后配置：

```bash
export CUDA_HOME=/usr/local/cuda-12.x
export PATH=$CUDA_HOME/bin:$PATH
export LD_LIBRARY_PATH=$CUDA_HOME/lib64:$LD_LIBRARY_PATH
```

验证方式：

```bash
nvcc --version
python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available())"
```

## 编译命令

当 OpenPI 环境已经补齐依赖，并且 CUDA Toolkit 已经安装好后，编译 GraspNet 的两个自定义扩展：

```bash
cd /home/ubun/project/VLA/PiPER/graspnet-baseline/pointnet2
python setup.py install

cd /home/ubun/project/VLA/PiPER/graspnet-baseline/knn
python setup.py install
```

之后可以用预训练 checkpoint 做一次 smoke test：

```bash
cd /home/ubun/project/VLA/PiPER/graspnet-baseline
CUDA_VISIBLE_DEVICES=0 python demo.py --checkpoint_path /path/to/checkpoint-rs.tar
```

如果是在无显示器或服务端环境中运行，不建议调用 Open3D 可视化窗口。后续接入 OpenPI 时，应该把 GraspNet 封装成纯推理模块，只返回抓取位姿、分数和夹爪宽度。

## 当前验证状态

本地已经验证：

```bash
python -m unittest tests.test_openpi_compat_static -v
python -m py_compile dataset/graspnet_dataset.py demo.py test.py train.py
git diff --check
```

本地尚未验证：

- `pointnet2` 编译
- `knn` 编译
- `demo.py` 端到端运行

原因是当前机器暂时没有暴露 `nvcc`。在安装 CUDA Toolkit 并正确配置 `CUDA_HOME` 之前，CUDA 扩展编译会被阻塞。
