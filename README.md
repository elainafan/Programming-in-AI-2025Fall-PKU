# 人工智能中的编程

北京大学 2025 年秋季《人工智能中的编程》课程，由王鹏帅、楚梦渝、梁一韬老师教授。

每个 Lab 和 Final Project 子任务都是独立的提交单元。代码可以沿用前一次作业的实现，但目录之间不共享运行时依赖，也不抽取公共源码。

## 要求来源

- Lab 1–6 与 Final Project 的作业说明统一保存在 `docs/assignments/`。
- Lab 5–6 下发的测试与基础框架保留在对应目录中。
- Final Project 的 `Task1`、`Task2`、`Task3` 仍是三个独立板块，`Bonus` 单独保留。
- 匿名实验报告用于记录实现与复现实验，个人提交压缩包不在仓库中保留。

## 目录

| 目录 | 内容 | 主要入口 |
| --- | --- | --- |
| `Lab1` | 使用 PyTorch 和 LeNet 完成 CIFAR-10 分类 | `test.py` |
| `Lab2` | Tensor 的 CPU/GPU 存储、迁移与激活函数 | `main.cu` |
| `Lab3` | 全连接、卷积、池化、Softmax 与交叉熵 CUDA 算子 | `main.cu` |
| `Lab4` | 使用 pybind11 封装 CUDA Tensor 与算子 | `src/`、`test/` |
| `Lab5` | 计算图、运算符梯度、拓扑排序与自动微分 | `test_task*.py` |
| `Lab6` | MNIST 双层网络及 SGD、Adam 优化器 | `task1_optimizer.py` |
| `Final_Project/Task1` | PyTorch CIFAR-10 基础实现 | `main.py` |
| `Final_Project/Task2` | PyTorch 数据并行训练 | `main.py` |
| `Final_Project/Task3` | CUDA、pybind11 与 Python 组成的自研框架 | `main.py` |
| `Final_Project/Bonus` | 自研框架上的 TinyImageNet 实验 | `main.py` |
| `docs/assignments` | Lab 1–6 与 Final Project 作业说明 | `lab1.pdf`–`lab6.pdf`、`final-project.pdf` |

各目录使用相对路径读取数据和加载本地模块，运行命令时应先进入对应目录。实验目标、参数和复现方式以目录中的报告及 `docs/assignments/` 中的作业说明为准。下载的数据集、构建目录、Python 缓存和编译产物均由 `.gitignore` 排除；含个人信息的旧提交压缩包不在仓库中保留。

Python 部分需要 NumPy、PyTorch、torchvision 和 pytest；CUDA 部分需要 CUDA Toolkit、CMake、MSVC/GCC 与当前 Python 环境中的 pybind11。

## 实验报告

Lab 1–6 的匿名版报告统一保存为 `实验报告.tex` 和 `实验报告.pdf`；Final Project 沿用 `Task1`、`Task2`、`Task3` 与 `Bonus` 文件名。报告根据老师下发的要求、当前实现和可复验的运行结果重新撰写，终端截图只用于保留必要的测试证据。`.tex` 是报告的唯一源文件，原 Markdown 草稿已移除。安装 TeX Live 后，可在本目录运行以下命令重新生成全部十份报告：

```powershell
./build_reports.ps1
```

构建脚本会检查缺字与横向越界，并在完成后清理 LaTeX 中间文件，只保留报告源文件与 PDF。

## 常用检查

Lab 2 和 Lab 3 是独立的 CUDA 程序：

```powershell
cd Lab2
New-Item -ItemType Directory build -Force | Out-Null
nvcc -std=c++17 -Xcompiler=/utf-8 main.cu tensor.cu -o build/lab2.exe
./build/lab2.exe

cd ../Lab3
New-Item -ItemType Directory build -Force | Out-Null
nvcc -std=c++17 --extended-lambda -Xcompiler=/utf-8 main.cu tensor.cu -lcublas -lcurand -o build/lab3.exe
./build/lab3.exe
```

Lab 5 的四组测试可以分别运行：

```powershell
cd Lab5
python test_task1_forward.py
python test_task1_backward.py
python test_task2_topo_sort.py
python test_task2_auto_diff.py
```

Lab 6 的优化器实验从主文件启动：

```powershell
cd Lab6
python task1_optimizer.py
```

Lab 4 使用独立构建目录：

```powershell
cmake -S Lab4/src -B Lab4/build
cmake --build Lab4/build --config Release
python -m pytest Lab4/test
```

CMake 会从当前 Python 环境查找 pybind11，并使用本机 CUDA Toolkit，不依赖个人目录或固定显卡架构。

Final Project 的 Task 3 和 Bonus 各自构建自己的 `mytensor` 扩展：

```powershell
cmake -S Final_Project/Task3/src -B Final_Project/Task3/build
cmake --build Final_Project/Task3/build --config Release

cmake -S Final_Project/Bonus/src -B Final_Project/Bonus/build
cmake --build Final_Project/Bonus/build --config Release
```

运行 Python 入口前，需要让对应 `Release` 目录中的 `mytensor` 扩展位于 `PYTHONPATH` 中。不要同时混用 Task 3 与 Bonus 的构建产物。以 Task 3 为例：

```powershell
cd Final_Project/Task3
$env:PYTHONPATH = "$(Resolve-Path build/Release);$PWD"
python check_install.py
python -m pytest mytorch
```

`mytorch` 会在 Windows 上根据 `CUDA_PATH` 注册 CUDA DLL 目录，不再依赖先导入 PyTorch 来碰运气加载运行库。

Final Project 各任务的具体依赖、运行参数与实验结果见对应目录中的匿名报告。
