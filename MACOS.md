# 论文实验：M 系列 Mac

论文使用以下三个准备好的数据划分，均为 20 个客户端。训练直接读取
`dataset/<目录>/train/0.npz` 至 `19.npz` 及对应的 `test` 文件，无需重新生成数据。

| 论文名称 | 仓库目录 | 类别 / 通道数 | Dirichlet 参数 | 测试样本数 |
| --- | --- | --- | --- | --- |
| UO | `uo_medium` | 5 / 2 | 0.25 | 8640 |
| HUST | `hust_balanced_medium` | 4 / 1 | 0.40 | 7712 |
| PU | `pu` | 4 / 1 | 0.05 | 29760 |

其中 HUST 必须使用 `hust_balanced_medium`。普通 `hust` 是另一种划分。

## 安装和检查

使用 macOS 12.3 或更新版本，在原生 arm64 终端使用 Python 3.11 或 3.12；如果需要安装，可使用
`brew install python@3.12`。然后从仓库根目录运行：

```bash
bash setup_macos.sh
bash run_paper_macos.sh --mode check
```

安装脚本创建独立的 `.venv-macos`，使用 PyTorch 2.5.1 / torchvision 0.20.1
的配套 macOS 版本。安装命令见 [PyTorch 官方历史版本说明](https://pytorch.org/get-started/previous-versions/#v251)。
论文运行依赖列于 `requirements-macos.txt`。数据检查会核对所有 120 个训练和测试文件、
输入形状、类别范围、信号有限性及论文测试样本总数。

## 试跑与论文配置

先对 UO 进行短程试跑，确认本机环境可以完成训练与结果保存：

```bash
bash run_paper_macos.sh --dataset uo --mode smoke
```

`auto` 会使用可用的 GPU，在 M 系列 Mac 上选择 MPS；MPS 不可用时使用 CPU。
也可显式添加 `--device cpu`。启动脚本按 [PyTorch MPS 说明](https://docs.pytorch.org/docs/stable/notes/mps.html)
启用未支持算子的 CPU 回退。此设置不改变批量大小或论文数据划分。

按论文配置依次运行三个数据集的主方法：

```bash
bash run_paper_macos.sh --mode paper
```

共同设置为 CNN1D、SGD、学习率 0.001、本地训练 1 轮、参与率 0.2、
通信轮数参数 5000、每 10 轮评估一次、相似度系数 3.0、冲突阈值 0。
UO / HUST 的批量大小为 128、历史系数为 0.6；PU 分别为 512 和 0.8。
`smoke` 模式使用相同数据和批量大小，将轮数参数缩短为 2，并每轮评估。
现有训练循环包含第 0 轮，轮数参数沿用原仓库的解释。

主比较与消融方法可通过 `--algorithm` 选择，例如：

```bash
bash run_paper_macos.sh --dataset hust --mode paper --algorithm FedAvg FedProx MOON FedProto FedSimGHHistNoSize
bash run_paper_macos.sh --dataset pu --mode paper --algorithm FedAvgSimNormNoSize FedAvgSimNormHistNoSize FedGH FedSimGH FedSimGHHistNoSize
bash run_paper_macos.sh --dataset hust --mode paper --algorithm FedSimGHHistRawNoSize
```

FedProx 的 `mu=0.01`、MOON 的 `mu=1.0,tau=1.0` 沿用仓库现有严格 PU 比较脚本；
论文未单独报告这些基线参数在每个数据集上的取值。
组件消融中，PU 的 FedSimNorm 系列使用相似度系数 4.0，
UO 的 FedSimNorm-Hist 使用历史系数 0.8，按论文表 4 的说明设置。
参数分析可使用 `--sim-tau`、`--history-lambda`、`--join-ratio` 和 `--rounds`。
添加 `--dry-run` 可以仅检查数据并显示命令。

结果写入仓库的 `results/`，模型写入 `system/models/`；结果名称包含模式与时间，
便于区分短程检查和完整实验。跨硬件训练的数值和随机采样轨迹可能不同，
短程试跑用于验证可运行性，不能替代论文完整实验。
