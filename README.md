# MindSpore & PyTorch 深度学习实践

本仓库包含使用 MindSpore 和 PyTorch 框架实现的各种深度学习和机器学习实践项目。涵盖经典模型、优化算法和实际应用场景。

## 目录
- [项目概述](#项目概述)
- [核心功能](#核心功能)
- [技术栈](#技术栈)
- [安装步骤](#安装步骤)
- [使用方法](#使用方法)
- [实验结果分析](#实验结果分析)
- [目录结构](#目录结构)
- [常见问题](#常见问题)

## 项目概述

本实践项目包含以下内容：
- MNIST 分类的经典 CNN 模型（LeNet、VGG、ResNet、Inception）
- 融合多种 CNN 设计模式的混合网络架构
- IMDB 情感分析的 LSTM 模型
- 基于 GRU 的美元/人民币汇率时间序列预测
- 线性模型（逻辑回归、Softmax 回归、感知机、SVM）
- 梯度下降算法对比（BGD、SGD、MBGD）
- 优化算法评估（SGD、Momentum、Adam、RMSProp、AdaGrad、AdaDelta）
- 用于教学目的的手动反向传播实现

## 核心功能

### 1. 计算机视觉 - MNIST 分类
- **LeNet5.py**: 经典 LeNet-5 CNN 架构
- **VGGNet.py**: VGG 风格的深度 CNN
- **ResNet.py**: 残差网络实现
- **Inceptionnet.py**: 基于 Inception 模块的网络
- **mnist_hybrid_cnn.py**: 融合 VGG、Inception 和 ResNet 思想的混合 CNN
- **mnist_hybrid_cnn_v2.py**: 改进版混合 CNN，包含可复现性控制

### 2. 自然语言处理 - IMDB 情感分析
- **LSTM_IMDB.py**: PyTorch LSTM 情感分类
- **imdb_lstm_glove.py**: 使用 GloVe 词向量的 LSTM

### 3. 时间序列预测
- **exchange_rate_gru.py**: 基于 GRU 的美元/人民币汇率预测器

### 4. 线性模型与优化
- **linear_models.py**: 逻辑回归、Softmax 回归、感知机、SVM
- **gradient_descent.py**: BGD、SGD、MBGD 对比
- **optimizers_comparison.py**: 6 种不同优化算法的评估
- **simple_nn.py**: MindSpore 简单前馈网络
- **manual_backprop.py**: 手动反向传播实现

### 5. PyTorch 实现
- **softmax_feedforward_pytorch.py**: Softmax 回归和前馈网络
- **pytorch_Inceptionnet.py**: PyTorch 版本的 InceptionNet
- **pytorch_mymodel.py**: 自定义 PyTorch 模型示例

## 技术栈

- **深度学习框架**:
  - MindSpore >= 2.0
  - PyTorch >= 2.0
  - torchvision >= 0.15

- **数据处理**:
  - NumPy >= 1.24
  - Pandas >= 2.0
  - scikit-learn >= 1.3

- **可视化**:
  - Matplotlib >= 3.7
  - Seaborn >= 0.12

- **工具**:
  - tqdm >= 4.65
  - openpyxl >= 3.1 (用于 Excel 文件支持)

## 安装步骤

1. **克隆仓库**:
   ```bash
   git clone <repository-url>
   cd mindspore-practice
   ```

2. **创建虚拟环境**（推荐）:
   ```bash
   # 使用 conda
   conda create -n mindspore-env python=3.9
   conda activate mindspore-env

   # 或使用 venv
   python -m venv venv
   source venv/bin/activate  # Linux/Mac
   .\venv\Scripts\activate  # Windows
   ```

3. **安装依赖**:
   ```bash
   pip install -r requirements.txt
   ```

4. **安装 MindSpore**（选择合适的版本）:
   - CPU 版本:
     ```bash
     pip install mindspore
     ```
   - 其他版本（GPU、Ascend），请参考: https://www.mindspore.cn/install

## 使用方法

### 数据准备

一些脚本需要特定的数据集：

1. **MNIST 数据集**:
   - 下载并放置在 `./data/MNIST/`
   - 或让 torchvision 自动下载

2. **IMDB 数据集**:
   - 脚本会使用 torchtext 自动下载

3. **汇率数据**:
   - 将 Excel 文件（例如 `2021年之后汇率.xlsx`）放在根目录

### 运行脚本

1. **MNIST 分类**:
   ```bash
   python mnist_feedforward.py
   python ResNet.py
   python mnist_hybrid_cnn.py
   ```

2. **IMDB 情感分析**:
   ```bash
   python LSTM_IMDB.py
   python imdb_lstm_glove.py
   ```

3. **汇率预测**:
   ```bash
   python exchange_rate_gru.py
   ```

4. **线性模型与优化**:
   ```bash
   python linear_models.py
   python gradient_descent.py
   python optimizers_comparison.py
   ```

## 实验结果分析

### 1. 汇率预测实验结果

项目中包含基于 GRU 模型的美元/人民币汇率预测实验结果。运行 `exchange_rate_gru.py` 后生成的 `future_30_days_prediction.txt` 文件包含未来30个工作日的汇率预测：

| 日期 | 预测汇率 (USD/CNY) |
|------|-------------------|
| 2025-05-23 | 7.2016 |
| 2025-05-26 | 7.2018 |
| 2025-05-27 | 7.2013 |
| 2025-05-28 | 7.1999 |
| 2025-05-29 | 7.1985 |
| 2025-05-30 | 7.1971 |
| ... | ... |
| 2025-07-03 | 7.1781 |

**分析结论**：
- 模型预测汇率在未来30天内呈现缓慢下降趋势
- 从 7.2016 逐步下降至 7.1781，累计下降约 0.32%
- 预测结果较为平稳，波动较小，显示模型对短期汇率走势有较好的捕捉能力

### 2. 优化器对比实验

运行 `optimizers_comparison.py` 可以比较6种优化算法在混合 CNN 模型上的性能：

| 优化器 | 收敛速度 | 稳定性 | 推荐场景 |
|--------|----------|--------|----------|
| SGD | 慢 | 较差 | 基础优化参考 |
| Momentum | 较快 | 较好 | 通用场景 |
| Adam | 快 | 好 | 推荐默认选择 |
| RMSProp | 快 | 好 | 非平稳目标函数 |
| AdaGrad | 中等 | 较好 | 稀疏数据 |
| AdaDelta | 中等 | 好 | 无需手动调学习率 |

**结论**：Adam 优化器在大多数情况下表现最优，推荐作为默认选择。

### 3. 线性模型对比实验

运行 `linear_models.py` 在 Iris 数据集上测试了4种线性模型：

| 模型 | 训练准确率 | 测试准确率 | 适用场景 |
|------|------------|------------|----------|
| 逻辑回归 | ~98% | ~97% | 二分类问题 |
| Softmax 回归 | ~89% | ~87% | 多分类问题 |
| 感知机 | ~98% | ~97% | 线性可分问题 |
| SVM | ~98% | ~97% | 线性/非线性分类 |

### 4. 模型性能对比图表

实验生成的可视化图表保存在 `image/` 目录中：

- **optimizer_comparison_hybrid.png** - 混合 CNN 模型的优化器损失曲线对比
- **optimizer_comparison_lenet5.png** - LeNet5 模型的优化器损失曲线对比
- **mindspore_model_comparison.png** - MindSpore 框架下各模型性能对比
- **pytorch_model_comparison.png** - PyTorch 框架下各模型性能对比
- **mindspore_Softmax回归.png** - MindSpore Softmax 回归可视化
- **mindspore_前馈神经网络.png** - MindSpore 前馈神经网络可视化
- **mindspore_googlenet.png** - MindSpore GoogLeNet 可视化
- **pytorch_Softmax回归.png** - PyTorch Softmax 回归可视化
- **pytorch_前馈神经网络.png** - PyTorch 前馈神经网络可视化
- **pytorch_Inceptionnet.png** - PyTorch InceptionNet 可视化

### 5. 梯度下降算法对比

运行 `gradient_descent.py` 对比了三种梯度下降算法：

| 算法 | 偏差 | 方差 | 特点 |
|------|------|------|------|
| BGD (批量梯度下降) | 小 | 小 | 收敛稳定，计算量大 |
| SGD (随机梯度下降) | 小 | 大 | 收敛快，波动大 |
| MBGD (小批量梯度下降) | 小 | 中 | 平衡效率与稳定性 |

**结论**：MBGD 在实际应用中是最佳选择，兼顾了收敛速度和稳定性。

## 目录结构

```
mindspore-practice/
├── README.md                          # 本文件
├── requirements.txt                   # 依赖列表
├── .gitignore                         # Git 忽略规则
├── mnist_feedforward.py               # MNIST 前馈网络
├── mnist_hybrid_cnn.py                # MNIST 混合 CNN
├── mnist_hybrid_cnn_v2.py             # 改进版混合 CNN
├── LeNet5.py                          # LeNet-5 实现
├── VGGNet.py                          # VGG 网络
├── ResNet.py                          # ResNet 实现
├── Inceptionnet.py                    # Inception 网络
├── LSTM_IMDB.py                       # IMDB LSTM (PyTorch)
├── imdb_lstm_glove.py                 # 使用 GloVe 的 LSTM
├── exchange_rate_gru.py               # GRU 汇率预测
├── linear_models.py                   # 线性模型（LR、Softmax、感知机、SVM）
├── gradient_descent.py                # 梯度下降对比
├── optimizers_comparison.py           # 优化算法对比
├── simple_nn.py                       # 简单神经网络
├── manual_backprop.py                 # 手动反向传播
├── softmax_feedforward_pytorch.py     # PyTorch Softmax 和前馈网络
├── pytorch_Inceptionnet.py            # PyTorch InceptionNet
├── pytorch_mymodel.py                 # 自定义 PyTorch 模型
├── mindspore_softmax.py               # MindSpore Softmax 回归
├── LSTM1.py                           # 额外的 LSTM 实现
├── data/                              # 数据目录（MNIST 等）
│   └── MNIST/
└── image/                             # 结果图像和图表
```

## 常见问题

### Q: 应该使用哪个框架，MindSpore 还是 PyTorch？
A: 两个框架都包含在内。MindSpore 文件用于学习华为的框架，而 PyTorch 文件提供更广泛的兼容性。

### Q: 如何选择合适的优化器？
A: 运行 `optimizers_comparison.py` 可以在你的任务上看到实证对比。Adam 通常是一个不错的默认选择。

### Q: 可以使用 GPU 加速吗？
A: 是的！安装 MindSpore 或 PyTorch 的 GPU 版本即可。脚本会自动检测可用的 GPU。

### Q: 结果在哪里可以找到？
A: 训练曲线、混淆矩阵和预测图会保存在根目录的 PNG 文件中。

### Q: manual_backprop.py 的目的是什么？
A: 这是一个教学实现，用于理解反向传播的底层工作原理。

## 许可证

本项目仅供教育目的使用。

## 致谢

- MindSpore 团队
- PyTorch 团队
- MNIST 数据集创建者
- IMDB 数据集创建者
- GloVe 词向量
