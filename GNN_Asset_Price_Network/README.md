# GNN资产价格网络建模示例

## 项目简介

本项目演示如何使用图神经网络(Graph Neural Network, GNN)对资产价格网络进行建模和预测。通过将资产及其相关性建模为图结构，GNN能够捕捉资产之间的复杂关系，从而实现更准确的价格预测。

## 核心概念

### 1. 图表示
- **节点(Nodes)**: 代表不同的资产(股票、债券、商品等)
- **边(Edges)**: 代表资产之间的相关性(基于历史价格相关系数)
- **节点特征**: 资产的历史价格、统计特征等

### 2. 图卷积网络(GCN)
图卷积操作通过聚合邻居节点的信息来更新节点表示:
```
H' = σ(Â * H * W)
```
其中:
- `Â`: 归一化的邻接矩阵
- `H`: 节点特征矩阵
- `W`: 可学习的权重矩阵
- `σ`: 激活函数

### 3. 模型架构
```
输入特征 (价格、统计量)
    ↓
图卷积层 1
    ↓
ReLU + Dropout
    ↓
图卷积层 2
    ↓
ReLU + Dropout
    ↓
图卷积层 3 (输出层)
    ↓
价格预测
```

## 文件结构

```
GNN_Asset_Price_Network/
├── README.md                    # 项目说明文档
├── requirements.txt             # Python依赖列表
├── gnn_asset_price_model.py    # 主程序文件
├── gnn_results.png             # 可视化结果(运行后生成)
└── gnn_model.pth               # 训练好的模型(运行后生成)
```

## 安装依赖

```bash
pip install -r requirements.txt
```

## 使用方法

### 1. 运行基本示例

```bash
cd GNN_Asset_Price_Network
python gnn_asset_price_model.py
```

程序将执行以下步骤:
1. 生成模拟的资产价格数据(10个资产，200个时间步)
2. 基于价格相关性构建资产关系图
3. 准备训练数据(使用滑动窗口方法)
4. 创建并训练GNN模型
5. 评估模型性能
6. 生成可视化结果并保存

### 2. 输出结果

程序运行后将生成:
- **gnn_results.png**: 包含4个子图的可视化结果
  - 训练损失曲线
  - 预测vs实际价格对比
  - 预测误差分布
  - 各资产的平均绝对误差

- **gnn_model.pth**: 训练好的模型文件

### 3. 模型性能指标

- **MSE (均方误差)**: 预测值与真实值差的平方的平均值
- **MAE (平均绝对误差)**: 预测值与真实值差的绝对值的平均值
- **MAPE (平均绝对百分比误差)**: 预测误差占真实值的百分比

## 代码结构说明

### 主要类

#### 1. GraphConvLayer
图卷积层的实现，负责聚合邻居节点信息。

```python
class GraphConvLayer(nn.Module):
    def __init__(self, in_features, out_features)
    def forward(self, x, adj)
```

#### 2. GNNAssetPriceModel
完整的GNN模型，包含多层图卷积层。

```python
class GNNAssetPriceModel(nn.Module):
    def __init__(self, input_dim, hidden_dim, output_dim, num_layers)
    def forward(self, x, adj)
```

#### 3. AssetPriceDataGenerator
数据生成器，用于创建模拟的资产价格数据和关系图。

```python
class AssetPriceDataGenerator:
    def generate_price_data()
    def generate_correlation_graph()
    def normalize_adjacency()
```

### 主要函数

- `prepare_training_data()`: 准备训练数据，创建滑动窗口特征
- `train_gnn_model()`: 训练GNN模型
- `evaluate_model()`: 评估模型性能
- `visualize_results()`: 可视化训练结果

## 参数配置

可以在`main()`函数中调整以下参数:

```python
# 数据参数
num_assets = 10          # 资产数量
num_timesteps = 200      # 时间步数
window_size = 10         # 历史窗口大小
prediction_horizon = 1   # 预测步长

# 模型参数
input_dim = 5            # 输入特征维度(自动计算)
hidden_dim = 32          # 隐藏层维度
output_dim = 1           # 输出维度
num_layers = 3           # GNN层数

# 训练参数
epochs = 100             # 训练轮数
lr = 0.01                # 学习率
```

## 扩展应用

### 1. 使用真实数据

可以替换数据生成部分，使用真实的股票价格数据:

```python
import yfinance as yf

# 下载股票数据
tickers = ['AAPL', 'GOOGL', 'MSFT', 'AMZN', 'TSLA']
data = yf.download(tickers, start='2020-01-01', end='2023-12-31')
prices = data['Close'].values
```

### 2. 改进图结构

- 使用更复杂的边权重(如动态相关性)
- 添加多种类型的边(行业关系、地理位置等)
- 使用注意力机制(Graph Attention Network)

### 3. 增强特征

- 技术指标(MACD, RSI, 布林带等)
- 成交量信息
- 基本面数据
- 市场情绪指标

### 4. 多步预测

修改模型输出层，实现多时间步的价格预测。

## 技术优势

1. **关系建模**: GNN能够显式建模资产之间的关系
2. **信息传播**: 通过图卷积，相关资产的信息可以相互传播
3. **可解释性**: 可以通过分析图结构理解资产关系
4. **扩展性**: 易于添加新的资产或关系类型

## 注意事项

1. 本示例使用模拟数据，实际应用需要使用真实市场数据
2. 金融市场预测具有高度不确定性，模型结果仅供参考
3. 实际交易前应进行充分的回测和风险评估
4. 建议结合其他分析方法(基本面、技术面)综合判断

## 参考文献

1. Kipf, T. N., & Welling, M. (2016). Semi-supervised classification with graph convolutional networks.
2. Hamilton, W. L. (2020). Graph representation learning. Synthesis Lectures on Artificial Intelligence and Machine Learning.
3. Feng, F., et al. (2019). Temporal relational ranking for stock prediction. ACM Transactions on Information Systems.

## 许可证

本项目仅供学习和研究使用。

## 联系方式

如有问题或建议，欢迎提issue或PR。
