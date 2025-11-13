# 快速开始指南

## 5分钟快速上手

### 第一步：安装依赖

```bash
cd GNN_Asset_Price_Network
pip install -r requirements.txt
```

### 第二步：运行基础示例

```bash
python gnn_asset_price_model.py
```

程序将自动完成以下操作：
1. ✓ 生成10个资产的模拟价格数据(200个时间步)
2. ✓ 构建资产关系图网络
3. ✓ 训练GNN模型(100轮)
4. ✓ 评估并输出性能指标
5. ✓ 生成可视化图表 `gnn_results.png`

**预期输出:**
```
============================================================
GNN资产价格网络建模示例
============================================================

[1] 生成模拟资产价格数据...
   - 资产数量: 10
   - 时间步数: 200
   - 价格数据形状: (200, 10)

[2] 生成资产关系图...
   - 邻接矩阵形状: (10, 10)
   - 边的数量: 25

[3] 准备训练数据...
   - 训练样本数: 152
   - 测试样本数: 38
   - 特征维度: torch.Size([10, 5])

[4] 创建GNN模型...
   - 输入维度: 5
   - 隐藏层维度: 32
   - 输出维度: 1
   - 网络层数: 3
   - 模型参数总数: 2146

[5] 训练模型...
Epoch [10/100], Loss: 5.234567
Epoch [20/100], Loss: 3.456789
...
Epoch [100/100], Loss: 1.234567

[6] 评估模型...
测试集性能:
   - MSE (均方误差): 2.3456
   - MAE (平均绝对误差): 1.2345
   - MAPE (平均绝对百分比误差): 1.23%

[7] 生成可视化结果...
   - 结果图表已保存到: GNN_Asset_Price_Network/gnn_results.png

[8] 保存模型...
   - 模型已保存到: GNN_Asset_Price_Network/gnn_model.pth

============================================================
训练完成！
============================================================
```

### 第三步：查看结果

打开生成的 `gnn_results.png` 查看:
- **左上**: 训练损失曲线
- **右上**: 预测vs实际价格对比(前3个资产)
- **左下**: 预测误差分布直方图
- **右下**: 各资产的平均绝对误差

---

## 运行高级示例

体验图注意力网络(GAT)和时序GNN:

```bash
python gnn_advanced_example.py
```

这将展示：
- ✨ 多头图注意力机制
- ⏰ 时序图神经网络(GNN + LSTM)
- 🎯 多任务学习(价格预测 + 趋势分类)
- 📊 动态图构建

---

## 自定义配置

在 `gnn_asset_price_model.py` 的 `main()` 函数中修改参数:

```python
# 调整资产数量和时间步数
num_assets = 20          # 改为20个资产
num_timesteps = 500      # 改为500个时间步

# 调整模型架构
hidden_dim = 64          # 增加隐藏层维度
num_layers = 4           # 增加网络层数

# 调整训练参数
epochs = 200             # 增加训练轮数
lr = 0.001               # 降低学习率
```

---

## 使用真实数据

### 方法1: 使用yfinance下载股票数据

```python
import yfinance as yf

# 定义股票代码
tickers = ['AAPL', 'GOOGL', 'MSFT', 'AMZN', 'TSLA', 'JPM', 'V', 'WMT', 'PG', 'JNJ']

# 下载历史数据
data = yf.download(tickers, start='2020-01-01', end='2023-12-31')
prices = data['Close'].values

# 替换 generate_price_data() 的返回值
# prices = data_generator.generate_price_data()
```

### 方法2: 从CSV文件加载

```python
import pandas as pd

# 读取CSV文件 (假设每列是一个资产的价格)
df = pd.read_csv('asset_prices.csv')
prices = df.values

# 确保数据格式为 [num_timesteps, num_assets]
print(f"价格数据形状: {prices.shape}")
```

---

## 常见问题

### Q1: 训练很慢怎么办?
- 减少资产数量(`num_assets`)
- 减少时间步数(`num_timesteps`)
- 减少训练轮数(`epochs`)
- 使用GPU加速

### Q2: 如何提高预测精度?
- 增加训练数据量
- 增加模型复杂度(更多层、更大隐藏维度)
- 添加更多特征(技术指标等)
- 调整超参数(学习率、dropout等)

### Q3: 如何保存和加载模型?
模型在训练后会自动保存为 `gnn_model.pth`

加载模型:
```python
checkpoint = torch.load('gnn_model.pth')
model = GNNAssetPriceModel(**checkpoint['config'])
model.load_state_dict(checkpoint['model_state_dict'])
adj_matrix = checkpoint['adj_matrix']
```

### Q4: 如何进行实时预测?
```python
# 准备最新的数据
latest_prices = prices[-window_size:]
features = prepare_features(latest_prices)

# 预测
model.eval()
with torch.no_grad():
    prediction = model(features, adj_matrix)

print(f"预测的下一时刻价格: {prediction}")
```

---

## 下一步

- 📖 阅读 `README.md` 了解详细原理
- 🔬 查看 `gnn_advanced_example.py` 学习高级技术
- 📊 尝试使用真实的金融数据
- 🛠️ 根据你的需求定制模型

---

## 技术支持

遇到问题？
1. 检查依赖是否正确安装
2. 确保Python版本 >= 3.7
3. 查看错误信息并搜索解决方案
4. 参考项目的issue和文档

祝你使用愉快！🚀
