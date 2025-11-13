"""
图神经网络(GNN)资产价格网络建模示例

本程序演示如何使用图神经网络对资产价格网络进行建模和预测。
资产之间的关系通过图结构表示，节点代表资产，边代表资产间的相关性。

依赖库:
- numpy
- torch
- matplotlib
- pandas
"""

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt
import pandas as pd
from typing import Tuple, List


class GraphConvLayer(nn.Module):
    """
    图卷积层
    实现简单的图卷积操作: H' = σ(A * H * W)
    其中 A 是邻接矩阵, H 是节点特征, W 是权重矩阵
    """
    def __init__(self, in_features: int, out_features: int):
        super(GraphConvLayer, self).__init__()
        self.linear = nn.Linear(in_features, out_features)

    def forward(self, x: torch.Tensor, adj: torch.Tensor) -> torch.Tensor:
        """
        前向传播

        参数:
            x: 节点特征矩阵 [num_nodes, in_features]
            adj: 邻接矩阵 [num_nodes, num_nodes]

        返回:
            输出特征矩阵 [num_nodes, out_features]
        """
        # 图卷积: 聚合邻居节点信息
        x = torch.mm(adj, x)  # 邻接矩阵乘以特征矩阵
        x = self.linear(x)     # 线性变换
        return x


class GNNAssetPriceModel(nn.Module):
    """
    GNN资产价格预测模型
    使用多层图卷积网络来学习资产之间的关系并预测价格
    """
    def __init__(self, input_dim: int, hidden_dim: int, output_dim: int, num_layers: int = 2):
        super(GNNAssetPriceModel, self).__init__()

        self.num_layers = num_layers
        self.conv_layers = nn.ModuleList()

        # 第一层
        self.conv_layers.append(GraphConvLayer(input_dim, hidden_dim))

        # 中间层
        for _ in range(num_layers - 2):
            self.conv_layers.append(GraphConvLayer(hidden_dim, hidden_dim))

        # 输出层
        if num_layers > 1:
            self.conv_layers.append(GraphConvLayer(hidden_dim, output_dim))
        else:
            self.conv_layers[0] = GraphConvLayer(input_dim, output_dim)

        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(0.2)

    def forward(self, x: torch.Tensor, adj: torch.Tensor) -> torch.Tensor:
        """
        前向传播

        参数:
            x: 节点特征 [num_nodes, input_dim]
            adj: 邻接矩阵 [num_nodes, num_nodes]

        返回:
            预测结果 [num_nodes, output_dim]
        """
        for i, conv in enumerate(self.conv_layers[:-1]):
            x = conv(x, adj)
            x = self.relu(x)
            x = self.dropout(x)

        # 最后一层不使用激活函数
        x = self.conv_layers[-1](x, adj)
        return x


class AssetPriceDataGenerator:
    """
    资产价格数据生成器
    生成模拟的资产价格时间序列数据和资产关系图
    """
    def __init__(self, num_assets: int = 10, num_timesteps: int = 100, seed: int = 42):
        self.num_assets = num_assets
        self.num_timesteps = num_timesteps
        np.random.seed(seed)
        torch.manual_seed(seed)

    def generate_price_data(self) -> np.ndarray:
        """
        生成资产价格数据

        返回:
            价格数据矩阵 [num_timesteps, num_assets]
        """
        # 基础价格
        base_prices = np.random.uniform(50, 200, self.num_assets)

        # 生成价格序列（随机游走 + 趋势）
        prices = np.zeros((self.num_timesteps, self.num_assets))
        prices[0] = base_prices

        for t in range(1, self.num_timesteps):
            # 随机变化
            returns = np.random.normal(0.001, 0.02, self.num_assets)
            prices[t] = prices[t-1] * (1 + returns)

        return prices

    def generate_correlation_graph(self, prices: np.ndarray, threshold: float = 0.5) -> np.ndarray:
        """
        基于价格相关性生成资产关系图

        参数:
            prices: 价格数据 [num_timesteps, num_assets]
            threshold: 相关性阈值，超过此值的资产对将被连接

        返回:
            邻接矩阵 [num_assets, num_assets]
        """
        # 计算收益率
        returns = np.diff(prices, axis=0) / prices[:-1]

        # 计算相关性矩阵
        corr_matrix = np.corrcoef(returns.T)

        # 根据阈值生成邻接矩阵
        adj_matrix = (np.abs(corr_matrix) > threshold).astype(float)

        # 添加自环
        np.fill_diagonal(adj_matrix, 1)

        # 归一化邻接矩阵（对称归一化）
        adj_matrix = self.normalize_adjacency(adj_matrix)

        return adj_matrix

    @staticmethod
    def normalize_adjacency(adj: np.ndarray) -> np.ndarray:
        """
        对称归一化邻接矩阵: D^{-1/2} * A * D^{-1/2}
        """
        # 计算度矩阵
        degree = np.sum(adj, axis=1)
        degree_inv_sqrt = np.power(degree, -0.5)
        degree_inv_sqrt[np.isinf(degree_inv_sqrt)] = 0

        # 对称归一化
        D_inv_sqrt = np.diag(degree_inv_sqrt)
        adj_normalized = D_inv_sqrt @ adj @ D_inv_sqrt

        return adj_normalized


def prepare_training_data(prices: np.ndarray,
                         window_size: int = 10,
                         prediction_horizon: int = 1) -> Tuple[List, List]:
    """
    准备训练数据

    参数:
        prices: 价格序列 [num_timesteps, num_assets]
        window_size: 历史窗口大小
        prediction_horizon: 预测步长

    返回:
        特征列表和标签列表
    """
    X, y = [], []

    for i in range(window_size, len(prices) - prediction_horizon):
        # 特征: 过去window_size个时间步的价格和统计特征
        window_prices = prices[i-window_size:i]

        # 计算特征: 均值、标准差、最大值、最小值、当前价格
        features = np.column_stack([
            window_prices[-1],  # 当前价格
            np.mean(window_prices, axis=0),  # 均值
            np.std(window_prices, axis=0),   # 标准差
            np.max(window_prices, axis=0),   # 最大值
            np.min(window_prices, axis=0),   # 最小值
        ])

        # 标签: 未来价格
        label = prices[i + prediction_horizon]

        X.append(features)
        y.append(label)

    return X, y


def train_gnn_model(model: GNNAssetPriceModel,
                   X_train: torch.Tensor,
                   y_train: torch.Tensor,
                   adj_matrix: torch.Tensor,
                   epochs: int = 100,
                   lr: float = 0.01) -> List[float]:
    """
    训练GNN模型

    参数:
        model: GNN模型
        X_train: 训练特征
        y_train: 训练标签
        adj_matrix: 邻接矩阵
        epochs: 训练轮数
        lr: 学习率

    返回:
        训练损失历史
    """
    optimizer = optim.Adam(model.parameters(), lr=lr)
    criterion = nn.MSELoss()

    loss_history = []

    model.train()
    for epoch in range(epochs):
        total_loss = 0

        for i in range(len(X_train)):
            optimizer.zero_grad()

            # 前向传播
            output = model(X_train[i], adj_matrix)

            # 计算损失
            loss = criterion(output.squeeze(), y_train[i])

            # 反向传播
            loss.backward()
            optimizer.step()

            total_loss += loss.item()

        avg_loss = total_loss / len(X_train)
        loss_history.append(avg_loss)

        if (epoch + 1) % 10 == 0:
            print(f'Epoch [{epoch+1}/{epochs}], Loss: {avg_loss:.6f}')

    return loss_history


def evaluate_model(model: GNNAssetPriceModel,
                  X_test: torch.Tensor,
                  y_test: torch.Tensor,
                  adj_matrix: torch.Tensor) -> Tuple[float, np.ndarray, np.ndarray]:
    """
    评估模型性能

    返回:
        MSE损失、预测值、真实值
    """
    model.eval()
    predictions = []
    actuals = []

    with torch.no_grad():
        for i in range(len(X_test)):
            output = model(X_test[i], adj_matrix)
            predictions.append(output.numpy())
            actuals.append(y_test[i].numpy())

    predictions = np.array(predictions)
    actuals = np.array(actuals)

    mse = np.mean((predictions - actuals) ** 2)

    return mse, predictions, actuals


def visualize_results(loss_history: List[float],
                     predictions: np.ndarray,
                     actuals: np.ndarray,
                     asset_names: List[str] = None):
    """
    可视化训练结果和预测效果
    """
    num_assets = predictions.shape[1]

    if asset_names is None:
        asset_names = [f'Asset {i+1}' for i in range(num_assets)]

    # 创建图表
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))

    # 1. 训练损失曲线
    axes[0, 0].plot(loss_history)
    axes[0, 0].set_title('Training Loss Over Epochs', fontsize=12, fontweight='bold')
    axes[0, 0].set_xlabel('Epoch')
    axes[0, 0].set_ylabel('MSE Loss')
    axes[0, 0].grid(True, alpha=0.3)

    # 2. 预测 vs 实际 (选择前3个资产)
    for i in range(min(3, num_assets)):
        axes[0, 1].plot(actuals[:, i], label=f'{asset_names[i]} (Actual)', linestyle='--')
        axes[0, 1].plot(predictions[:, i], label=f'{asset_names[i]} (Predicted)', alpha=0.7)

    axes[0, 1].set_title('Price Prediction vs Actual (First 3 Assets)', fontsize=12, fontweight='bold')
    axes[0, 1].set_xlabel('Time Step')
    axes[0, 1].set_ylabel('Price')
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.3)

    # 3. 预测误差分布
    errors = predictions - actuals
    axes[1, 0].hist(errors.flatten(), bins=50, edgecolor='black', alpha=0.7)
    axes[1, 0].set_title('Prediction Error Distribution', fontsize=12, fontweight='bold')
    axes[1, 0].set_xlabel('Prediction Error')
    axes[1, 0].set_ylabel('Frequency')
    axes[1, 0].grid(True, alpha=0.3)

    # 4. 各资产的平均绝对误差
    mae_per_asset = np.mean(np.abs(errors), axis=0)
    axes[1, 1].bar(range(num_assets), mae_per_asset, edgecolor='black', alpha=0.7)
    axes[1, 1].set_title('Mean Absolute Error per Asset', fontsize=12, fontweight='bold')
    axes[1, 1].set_xlabel('Asset Index')
    axes[1, 1].set_ylabel('MAE')
    axes[1, 1].set_xticks(range(num_assets))
    axes[1, 1].set_xticklabels([f'A{i+1}' for i in range(num_assets)])
    axes[1, 1].grid(True, alpha=0.3, axis='y')

    plt.tight_layout()
    plt.savefig('/home/user/LSTM/GNN_Asset_Price_Network/gnn_results.png', dpi=300, bbox_inches='tight')
    print(f"\n结果图表已保存到: GNN_Asset_Price_Network/gnn_results.png")
    plt.close()


def main():
    """
    主函数：运行完整的GNN资产价格预测流程
    """
    print("=" * 60)
    print("GNN资产价格网络建模示例")
    print("=" * 60)

    # 1. 生成数据
    print("\n[1] 生成模拟资产价格数据...")
    num_assets = 10
    num_timesteps = 200

    data_generator = AssetPriceDataGenerator(num_assets, num_timesteps)
    prices = data_generator.generate_price_data()

    print(f"   - 资产数量: {num_assets}")
    print(f"   - 时间步数: {num_timesteps}")
    print(f"   - 价格数据形状: {prices.shape}")

    # 2. 生成资产关系图
    print("\n[2] 生成资产关系图...")
    adj_matrix = data_generator.generate_correlation_graph(prices, threshold=0.5)
    num_edges = int(np.sum(adj_matrix > 0) - num_assets) // 2  # 减去自环，除以2（无向图）
    print(f"   - 邻接矩阵形状: {adj_matrix.shape}")
    print(f"   - 边的数量: {num_edges}")

    # 3. 准备训练数据
    print("\n[3] 准备训练数据...")
    window_size = 10
    prediction_horizon = 1

    X, y = prepare_training_data(prices, window_size, prediction_horizon)

    # 转换为tensor
    X_tensor = [torch.FloatTensor(x) for x in X]
    y_tensor = [torch.FloatTensor(label) for label in y]
    adj_tensor = torch.FloatTensor(adj_matrix)

    # 划分训练集和测试集
    split_idx = int(len(X_tensor) * 0.8)
    X_train, X_test = X_tensor[:split_idx], X_tensor[split_idx:]
    y_train, y_test = y_tensor[:split_idx], y_tensor[split_idx:]

    print(f"   - 训练样本数: {len(X_train)}")
    print(f"   - 测试样本数: {len(X_test)}")
    print(f"   - 特征维度: {X_train[0].shape}")

    # 4. 创建和训练模型
    print("\n[4] 创建GNN模型...")
    input_dim = X_train[0].shape[1]  # 特征数量
    hidden_dim = 32
    output_dim = 1  # 预测单个时间步的价格
    num_layers = 3

    model = GNNAssetPriceModel(input_dim, hidden_dim, output_dim, num_layers)

    print(f"   - 输入维度: {input_dim}")
    print(f"   - 隐藏层维度: {hidden_dim}")
    print(f"   - 输出维度: {output_dim}")
    print(f"   - 网络层数: {num_layers}")
    print(f"   - 模型参数总数: {sum(p.numel() for p in model.parameters())}")

    print("\n[5] 训练模型...")
    loss_history = train_gnn_model(model, X_train, y_train, adj_tensor, epochs=100, lr=0.01)

    # 5. 评估模型
    print("\n[6] 评估模型...")
    mse, predictions, actuals = evaluate_model(model, X_test, y_test, adj_tensor)

    mae = np.mean(np.abs(predictions - actuals))
    mape = np.mean(np.abs((predictions - actuals) / (actuals + 1e-8))) * 100

    print(f"\n测试集性能:")
    print(f"   - MSE (均方误差): {mse:.4f}")
    print(f"   - MAE (平均绝对误差): {mae:.4f}")
    print(f"   - MAPE (平均绝对百分比误差): {mape:.2f}%")

    # 6. 可视化结果
    print("\n[7] 生成可视化结果...")
    visualize_results(loss_history, predictions.squeeze(), actuals.squeeze())

    # 7. 保存模型
    print("\n[8] 保存模型...")
    model_path = '/home/user/LSTM/GNN_Asset_Price_Network/gnn_model.pth'
    torch.save({
        'model_state_dict': model.state_dict(),
        'adj_matrix': adj_matrix,
        'config': {
            'input_dim': input_dim,
            'hidden_dim': hidden_dim,
            'output_dim': output_dim,
            'num_layers': num_layers,
            'num_assets': num_assets,
        }
    }, model_path)
    print(f"   - 模型已保存到: {model_path}")

    print("\n" + "=" * 60)
    print("训练完成！")
    print("=" * 60)


if __name__ == "__main__":
    main()
