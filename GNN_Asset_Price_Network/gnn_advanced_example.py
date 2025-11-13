"""
高级GNN资产价格网络建模示例

本程序展示更高级的GNN技术:
1. 图注意力机制(Graph Attention Network, GAT)
2. 时序GNN(Temporal GNN)
3. 多任务学习(价格预测 + 趋势分类)
4. 动态图构建

依赖: numpy, torch, matplotlib, pandas
"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib.pyplot as plt


class GraphAttentionLayer(nn.Module):
    """
    图注意力层(GAT Layer)

    实现多头注意力机制来学习节点间的重要性权重
    """
    def __init__(self, in_features: int, out_features: int, num_heads: int = 4, dropout: float = 0.2):
        super(GraphAttentionLayer, self).__init__()

        self.in_features = in_features
        self.out_features = out_features
        self.num_heads = num_heads
        self.dropout = dropout

        # 多头注意力的权重矩阵
        self.W = nn.Parameter(torch.zeros(size=(num_heads, in_features, out_features)))
        self.a = nn.Parameter(torch.zeros(size=(num_heads, 2 * out_features, 1)))

        self.leakyrelu = nn.LeakyReLU(0.2)
        self.dropout_layer = nn.Dropout(dropout)

        # 初始化参数
        nn.init.xavier_uniform_(self.W.data, gain=1.414)
        nn.init.xavier_uniform_(self.a.data, gain=1.414)

    def forward(self, x: torch.Tensor, adj: torch.Tensor) -> torch.Tensor:
        """
        前向传播

        参数:
            x: 节点特征 [num_nodes, in_features]
            adj: 邻接矩阵 [num_nodes, num_nodes]

        返回:
            输出特征 [num_nodes, out_features]
        """
        num_nodes = x.size(0)
        outputs = []

        # 对每个注意力头进行计算
        for head in range(self.num_heads):
            # 线性变换
            h = torch.mm(x, self.W[head])  # [num_nodes, out_features]

            # 计算注意力系数
            # 拼接每对节点的特征
            a_input = torch.cat([h.repeat(1, num_nodes).view(num_nodes * num_nodes, -1),
                                h.repeat(num_nodes, 1)], dim=1).view(num_nodes, num_nodes, 2 * self.out_features)

            # 计算注意力分数
            e = self.leakyrelu(torch.matmul(a_input, self.a[head]).squeeze(2))  # [num_nodes, num_nodes]

            # 只保留邻接矩阵中存在的边
            zero_vec = -9e15 * torch.ones_like(e)
            attention = torch.where(adj > 0, e, zero_vec)

            # softmax归一化
            attention = F.softmax(attention, dim=1)
            attention = self.dropout_layer(attention)

            # 加权聚合邻居特征
            h_prime = torch.mm(attention, h)
            outputs.append(h_prime)

        # 多头注意力结果的平均
        output = torch.mean(torch.stack(outputs), dim=0)

        return output


class TemporalGNN(nn.Module):
    """
    时序图神经网络

    结合GNN和LSTM来处理时序图数据
    """
    def __init__(self, input_dim: int, hidden_dim: int, output_dim: int,
                 num_heads: int = 4, num_gnn_layers: int = 2, lstm_layers: int = 1):
        super(TemporalGNN, self).__init__()

        self.hidden_dim = hidden_dim
        self.lstm_layers = lstm_layers

        # 图注意力层
        self.gat_layers = nn.ModuleList()
        self.gat_layers.append(GraphAttentionLayer(input_dim, hidden_dim, num_heads))

        for _ in range(num_gnn_layers - 1):
            self.gat_layers.append(GraphAttentionLayer(hidden_dim, hidden_dim, num_heads))

        # LSTM层用于处理时序信息
        self.lstm = nn.LSTM(hidden_dim, hidden_dim, lstm_layers, batch_first=True)

        # 输出层
        self.fc_price = nn.Linear(hidden_dim, output_dim)  # 价格预测
        self.fc_trend = nn.Linear(hidden_dim, 3)  # 趋势分类(上涨/持平/下跌)

        self.dropout = nn.Dropout(0.2)

    def forward(self, x_seq: torch.Tensor, adj: torch.Tensor):
        """
        前向传播

        参数:
            x_seq: 时序节点特征 [seq_len, num_nodes, input_dim]
            adj: 邻接矩阵 [num_nodes, num_nodes]

        返回:
            price_pred: 价格预测 [num_nodes, output_dim]
            trend_pred: 趋势预测 [num_nodes, 3]
        """
        seq_len, num_nodes, _ = x_seq.size()

        # 对每个时间步应用GNN
        gnn_outputs = []
        for t in range(seq_len):
            h = x_seq[t]

            # 通过多层GAT
            for gat in self.gat_layers:
                h = gat(h, adj)
                h = F.elu(h)
                h = self.dropout(h)

            gnn_outputs.append(h)

        # [seq_len, num_nodes, hidden_dim] -> [num_nodes, seq_len, hidden_dim]
        gnn_outputs = torch.stack(gnn_outputs).transpose(0, 1)

        # 通过LSTM处理时序信息
        lstm_out, _ = self.lstm(gnn_outputs)  # [num_nodes, seq_len, hidden_dim]

        # 使用最后一个时间步的输出
        final_output = lstm_out[:, -1, :]  # [num_nodes, hidden_dim]

        # 多任务输出
        price_pred = self.fc_price(final_output)
        trend_pred = self.fc_trend(final_output)

        return price_pred, trend_pred


class DynamicGraphBuilder:
    """
    动态图构建器

    根据不同时间窗口的价格数据动态构建图结构
    """
    def __init__(self, num_assets: int, window_size: int = 20):
        self.num_assets = num_assets
        self.window_size = window_size

    def build_graph(self, prices: np.ndarray, method: str = 'correlation') -> np.ndarray:
        """
        构建图结构

        参数:
            prices: 价格数据 [window_size, num_assets]
            method: 图构建方法 ('correlation', 'granger', 'mi')

        返回:
            邻接矩阵 [num_assets, num_assets]
        """
        if method == 'correlation':
            return self._correlation_graph(prices)
        elif method == 'distance':
            return self._distance_graph(prices)
        else:
            raise ValueError(f"Unknown method: {method}")

    def _correlation_graph(self, prices: np.ndarray, threshold: float = 0.5) -> np.ndarray:
        """基于相关系数构建图"""
        returns = np.diff(prices, axis=0) / (prices[:-1] + 1e-8)
        corr_matrix = np.corrcoef(returns.T)

        # 阈值化
        adj = (np.abs(corr_matrix) > threshold).astype(float)

        # 添加自环
        np.fill_diagonal(adj, 1)

        # 归一化
        return self._normalize_adj(adj)

    def _distance_graph(self, prices: np.ndarray, k: int = 5) -> np.ndarray:
        """基于距离的k-近邻图"""
        # 计算价格向量之间的欧氏距离
        distances = np.zeros((self.num_assets, self.num_assets))

        for i in range(self.num_assets):
            for j in range(i+1, self.num_assets):
                dist = np.linalg.norm(prices[:, i] - prices[:, j])
                distances[i, j] = dist
                distances[j, i] = dist

        # k-近邻
        adj = np.zeros((self.num_assets, self.num_assets))
        for i in range(self.num_assets):
            # 找到k个最近的邻居
            nearest = np.argsort(distances[i])[:k+1]
            adj[i, nearest] = 1

        # 对称化
        adj = (adj + adj.T) / 2
        adj = (adj > 0).astype(float)

        # 添加自环
        np.fill_diagonal(adj, 1)

        return self._normalize_adj(adj)

    @staticmethod
    def _normalize_adj(adj: np.ndarray) -> np.ndarray:
        """对称归一化邻接矩阵"""
        degree = np.sum(adj, axis=1)
        degree_inv_sqrt = np.power(degree, -0.5)
        degree_inv_sqrt[np.isinf(degree_inv_sqrt)] = 0
        D_inv_sqrt = np.diag(degree_inv_sqrt)
        return D_inv_sqrt @ adj @ D_inv_sqrt


def generate_advanced_data(num_assets: int = 10, num_timesteps: int = 500):
    """
    生成更真实的资产价格数据

    包括:
    - 趋势
    - 季节性
    - 噪声
    - 资产间的关联性
    """
    # 设置随机种子
    np.random.seed(42)

    # 生成基础趋势
    time = np.arange(num_timesteps)
    trends = np.random.randn(num_assets, 1) * 0.01

    # 生成季节性成分
    seasonal = np.zeros((num_timesteps, num_assets))
    for i in range(num_assets):
        period = np.random.randint(20, 50)
        amplitude = np.random.uniform(5, 15)
        seasonal[:, i] = amplitude * np.sin(2 * np.pi * time / period)

    # 生成相关的随机游走
    prices = np.zeros((num_timesteps, num_assets))

    # 第一个资产
    prices[0, :] = np.random.uniform(50, 150, num_assets)

    # 创建资产关联矩阵
    correlation_strength = 0.3

    for t in range(1, num_timesteps):
        # 独立噪声
        independent_noise = np.random.randn(num_assets) * 2

        # 共同噪声(产生关联性)
        common_noise = np.random.randn() * 3

        # 更新价格
        for i in range(num_assets):
            returns = (trends[i] +
                      independent_noise[i] +
                      correlation_strength * common_noise)
            prices[t, i] = prices[t-1, i] * (1 + returns / 100)

    # 添加季节性
    prices += seasonal

    return prices


def train_advanced_model():
    """
    训练高级时序GNN模型
    """
    print("=" * 70)
    print("高级GNN资产价格网络建模示例 - 图注意力网络 + 时序模型")
    print("=" * 70)

    # 1. 生成数据
    print("\n[1] 生成高级模拟数据...")
    num_assets = 8
    num_timesteps = 500
    prices = generate_advanced_data(num_assets, num_timesteps)
    print(f"   - 生成价格数据: {prices.shape}")

    # 2. 动态构建图
    print("\n[2] 动态构建资产关系图...")
    graph_builder = DynamicGraphBuilder(num_assets, window_size=50)

    # 使用最近的数据构建图
    recent_prices = prices[-50:]
    adj_matrix = graph_builder.build_graph(recent_prices, method='correlation')
    print(f"   - 邻接矩阵形状: {adj_matrix.shape}")

    # 3. 准备时序数据
    print("\n[3] 准备时序训练数据...")
    seq_len = 10
    X_sequences = []
    y_prices = []
    y_trends = []

    for i in range(seq_len, len(prices) - 1):
        # 输入序列
        seq = prices[i-seq_len:i]

        # 计算统计特征
        features = np.stack([
            seq[-1],  # 当前价格
            np.mean(seq, axis=0),  # 均值
            np.std(seq, axis=0),   # 标准差
        ], axis=1)

        X_sequences.append(features)

        # 价格标签
        y_prices.append(prices[i+1])

        # 趋势标签 (0: 下跌, 1: 持平, 2: 上涨)
        price_change = (prices[i+1] - prices[i]) / (prices[i] + 1e-8)
        trends = np.where(price_change > 0.01, 2,
                         np.where(price_change < -0.01, 0, 1))
        y_trends.append(trends)

    # 转换为tensor
    X_seq = torch.FloatTensor(np.array([X_sequences[0]]))  # 简化示例
    y_price = torch.FloatTensor(np.array([y_prices[0]]))
    y_trend = torch.LongTensor(np.array([y_trends[0]]))
    adj_tensor = torch.FloatTensor(adj_matrix)

    print(f"   - 序列数据形状: {X_seq.shape}")

    # 4. 创建模型
    print("\n[4] 创建时序GNN模型...")
    model = TemporalGNN(
        input_dim=3,
        hidden_dim=32,
        output_dim=1,
        num_heads=4,
        num_gnn_layers=2,
        lstm_layers=1
    )

    total_params = sum(p.numel() for p in model.parameters())
    print(f"   - 模型参数总数: {total_params}")
    print(f"   - 图注意力头数: 4")
    print(f"   - GNN层数: 2")
    print(f"   - LSTM层数: 1")

    # 5. 测试前向传播
    print("\n[5] 测试模型前向传播...")
    with torch.no_grad():
        price_pred, trend_pred = model(X_seq, adj_tensor)
        print(f"   - 价格预测形状: {price_pred.shape}")
        print(f"   - 趋势预测形状: {trend_pred.shape}")
        print(f"   - 价格预测样例: {price_pred[0].numpy()[:3]}")
        print(f"   - 趋势预测样例: {F.softmax(trend_pred[0], dim=-1).numpy()[:3]}")

    print("\n" + "=" * 70)
    print("高级模型创建成功！")
    print("=" * 70)
    print("\n提示: 这是一个高级示例框架，展示了:")
    print("  1. 图注意力机制(GAT)")
    print("  2. 时序图神经网络(Temporal GNN)")
    print("  3. 多任务学习(价格预测 + 趋势分类)")
    print("  4. 动态图构建")
    print("\n在实际应用中，可以:")
    print("  - 使用更大的数据集进行完整训练")
    print("  - 添加更多的特征工程")
    print("  - 实现更复杂的图构建策略")
    print("  - 结合基本面和技术面数据")


if __name__ == "__main__":
    train_advanced_model()
