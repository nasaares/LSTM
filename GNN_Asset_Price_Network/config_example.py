"""
GNN模型配置示例

展示如何通过配置文件自定义模型参数
"""

# ============== 数据配置 ==============
DATA_CONFIG = {
    # 资产数量
    'num_assets': 10,

    # 时间序列长度
    'num_timesteps': 200,

    # 历史窗口大小
    'window_size': 10,

    # 预测步长
    'prediction_horizon': 1,

    # 训练/测试集划分比例
    'train_ratio': 0.8,

    # 随机种子
    'random_seed': 42,
}


# ============== 图构建配置 ==============
GRAPH_CONFIG = {
    # 相关性阈值(用于构建边)
    'correlation_threshold': 0.5,

    # 图构建方法: 'correlation', 'distance', 'dynamic'
    'method': 'correlation',

    # 是否使用动态图(每个时间步重新构建)
    'dynamic_graph': False,

    # k近邻参数(当method='distance'时使用)
    'k_neighbors': 5,
}


# ============== 模型配置 ==============
MODEL_CONFIG = {
    # 输入特征维度(会根据特征工程自动计算)
    'input_dim': None,  # 自动计算

    # 隐藏层维度
    'hidden_dim': 32,

    # 输出维度
    'output_dim': 1,

    # GNN层数
    'num_layers': 3,

    # Dropout率
    'dropout': 0.2,

    # 激活函数: 'relu', 'elu', 'leaky_relu'
    'activation': 'relu',
}


# ============== 训练配置 ==============
TRAINING_CONFIG = {
    # 训练轮数
    'epochs': 100,

    # 学习率
    'learning_rate': 0.01,

    # 批次大小
    'batch_size': 32,

    # 优化器: 'adam', 'sgd', 'rmsprop'
    'optimizer': 'adam',

    # 损失函数: 'mse', 'mae', 'huber'
    'loss_function': 'mse',

    # 学习率衰减
    'lr_decay': 0.95,

    # 学习率衰减步长
    'lr_decay_step': 20,

    # 早停patience
    'early_stopping_patience': 20,

    # 权重衰减(L2正则化)
    'weight_decay': 1e-4,
}


# ============== 特征工程配置 ==============
FEATURE_CONFIG = {
    # 使用的特征类型
    'features': [
        'current_price',    # 当前价格
        'mean',            # 均值
        'std',             # 标准差
        'max',             # 最大值
        'min',             # 最小值
        # 'momentum',      # 动量
        # 'rsi',           # RSI指标
        # 'macd',          # MACD指标
    ],

    # 是否进行数据归一化
    'normalize': True,

    # 归一化方法: 'minmax', 'zscore'
    'normalization_method': 'zscore',
}


# ============== 可视化配置 ==============
VISUALIZATION_CONFIG = {
    # 是否生成可视化
    'enable': True,

    # 图表保存路径
    'save_path': 'gnn_results.png',

    # 图表DPI
    'dpi': 300,

    # 显示的资产数量(预测对比图)
    'num_assets_to_show': 3,

    # 图表样式
    'style': 'default',  # 'default', 'seaborn', 'ggplot'
}


# ============== 高级配置 ==============
ADVANCED_CONFIG = {
    # 是否使用GPU
    'use_gpu': False,

    # GPU设备ID
    'gpu_device': 0,

    # 是否使用混合精度训练
    'mixed_precision': False,

    # 日志级别: 'info', 'debug', 'warning'
    'log_level': 'info',

    # 模型保存路径
    'model_save_path': 'gnn_model.pth',

    # 是否保存检查点
    'save_checkpoints': True,

    # 检查点保存间隔(轮数)
    'checkpoint_interval': 50,
}


# ============== 实验配置示例 ==============

# 配置1: 小规模快速实验
QUICK_EXPERIMENT = {
    'data': {
        **DATA_CONFIG,
        'num_assets': 5,
        'num_timesteps': 100,
    },
    'model': {
        **MODEL_CONFIG,
        'hidden_dim': 16,
        'num_layers': 2,
    },
    'training': {
        **TRAINING_CONFIG,
        'epochs': 50,
        'learning_rate': 0.02,
    }
}


# 配置2: 大规模精确实验
FULL_EXPERIMENT = {
    'data': {
        **DATA_CONFIG,
        'num_assets': 50,
        'num_timesteps': 1000,
        'window_size': 20,
    },
    'model': {
        **MODEL_CONFIG,
        'hidden_dim': 128,
        'num_layers': 4,
        'dropout': 0.3,
    },
    'training': {
        **TRAINING_CONFIG,
        'epochs': 500,
        'learning_rate': 0.001,
        'batch_size': 64,
    }
}


# 配置3: 高频交易场景
HIGH_FREQUENCY_CONFIG = {
    'data': {
        **DATA_CONFIG,
        'num_timesteps': 10000,
        'window_size': 5,
        'prediction_horizon': 1,
    },
    'graph': {
        **GRAPH_CONFIG,
        'dynamic_graph': True,  # 使用动态图
    },
    'model': {
        **MODEL_CONFIG,
        'hidden_dim': 64,
        'num_layers': 2,
    },
    'training': {
        **TRAINING_CONFIG,
        'epochs': 200,
        'learning_rate': 0.005,
    }
}


def get_config(config_name='default'):
    """
    获取配置

    参数:
        config_name: 配置名称
            - 'default': 默认配置
            - 'quick': 快速实验配置
            - 'full': 完整实验配置
            - 'high_freq': 高频交易配置

    返回:
        配置字典
    """
    configs = {
        'default': {
            'data': DATA_CONFIG,
            'graph': GRAPH_CONFIG,
            'model': MODEL_CONFIG,
            'training': TRAINING_CONFIG,
            'feature': FEATURE_CONFIG,
            'visualization': VISUALIZATION_CONFIG,
            'advanced': ADVANCED_CONFIG,
        },
        'quick': QUICK_EXPERIMENT,
        'full': FULL_EXPERIMENT,
        'high_freq': HIGH_FREQUENCY_CONFIG,
    }

    if config_name not in configs:
        raise ValueError(f"Unknown config: {config_name}")

    return configs[config_name]


def print_config(config):
    """打印配置信息"""
    print("=" * 60)
    print("模型配置")
    print("=" * 60)

    for section, params in config.items():
        print(f"\n[{section.upper()}]")
        for key, value in params.items():
            print(f"  {key}: {value}")


if __name__ == "__main__":
    # 示例: 打印默认配置
    config = get_config('default')
    print_config(config)

    print("\n" + "=" * 60)
    print("可用配置:")
    print("  - 'default': 默认配置")
    print("  - 'quick': 快速实验(5资产, 100时间步, 50轮)")
    print("  - 'full': 完整实验(50资产, 1000时间步, 500轮)")
    print("  - 'high_freq': 高频交易(10000时间步, 动态图)")
    print("=" * 60)
