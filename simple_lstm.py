"""
简单的LSTM模型示例
用于时间序列预测
"""

import numpy as np
import matplotlib.pyplot as plt
from keras.models import Sequential
from keras.layers import LSTM, Dense
from sklearn.preprocessing import MinMaxScaler

# 设置随机种子，保证结果可复现
np.random.seed(42)


def generate_sine_wave(n_steps=1000):
    """生成正弦波数据用于演示"""
    x = np.linspace(0, 50, n_steps)
    y = np.sin(x) + np.random.normal(0, 0.1, n_steps)
    return y.reshape(-1, 1)


def create_sequences(data, seq_length):
    """
    将时间序列数据转换为监督学习格式

    参数:
        data: 输入数据
        seq_length: 序列长度（时间步数）

    返回:
        X: 输入序列
        y: 目标值
    """
    X, y = [], []
    for i in range(len(data) - seq_length):
        X.append(data[i:i + seq_length])
        y.append(data[i + seq_length])
    return np.array(X), np.array(y)


def build_lstm_model(seq_length, n_features=1):
    """
    构建LSTM模型

    参数:
        seq_length: 序列长度
        n_features: 特征数量

    返回:
        编译后的模型
    """
    model = Sequential([
        LSTM(50, activation='relu', input_shape=(seq_length, n_features)),
        Dense(1)
    ])

    model.compile(optimizer='adam', loss='mse', metrics=['mae'])
    return model


def main():
    # 1. 生成数据
    print("=" * 50)
    print("1. 生成训练数据")
    print("=" * 50)
    data = generate_sine_wave(1000)

    # 2. 数据归一化
    scaler = MinMaxScaler(feature_range=(0, 1))
    data_scaled = scaler.fit_transform(data)

    # 3. 划分训练集和测试集
    train_size = int(len(data_scaled) * 0.8)
    train_data = data_scaled[:train_size]
    test_data = data_scaled[train_size:]

    # 4. 创建序列数据
    seq_length = 10  # 使用前10个时间步预测下一个值
    X_train, y_train = create_sequences(train_data, seq_length)
    X_test, y_test = create_sequences(test_data, seq_length)

    print(f"训练集形状: X={X_train.shape}, y={y_train.shape}")
    print(f"测试集形状: X={X_test.shape}, y={y_test.shape}")

    # 5. 构建并训练LSTM模型
    print("\n" + "=" * 50)
    print("2. 构建并训练LSTM模型")
    print("=" * 50)
    model = build_lstm_model(seq_length)
    model.summary()

    # 训练模型
    history = model.fit(
        X_train, y_train,
        epochs=50,
        batch_size=32,
        validation_split=0.1,
        verbose=1
    )

    # 6. 模型预测
    print("\n" + "=" * 50)
    print("3. 模型预测")
    print("=" * 50)
    train_predict = model.predict(X_train)
    test_predict = model.predict(X_test)

    # 逆归一化
    train_predict = scaler.inverse_transform(train_predict)
    test_predict = scaler.inverse_transform(test_predict)
    y_train_actual = scaler.inverse_transform(y_train)
    y_test_actual = scaler.inverse_transform(y_test)

    # 7. 可视化结果
    print("\n" + "=" * 50)
    print("4. 可视化预测结果")
    print("=" * 50)

    # 绘制训练历史
    plt.figure(figsize=(15, 10))

    # 子图1: 损失曲线
    plt.subplot(2, 2, 1)
    plt.plot(history.history['loss'], label='训练损失')
    plt.plot(history.history['val_loss'], label='验证损失')
    plt.title('模型损失')
    plt.xlabel('训练轮次')
    plt.ylabel('损失')
    plt.legend()
    plt.grid(True)

    # 子图2: 训练集预测
    plt.subplot(2, 2, 2)
    plt.plot(y_train_actual[:200], label='真实值', alpha=0.7)
    plt.plot(train_predict[:200], label='预测值', alpha=0.7)
    plt.title('训练集预测结果（前200个点）')
    plt.xlabel('时间步')
    plt.ylabel('值')
    plt.legend()
    plt.grid(True)

    # 子图3: 测试集预测
    plt.subplot(2, 2, 3)
    plt.plot(y_test_actual, label='真实值', alpha=0.7)
    plt.plot(test_predict, label='预测值', alpha=0.7)
    plt.title('测试集预测结果')
    plt.xlabel('时间步')
    plt.ylabel('值')
    plt.legend()
    plt.grid(True)

    # 子图4: 预测误差
    plt.subplot(2, 2, 4)
    test_error = y_test_actual - test_predict
    plt.plot(test_error)
    plt.title('测试集预测误差')
    plt.xlabel('时间步')
    plt.ylabel('误差')
    plt.axhline(y=0, color='r', linestyle='--', alpha=0.5)
    plt.grid(True)

    plt.tight_layout()
    plt.savefig('simple_lstm_results.png', dpi=300, bbox_inches='tight')
    print("结果图已保存为 'simple_lstm_results.png'")
    plt.show()

    # 8. 评估模型性能
    from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

    train_rmse = np.sqrt(mean_squared_error(y_train_actual, train_predict))
    test_rmse = np.sqrt(mean_squared_error(y_test_actual, test_predict))
    test_mae = mean_absolute_error(y_test_actual, test_predict)
    test_r2 = r2_score(y_test_actual, test_predict)

    print("\n" + "=" * 50)
    print("5. 模型性能评估")
    print("=" * 50)
    print(f"训练集 RMSE: {train_rmse:.4f}")
    print(f"测试集 RMSE: {test_rmse:.4f}")
    print(f"测试集 MAE:  {test_mae:.4f}")
    print(f"测试集 R²:   {test_r2:.4f}")
    print("=" * 50)


if __name__ == "__main__":
    main()
