import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from sklearn.preprocessing import MinMaxScaler
from torch.utils.data import DataLoader, TensorDataset
import random
import os

# 设置随机种子，保证可复现
def set_seed(seed=42):
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)

set_seed(100)

# 1. 读取数据
data = pd.read_excel("2021年之后汇率.xlsx")
data = data[['Date', 'USD/CNY']]
data['Date'] = pd.to_datetime(data['Date'])
data = data.sort_values('Date')
rates = data['USD/CNY'].values.reshape(-1, 1)

# 2. 数据归一化
scaler = MinMaxScaler()
rates_scaled = scaler.fit_transform(rates)

# 3. 构造序列数据
def create_sequences(data, seq_len=10):
    xs, ys = [], []
    for i in range(len(data) - seq_len):
        x = data[i:i + seq_len]
        y = data[i + seq_len]
        xs.append(x)
        ys.append(y)
    return np.array(xs), np.array(ys)

SEQ_LEN = 10
X, y = create_sequences(rates_scaled, SEQ_LEN)

# 4. 划分训练集和测试集（80%训练）
train_size = int(len(X) * 0.8)
X_train, X_test = X[:train_size], X[train_size:]
y_train, y_test = y[:train_size], y[train_size:]

X_train_tensor = torch.tensor(X_train, dtype=torch.float32)
y_train_tensor = torch.tensor(y_train, dtype=torch.float32)
X_test_tensor = torch.tensor(X_test, dtype=torch.float32)
y_test_tensor = torch.tensor(y_test, dtype=torch.float32)

train_loader = DataLoader(TensorDataset(X_train_tensor, y_train_tensor), batch_size=32, shuffle=True)

# 5. 定义 GRU 模型
class GRUNet(nn.Module):
    def __init__(self, input_size=1, hidden_size=64, num_layers=2, output_size=1, dropout=0.2):
        super(GRUNet, self).__init__()
        self.gru = nn.GRU(input_size, hidden_size, num_layers, batch_first=True, dropout=dropout)
        self.fc = nn.Linear(hidden_size, output_size)

    def forward(self, x):
        out, _ = self.gru(x)
        out = self.fc(out[:, -1, :])  # 取最后时间步的输出
        return out

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = GRUNet().to(device)
loss_fn = nn.MSELoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

# 6. 训练模型函数
def train_model(model, train_loader, epochs=500):
    model.train()
    for epoch in range(epochs):
        epoch_loss = 0
        for batch_x, batch_y in train_loader:
            batch_x = batch_x.to(device)
            batch_y = batch_y.to(device)

            output = model(batch_x)
            loss = loss_fn(output, batch_y)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()

        if epoch % 20 == 0:
            print(f"Epoch {epoch}, Avg Loss: {epoch_loss / len(train_loader):.6f}")

train_model(model, train_loader, epochs=300)

# 7. 预测函数和绘图
def plot_predictions(true_data, predicted_data, title):
    plt.figure(figsize=(12, 5))
    plt.plot(true_data, label='True', color='blue')
    plt.plot(predicted_data, label='Predicted', color='red')
    plt.title(title)
    plt.xlabel('Time')
    plt.ylabel('Exchange Rate')
    plt.legend()
    plt.grid(True)
    plt.savefig('USD_CNY汇率测试集预测图.png')
    plt.show()

model.eval()
with torch.no_grad():
    train_pred = model(X_train_tensor.to(device)).cpu().numpy()
    test_pred = model(X_test_tensor.to(device)).cpu().numpy()

# 反归一化
train_pred = scaler.inverse_transform(train_pred)
train_true = scaler.inverse_transform(y_train_tensor.numpy())
test_pred = scaler.inverse_transform(test_pred)
test_true = scaler.inverse_transform(y_test_tensor.numpy())

plot_predictions(train_true, train_pred, "Train Set Prediction")
plot_predictions(test_true, test_pred, "Test Set Prediction")

# 8. 预测未来30天
def predict_future(model, last_seq, days=30):
    future_preds = []
    seq = last_seq.copy()
    with torch.no_grad():
        for _ in range(days):
            input_seq = torch.tensor(seq.reshape(1, SEQ_LEN, 1), dtype=torch.float32).to(device)
            pred = model(input_seq).cpu().numpy()
            future_preds.append(pred[0])
            seq = np.append(seq[1:], pred, axis=0)
    return np.array(future_preds)

future_preds_scaled = predict_future(model, X[-1], days=30)
future_preds = scaler.inverse_transform(future_preds_scaled)

# 9. 保存未来预测
last_date = data['Date'].iloc[-1]
future_dates = pd.date_range(last_date + pd.Timedelta(days=1), periods=30, freq='B')  # 工作日预测
future_df = pd.DataFrame({'Date': future_dates, 'Predicted USD/CNY': future_preds.flatten()})
future_df.to_csv("future_30_days_prediction.txt", index=False, float_format="%.4f", sep='\t')

print("未来30天预测结果已保存至 future_30_days_prediction.txt")
