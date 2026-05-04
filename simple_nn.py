import numpy as np
import mindspore as ms
from mindspore import nn, Tensor, ops
from mindspore.nn import WithLossCell, TrainOneStepCell

# 生成简单数据集（二分类）
np.random.seed(0)
X = np.r_[np.random.randn(20, 2) - [1, 1], np.random.randn(20, 2) + [1, 1]].astype(np.float32)
y = np.array([0]*20 + [1]*20, dtype=np.float32).reshape(-1, 1)

# 转换为MindSpore Tensor
X_train = Tensor(X)
y_train = Tensor(y)

# 定义神经网络结构
class SimpleNN(nn.Cell):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Dense(2, 5, activation='relu')  # 隐藏层：2输入，5个神经元
        self.fc2 = nn.Dense(5, 1, activation='sigmoid')  # 输出层：二分类

    def construct(self, x):
        x = self.fc1(x)
        return self.fc2(x)

# 初始化模型
net = SimpleNN()

# 定义损失函数和优化器
loss_fn = nn.BCELoss()
optimizer = nn.Adam(net.trainable_params(), learning_rate=0.01)

# 训练设置
train_net = TrainOneStepCell(WithLossCell(net, loss_fn), optimizer)
train_net.set_train()

# 训练循环
epochs = 200
loss_history = []

for epoch in range(epochs):
    loss = train_net(X_train, y_train)
    loss_history.append(float(loss))
    if epoch % 20 == 0:
        print(f"Epoch {epoch:3d}, Loss: {loss.asnumpy():.4f}")

test_data = Tensor(np.array([[0, 0], [2, 2]], dtype=np.float32))
probabilities = net(test_data)
predictions = ops.round(probabilities)  # 添加四舍五入得到分类结果

print("\n测试结果：")
for i in range(len(test_data)):
    print(f"输入数据 {test_data[i].asnumpy()} -> 概率: {probabilities[i].asnumpy()[0]:.4f} -> 分类: {int(predictions[i].asnumpy()[0])}（类别{int(predictions[i].asnumpy()[0])}）
