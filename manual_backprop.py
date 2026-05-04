import torch
import torch.nn as nn
import numpy as np


class WorkNet(nn.Module):
    def __init__(self, channel_in, channel_out):
        super(WorkNet, self).__init__()
        self.fc_1 = nn.Linear(channel_in, int(channel_in / 2), bias=False)
        self.fc_2 = nn.Linear(int(channel_in / 2), channel_out, bias=False)

    def forward(self, x0):
        x1 = self.fc_1(x0)
        y1 = torch.sigmoid(x1)
        x2 = self.fc_2(y1)
        y2 = torch.sigmoid(x2)
        return [x1, y1, x2, y2]


def manual_backward(input, target, model):
    # 前向传播
    x0 = input.clone().detach().requires_grad_(False)
    W1 = model.fc_1.weight.data.clone().detach().requires_grad_(False)
    W2 = model.fc_2.weight.data.clone().detach().requires_grad_(False)

    # 第一层计算
    x1 = torch.matmul(x0, W1.T)
    y1 = torch.sigmoid(x1)

    # 第二层计算
    x2 = torch.matmul(y1, W2.T)
    y2 = torch.sigmoid(x2)

    # 损失计算
    loss = 0.5 * (y2 - target) ** 2

    # 反向传播
    # 输出层梯度
    dy2 = y2 - target
    dx2 = dy2 * y2 * (1 - y2)

    # 第二层权重梯度
    dW2 = torch.matmul(dx2.T, y1)

    # 第一层梯度
    dy1 = torch.matmul(dx2, W2)
    dx1 = dy1 * y1 * (1 - y1)

    # 第一层权重梯度
    dW1 = torch.matmul(dx1.T, x0)

    return dW1, dW2, loss.item()


if __name__ == '__main__':
    # 设置随机种子保证可复现
    torch.manual_seed(42)
    np.random.seed(42)

    # 初始化数据和模型
    input = torch.randn(1, 1, 1, 4)
    model = WorkNet(4, 1)
    target = torch.tensor([2]).view(1, 1, 1, 1).to(torch.float32)

    # 保存初始权重用于比较
    initial_W1 = model.fc_1.weight.data.clone()
    initial_W2 = model.fc_2.weight.data.clone()

    # 手动计算梯度
    manual_dW1, manual_dW2, manual_loss = manual_backward(input, target, model)

    # PyTorch自动计算梯度
    criterion = nn.MSELoss()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)

    # 第一轮迭代
    outputs = model(input)
    loss = criterion(outputs[-1], target)
    optimizer.zero_grad()
    loss.backward()

    # 获取PyTorch计算的梯度
    pytorch_dW1 = model.fc_1.weight.grad.clone()
    pytorch_dW2 = model.fc_2.weight.grad.clone()

    # 打印第一轮结果比较
    print("第一轮迭代:")
    print("手动计算梯度 - W1:", manual_dW1)
    print("PyTorch计算梯度 - W1:", pytorch_dW1)
    print("梯度差异 - W1:", torch.abs(manual_dW1 - pytorch_dW1).sum().item())

    print("\n手动计算梯度 - W2:", manual_dW2)
    print("PyTorch计算梯度 - W2:", pytorch_dW2)
    print("梯度差异 - W2:", torch.abs(manual_dW2 - pytorch_dW2).sum().item())

    print("\n手动计算损失:", manual_loss)
    print("PyTorch计算损失:", loss.item())

    # 执行优化步骤
    optimizer.step()

    # 第二轮迭代
    outputs = model(input)
    loss = criterion(outputs[-1], target)
    optimizer.zero_grad()
    loss.backward()

    # 获取PyTorch计算的梯度
    pytorch_dW1 = model.fc_1.weight.grad.clone()
    pytorch_dW2 = model.fc_2.weight.grad.clone()

    # 手动计算第二轮梯度
    manual_dW1, manual_dW2, manual_loss = manual_backward(input, target, model)

    # 打印第二轮结果比较
    print("\n\n第二轮迭代:")
    print("手动计算梯度 - W1:", manual_dW1)
    print("PyTorch计算梯度 - W1:", pytorch_dW1)
    print("梯度差异 - W1:", torch.abs(manual_dW1 - pytorch_dW1).sum().item())

    print("\n手动计算梯度 - W2:", manual_dW2)
    print("PyTorch计算梯度 - W2:", pytorch_dW2)
    print("梯度差异 - W2:", torch.abs(manual_dW2 - pytorch_dW2).sum().item())

    print("\n手动计算损失:", manual_loss)
    print("PyTorch计算损失:", loss.item())

    # 执行优化步骤
    optimizer.step()
