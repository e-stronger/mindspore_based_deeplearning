import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
import os

# 设置中文显示
plt.rcParams["font.family"] = ["SimHei", "WenQuanYi Micro Hei", "Heiti TC"]
plt.rcParams['axes.unicode_minus'] = False


# 数据预处理
def create_dataset(data_path, batch_size=32, is_train=True):
    # 定义数据转换
    transform = transforms.Compose([
        transforms.Resize((32, 32)),
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,))
    ])

    # 创建数据集
    dataset = datasets.MNIST(
        root=data_path,
        train=is_train,
        download=True,
        transform=transform
    )

    # 创建数据加载器
    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=is_train,
        num_workers=1,
        pin_memory=True
    )

    return dataloader


# Inception模块
class InceptionModule(nn.Module):
    def __init__(self, in_channels):
        super().__init__()
        # 分支1：1×1卷积
        self.branch1 = nn.Conv2d(in_channels, 16, kernel_size=1, padding='same')

        # 分支2：1×1→3×3卷积
        self.branch2 = nn.Sequential(
            nn.Conv2d(in_channels, 16, kernel_size=1, padding='same'),
            nn.Conv2d(16, 24, kernel_size=3, padding='same')
        )

        # 分支3：1×1→5×5卷积
        self.branch3 = nn.Sequential(
            nn.Conv2d(in_channels, 16, kernel_size=1, padding='same'),
            nn.Conv2d(16, 24, kernel_size=5, padding='same')
        )

        # 分支4：3×3池化→1×1卷积
        self.branch4 = nn.Sequential(
            nn.MaxPool2d(kernel_size=3, stride=1, padding=1),
            nn.Conv2d(in_channels, 16, kernel_size=1, padding='same')
        )

    def forward(self, x):
        # 计算各分支输出并在通道维度上拼接
        branch1 = self.branch1(x)
        branch2 = self.branch2(x)
        branch3 = self.branch3(x)
        branch4 = self.branch4(x)
        return torch.cat([branch1, branch2, branch3, branch4], dim=1)


# GoogleNet(Inception)网络
class InceptionNet(nn.Module):
    def __init__(self, num_classes=10, num_channels=1):
        super().__init__()
        # 初始卷积层
        self.conv1 = nn.Conv2d(num_channels, 32, kernel_size=3, stride=2, padding=1)

        # Inception模块堆叠
        self.inception1 = InceptionModule(32)
        self.inception2 = InceptionModule(80)  # 16+24+24+16=80

        # 分类器
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.flatten = nn.Flatten()
        self.fc = nn.Linear(80 * 4 * 4, num_classes)

        # 激活函数
        self.relu = nn.ReLU()

    def forward(self, x):
        x = self.relu(self.conv1(x))
        x = self.pool(self.inception1(x))
        x = self.pool(self.inception2(x))
        x = self.flatten(x)
        return self.fc(x)


# 训练网络
def train_net(model, epoch_size, data_path, ckpt_path=None, batch_size=128):
    # 创建训练数据集
    train_loader = create_dataset(data_path, batch_size=batch_size, is_train=True)

    # 定义损失函数和优化器
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.SGD(model.parameters(), lr=0.01, momentum=0.9)

    # 创建保存模型的目录
    if ckpt_path and not os.path.exists(ckpt_path):
        os.makedirs(ckpt_path)

    print(f"开始训练模型，共{epoch_size}个epoch...")

    # 训练循环
    for epoch in range(epoch_size):
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0

        for batch_idx, (inputs, targets) in enumerate(train_loader):
            # 前向传播和反向传播
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, targets)
            loss.backward()
            optimizer.step()

            # 统计信息
            running_loss += loss.item()
            _, predicted = outputs.max(1)
            total += targets.size(0)
            correct += predicted.eq(targets).sum().item()

            # 每125个batch打印一次信息
            if (batch_idx + 1) % 125 == 0:
                print(f'Epoch [{epoch + 1}/{epoch_size}], Batch [{batch_idx + 1}/{len(train_loader)}], '
                      f'Loss: {running_loss / 125:.4f}, Acc: {100. * correct / total:.2f}%')
                running_loss = 0.0

        # 每个epoch保存一次模型
        if ckpt_path:
            torch.save(model.state_dict(), f'{ckpt_path}/inception_epoch_{epoch + 1}.pth')

    print("模型训练完成！")


# 测试网络
def test_net(model, data_path, batch_size=128):
    # 创建测试数据集
    test_loader = create_dataset(data_path, batch_size=batch_size, is_train=False)

    model.eval()
    all_predictions = []
    all_labels = []

    # 禁用梯度计算以加速推理
    with torch.no_grad():
        for inputs, targets in test_loader:
            outputs = model(inputs)
            _, predicted = outputs.max(1)

            # 收集预测结果和真实标签
            all_predictions.extend(predicted.cpu().numpy())
            all_labels.extend(targets.cpu().numpy())

    # 计算混淆矩阵
    cm = confusion_matrix(all_labels, all_predictions)

    # 计算准确率
    accuracy = np.trace(cm) / np.sum(cm)
    print(f"测试准确率: {accuracy:.4f}")

    # 打印混淆矩阵
    print("\n混淆矩阵:")
    print(cm)

    # 可视化混淆矩阵
    plt.figure(figsize=(10, 8))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=list(range(10)))
    disp.plot(cmap=plt.cm.Blues)
    plt.title("MNIST 分类混淆矩阵")
    plt.tight_layout()
    plt.savefig("confusion_matrix.png")
    plt.show()

    return {"accuracy": accuracy, "confusion_matrix": cm}


# 使用随机输入测试网络
def test_network_with_random_input():
    # 初始化网络
    net = InceptionNet()
    input_shape = (1, 1, 32, 32)  # batch_size=1, 1通道, 32x32大小
    random_input = torch.rand(*input_shape)
    output = net(random_input)
    print("网络测试成功！")
    print(f"输入形状: {random_input.shape}")
    print(f"输出形状: {output.shape}")
    print(f"输出值示例: {output.detach().numpy()[0][:]}")
    return output


# 主程序
if __name__ == "__main__":
    # 设置设备
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"使用设备: {device}")

    # 初始化网络
    net = InceptionNet().to(device)

    # 训练参数
    train_epoch = 10
    mnist_path = "./data/MNIST"
    ckpt_path = "./checkpoints_inception"

    # 训练和测试
    train_net(net, train_epoch, mnist_path, ckpt_path)
    results = test_net(net, mnist_path)

    # 使用随机输入测试网络
    test_network_with_random_input()