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
    transform = transforms.Compose([
        transforms.Resize((32, 32)),
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,))
    ])

    dataset = datasets.MNIST(
        root=data_path,
        train=is_train,
        download=True,
        transform=transform
    )

    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=is_train,
        num_workers=1,
        pin_memory=True
    )

    return dataloader


# 混合架构核心模块
class HybridBlock(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        # VGG风格双3x3卷积路径
        self.vgg_path = nn.Sequential(
            nn.Conv2d(in_channels, out_channels // 2, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels // 2),
            nn.ReLU(),
            nn.Conv2d(out_channels // 2, out_channels // 2, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels // 2)
        )

        # Inception风格分支（1x1和3x3卷积）
        self.inception_1x1 = nn.Conv2d(in_channels, out_channels // 4, kernel_size=1, padding=0)
        self.inception_3x3 = nn.Conv2d(in_channels, out_channels // 4, kernel_size=3, padding=1)

        # 残差连接
        self.shortcut = nn.Conv2d(in_channels, out_channels,
                                  kernel_size=1) if in_channels != out_channels else nn.Identity()
        self.relu = nn.ReLU()

    def forward(self, x):
        vgg_out = self.vgg_path(x)
        inc_1x1 = self.inception_1x1(x)
        inc_3x3 = self.inception_3x3(x)

        # 合并特征图（通道维度拼接）
        concat_out = torch.cat([vgg_out, inc_1x1, inc_3x3], dim=1)

        # 残差连接
        shortcut_out = self.shortcut(x)
        return self.relu(concat_out + shortcut_out)


# 完整混合网络架构
class HybridNet(nn.Module):
    def __init__(self, num_classes=10, num_channels=1):
        super().__init__()
        self.features = nn.Sequential(
            # 初始卷积层
            nn.Conv2d(num_channels, 32, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),

            # 混合模块1
            HybridBlock(32, 64),
            nn.MaxPool2d(kernel_size=2, stride=2),  # 32x32 -> 16x16

            # 混合模块2
            HybridBlock(64, 128),
            nn.MaxPool2d(kernel_size=2, stride=2)  # 16x16 -> 8x8
        )

        # 分类器
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 8 * 8, 256),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(256, num_classes)
        )

    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        return x


# 训练函数
def train_net(model, epoch_size, data_path, ckpt_path=None, batch_size=128):
    train_loader = create_dataset(data_path, batch_size=batch_size, is_train=True)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.SGD(model.parameters(), lr=0.01, momentum=0.9)

    # 创建检查点目录
    if ckpt_path and not os.path.exists(ckpt_path):
        os.makedirs(ckpt_path)

    print(f"开始训练，共{epoch_size}个epoch...")
    model.train()

    for epoch in range(epoch_size):
        running_loss = 0.0
        correct = 0
        total = 0

        for batch_idx, (inputs, targets) in enumerate(train_loader):
            inputs, targets = inputs.to(device), targets.to(device)

            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, targets)
            loss.backward()
            optimizer.step()

            running_loss += loss.item()
            _, predicted = torch.max(outputs.data, 1)
            total += targets.size(0)
            correct += (predicted == targets).sum().item()

            # 每125步打印训练进度
            if (batch_idx + 1) % 125 == 0:
                print(f'Epoch [{epoch + 1}/{epoch_size}], Step [{batch_idx + 1}/{len(train_loader)}], '
                      f'Loss: {running_loss / 125:.4f}, Acc: {100. * correct / total:.2f}%')
                running_loss = 0.0

        # 保存epoch检查点
        if ckpt_path:
            torch.save(model.state_dict(), f"{ckpt_path}/hybrid_epoch_{epoch + 1}.pth")

    print("训练完成！")


# 测试函数
def test_net(model, data_path, batch_size=128):
    test_loader = create_dataset(data_path, batch_size=batch_size, is_train=False)
    model.eval()

    all_predictions = []
    all_labels = []

    with torch.no_grad():
        for inputs, targets in test_loader:
            inputs, targets = inputs.to(device), targets.to(device)
            outputs = model(inputs)
            _, predicted = torch.max(outputs.data, 1)

            all_predictions.extend(predicted.cpu().numpy())
            all_labels.extend(targets.cpu().numpy())

    # 计算指标
    cm = confusion_matrix(all_labels, all_predictions)
    accuracy = np.trace(cm) / np.sum(cm)

    print(f"测试准确率: {accuracy:.4f}")
    print("\n混淆矩阵:")
    print(cm)

    # 可视化混淆矩阵
    plt.figure(figsize=(10, 8))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=list(range(10)))
    disp.plot(cmap=plt.cm.Blues)
    plt.title("MNIST分类混淆矩阵")
    plt.tight_layout()
    plt.savefig("confusion_matrix.png")
    plt.show()

    return {"accuracy": accuracy, "confusion_matrix": cm}


# 主程序
if __name__ == "__main__":
    # 设置设备
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"使用设备: {device}")

    # 初始化模型
    net = HybridNet(num_channels=1).to(device)

    # 训练参数
    train_epoch = 5
    mnist_path = "./data/MNIST"
    ckpt_path = "./checkpoints_hybrid"

    # 训练与测试
    train_net(net, train_epoch, mnist_path, ckpt_path)
    test_net(net, mnist_path)