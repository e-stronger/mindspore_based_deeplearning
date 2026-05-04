import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, classification_report
import os

# 设置中文显示
plt.rcParams["font.family"] = ["SimHei", "WenQuanYi Micro Hei", "Heiti TC"]
plt.rcParams['axes.unicode_minus'] = False

# 定义数据预处理
transform = transforms.Compose([
    transforms.Resize((32, 32)),
    transforms.ToTensor(),
    transforms.Normalize((0.1307,), (0.3081,))
])


# 创建数据集
def create_dataset(data_path, batch_size=32, is_train=True):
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


# Softmax回归模型
class SoftmaxRegression(nn.Module):
    def __init__(self, num_classes=10):
        super(SoftmaxRegression, self).__init__()
        self.flatten = nn.Flatten()
        self.linear = nn.Linear(32 * 32, num_classes)

    def forward(self, x):
        x = self.flatten(x)
        logits = self.linear(x)
        return logits


# 前馈神经网络模型
class FeedForwardNN(nn.Module):
    def __init__(self, num_classes=10):
        super(FeedForwardNN, self).__init__()
        self.flatten = nn.Flatten()
        self.network = nn.Sequential(
            nn.Linear(32 * 32, 512),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(256, num_classes)
        )

    def forward(self, x):
        x = self.flatten(x)
        logits = self.network(x)
        return logits


# 训练模型
def train_model(model, model_name, train_loader, epochs, device):
    # 定义损失函数和优化器
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=1e-3)

    # 创建保存模型的目录
    os.makedirs(f'./checkpoints_{model_name}', exist_ok=True)

    print(f"开始训练{model_name}模型...")
    model.train()

    for epoch in range(epochs):
        running_loss = 0.0
        correct = 0
        total = 0

        for batch_idx, (inputs, targets) in enumerate(train_loader):
            inputs, targets = inputs.to(device), targets.to(device)

            # 梯度清零
            optimizer.zero_grad()

            # 前向传播
            outputs = model(inputs)
            loss = criterion(outputs, targets)

            # 反向传播和优化
            loss.backward()
            optimizer.step()

            # 统计
            running_loss += loss.item()
            _, predicted = outputs.max(1)
            total += targets.size(0)
            correct += predicted.eq(targets).sum().item()

            if (batch_idx + 1) % 100 == 0:
                print(f'Epoch [{epoch + 1}/{epochs}], Batch [{batch_idx + 1}/{len(train_loader)}], '
                      f'Loss: {running_loss / 100:.4f}, Acc: {100. * correct / total:.2f}%')
                running_loss = 0.0

        # 保存每个epoch的模型
        torch.save(model.state_dict(), f'./checkpoints_{model_name}/{model_name}_epoch_{epoch + 1}.pth')

    print(f"{model_name}模型训练完成！")
    return model


# 评估模型
def evaluate_model(model, test_loader, model_name, device):
    print(f"开始评估{model_name}模型...")
    model.eval()

    y_true = []
    y_pred = []
    correct = 0
    total = 0

    with torch.no_grad():
        for inputs, targets in test_loader:
            inputs, targets = inputs.to(device), targets.to(device)
            outputs = model(inputs)
            _, predicted = outputs.max(1)

            total += targets.size(0)
            correct += predicted.eq(targets).sum().item()

            y_true.extend(targets.cpu().numpy())
            y_pred.extend(predicted.cpu().numpy())

    accuracy = correct / total
    print(f"{model_name}模型准确率: {accuracy * 100:.2f}%")

    # 计算混淆矩阵
    cm = confusion_matrix(y_true, y_pred)

    # 绘制混淆矩阵
    plt.figure(figsize=(10, 8))
    plt.imshow(cm, interpolation='nearest', cmap=plt.cm.Blues)
    plt.title(f'{model_name}模型混淆矩阵')
    plt.colorbar()
    tick_marks = np.arange(10)
    plt.xticks(tick_marks, range(10))
    plt.yticks(tick_marks, range(10))

    # 在混淆矩阵上标注数值
    thresh = cm.max() / 2.
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            plt.text(j, i, format(cm[i, j], 'd'),
                     horizontalalignment="center",
                     color="white" if cm[i, j] > thresh else "black")

    plt.tight_layout()
    plt.ylabel('真实标签')
    plt.xlabel('预测标签')
    plt.savefig(f'{model_name}_confusion_matrix.png')
    plt.close()

    # 打印分类报告
    print(f"\n{model_name}模型分类报告:")
    print(classification_report(y_true, y_pred))

    return accuracy, cm


def main():
    # 设置设备
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"使用设备: {device}")

    # 数据路径
    data_path = "./data/MNIST"

    # 创建数据集
    batch_size = 32
    softmax_train_loader = create_dataset(data_path, batch_size=batch_size, is_train=True)
    softmax_test_loader = create_dataset(data_path, batch_size=batch_size, is_train=False)

    # 训练和评估Softmax回归模型
    softmax_model = SoftmaxRegression().to(device)
    trained_softmax = train_model(softmax_model, "softmax", softmax_train_loader, epochs=5, device=device)
    softmax_acc, softmax_cm = evaluate_model(trained_softmax, softmax_test_loader, "Softmax回归", device=device)

    # 训练和评估前馈神经网络模型
    nn_model = FeedForwardNN().to(device)
    trained_nn = train_model(nn_model, "nn", softmax_train_loader, epochs=3, device=device)
    nn_acc, nn_cm = evaluate_model(trained_nn, softmax_test_loader, "前馈神经网络", device=device)

    # 比较两种模型的性能
    print("\n===== 模型性能比较 =====")
    print(f"Softmax回归准确率: {softmax_acc * 100:.2f}%")
    print(f"前馈神经网络准确率: {nn_acc * 100:.2f}%")

    # 可视化比较
    plt.figure(figsize=(10, 6))
    models = ['Softmax回归', '前馈神经网络']
    accuracies = [softmax_acc, nn_acc]
    plt.bar(models, accuracies, color=['skyblue', 'lightgreen'])
    plt.ylim([0.9, 1.0])
    plt.title('模型准确率比较')
    plt.ylabel('准确率')

    # 在柱状图上标注准确率
    for i, v in enumerate(accuracies):
        plt.text(i, v + 0.001, f"{v * 100:.2f}%", ha='center')

    plt.tight_layout()
    plt.savefig('model_comparison.png')
    plt.close()

    print("模型训练、评估和比较全部完成！")
    print("混淆矩阵和模型比较图已保存为PNG文件")


if __name__ == "__main__":
    main()
