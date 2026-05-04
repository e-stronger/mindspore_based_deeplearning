from mindspore import ops
import os
import mindspore.nn as nn
import matplotlib.pyplot as plt
from mindspore import context, Model,Tensor
from mindspore.train.callback import ModelCheckpoint, CheckpointConfig, LossMonitor
from mindspore.nn import Accuracy
import mindspore.dataset as ds
import mindspore.dataset.transforms.c_transforms as C
import mindspore.dataset.vision.c_transforms as CV
from mindspore.dataset.vision import Inter
from mindspore import dtype as mstype
import numpy as np
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay

# 环境设置
context.set_context(mode=context.PYNATIVE_MODE, device_target="CPU")


# 数据预处理
def create_dataset(data_path, batch_size=32, repeat_size=1, num_parallel_workers=1):
    mnist_ds = ds.MnistDataset(data_path)
    resize_op = CV.Resize((32, 32), interpolation=Inter.LINEAR)
    rescale_op = CV.Rescale(1.0 / 255.0, 0.0)
    rescale_nml_op = CV.Rescale(1 / 0.3081, -1 * 0.1307 / 0.3081)
    hwc2chw_op = CV.HWC2CHW()
    type_cast_op = C.TypeCast(mstype.int32)
    mnist_ds = mnist_ds.map(operations=type_cast_op, input_columns="label", num_parallel_workers=num_parallel_workers)
    mnist_ds = mnist_ds.map(operations=resize_op, input_columns="image", num_parallel_workers=num_parallel_workers)
    mnist_ds = mnist_ds.map(operations=rescale_op, input_columns="image", num_parallel_workers=num_parallel_workers)
    mnist_ds = mnist_ds.map(operations=rescale_nml_op, input_columns="image", num_parallel_workers=num_parallel_workers)
    mnist_ds = mnist_ds.map(operations=hwc2chw_op, input_columns="image", num_parallel_workers=num_parallel_workers)

    mnist_ds = mnist_ds.shuffle(buffer_size=10000)
    mnist_ds = mnist_ds.batch(batch_size, drop_remainder=True)
    return mnist_ds


class ResidualBlock(nn.Cell):
    def __init__(self, in_channels, out_channels, stride=1):
        super(ResidualBlock, self).__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride,
                               padding=1, pad_mode='pad', has_bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=1,
                               padding=1, pad_mode='pad', has_bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)

        self.shortcut = nn.SequentialCell()
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.SequentialCell([
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride,
                          has_bias=False),
                nn.BatchNorm2d(out_channels)
            ])

        self.relu = nn.ReLU()

    def construct(self, x):
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out += self.shortcut(x)
        out = self.relu(out)
        return out


class ResNet(nn.Cell):
    def __init__(self, num_class=10, num_channel=1):
        super(ResNet, self).__init__()
        self.in_channels = 64

        self.conv1 = nn.Conv2d(num_channel, 64, kernel_size=3, stride=1,
                               padding=1, pad_mode='pad', has_bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.relu = nn.ReLU()

        # ResNet layers
        self.layer1 = self._make_layer(64, 2, stride=1)
        self.layer2 = self._make_layer(128, 2, stride=2)
        self.layer3 = self._make_layer(256, 2, stride=2)
        self.layer4 = self._make_layer(512, 2, stride=2)

        self.avg_pool = nn.AvgPool2d(kernel_size=4)
        self.flatten = nn.Flatten()
        self.fc = nn.Dense(512, num_class)

    def _make_layer(self, out_channels, blocks, stride=1):
        strides = [stride] + [1] * (blocks - 1)
        layers = []
        for stride in strides:
            layers.append(ResidualBlock(self.in_channels, out_channels, stride))
            self.in_channels = out_channels
        return nn.SequentialCell(*layers)

    def construct(self, x):
        x = self.relu(self.bn1(self.conv1(x)))

        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)

        x = self.avg_pool(x)
        x = self.flatten(x)
        x = self.fc(x)
        return x

def train_net(model, epoch_size, data_path, repeat_size, ckpoint_cb, sink_mode):
    ds_train = create_dataset(os.path.join(data_path, "train"), 128, repeat_size)
    model.train(epoch_size, ds_train, callbacks=[ckpoint_cb, LossMonitor(125)], dataset_sink_mode=sink_mode)


# def test_net(model, data_path):
#     ds_eval = create_dataset(os.path.join(data_path, "test"))
#     acc = model.eval(ds_eval, dataset_sink_mode=False)
#     print("Test Accuracy: {}".format(acc))

def test_net(model, data_path):
    ds_eval = create_dataset(os.path.join(data_path, "test"))

    # 收集所有预测和真实标签
    all_predictions = []
    all_labels = []

    for data in ds_eval.create_dict_iterator():
        images = data["image"]
        labels = data["label"]

        # 获取预测结果
        outputs = model.predict(images)
        _, predicted = ops.max(outputs, 1)

        # 收集预测和真实标签
        all_predictions.extend(predicted.asnumpy())
        all_labels.extend(labels.asnumpy())

    print("ResNet:")

    # 计算混淆矩阵
    cm = confusion_matrix(all_labels, all_predictions)

    # 计算准确率
    accuracy = np.trace(cm) / np.sum(cm)
    print(f"准确率: {accuracy:.4f}")

    # 打印混淆矩阵
    print("\n混淆矩阵:")
    print(cm)

    # 可视化混淆矩阵
    plt.figure(figsize=(10, 8))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=list(range(10)))
    disp.plot(cmap=plt.cm.Blues)
    plt.title("MNIST Confusion Matrix")
    plt.tight_layout()
    plt.savefig("resnet_confusion_matrix.png")
    plt.show()

    # 返回准确率和混淆矩阵
    return {"accuracy": accuracy, "confusion_matrix": cm}


if __name__ == "__main__":
    # 初始化ResNet18网络（输入通道设为1适配MNIST）
    net = ResNet(num_class=10, num_channel=1)

    # 损失函数配置（保持与原始代码一致）
    net_loss = nn.SoftmaxCrossEntropyWithLogits(sparse=True, reduction='mean')

    # 优化器配置（使用Momentum优化器）
    net_opt = nn.Momentum(net.trainable_params(),
                          learning_rate=0.01,
                          momentum=0.9)

    config_ck = CheckpointConfig(
        save_checkpoint_steps=10000,
        keep_checkpoint_max=10
    )
    ckpoint = ModelCheckpoint(
        prefix="checkpoint_resnet",
        config=config_ck
    )

    # 训练参数设置
    train_epoch = 10
    mnist_path = "./data/MNIST"
    dataset_size = 1

    # 创建模型实例
    model = Model(
        net,
        net_loss,
        net_opt,
        metrics={"Accuracy": Accuracy()}
    )

    # 启动训练流程
    train_net(model,train_epoch,mnist_path,dataset_size,ckpoint,False)

    # 执行测试
    results = test_net(model, mnist_path)

