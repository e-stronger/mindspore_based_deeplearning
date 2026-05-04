from mindspore import ops
import os
import mindspore.nn as nn
from mindspore import context, Model, Tensor, set_seed
from mindspore.train.callback import ModelCheckpoint, CheckpointConfig, LossMonitor
from mindspore.nn import Accuracy
import mindspore.dataset as ds
import mindspore.dataset.transforms.c_transforms as C
import mindspore.dataset.vision.c_transforms as CV
from mindspore.dataset.vision import Inter
from mindspore import dtype as mstype
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
import matplotlib
import random

# 设置随机种子函数
def set_all_seeds(seed=13):
    """设置所有可能的随机种子，保证实验可复现"""
    # MindSpore固定种子
    set_seed(seed)
    # NumPy固定种子
    np.random.seed(seed)
    # Python内置随机模块固定种子
    random.seed(seed)
    # 设置MindSpore数据处理的随机种子
    ds.config.set_seed(seed)

# 应用随机种子
set_all_seeds(seed=13)

# 配置中文字体
matplotlib.rcParams['font.sans-serif'] = ['SimHei']
matplotlib.rcParams['axes.unicode_minus'] = False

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


# 混合架构核心模块
class HybridBlock(nn.Cell):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        # VGG的双3x3卷积
        self.conv1 = nn.Conv2d(in_channels, out_channels // 2, kernel_size=3, pad_mode='same')
        self.conv2 = nn.Conv2d(out_channels // 2, out_channels // 2, kernel_size=3, pad_mode='same')

        # Inception的1x1和3x3分支
        self.branch1 = nn.Conv2d(in_channels, out_channels // 4, kernel_size=1, pad_mode='same')
        self.branch3 = nn.Conv2d(in_channels, out_channels // 4, kernel_size=3, pad_mode='same')

        # 残差连接
        self.shortcut = nn.Conv2d(in_channels, out_channels, kernel_size=1,
                                  pad_mode='same') if in_channels != out_channels else None

        self.bn = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU()
        self.concat = ops.Concat(axis=1)

    def construct(self, x):
        # VGG路径
        vgg_path = self.conv2(self.relu(self.conv1(x)))

        # Inception路径
        branch1 = self.branch1(x)
        branch3 = self.branch3(x)

        # 合并特征
        out = self.concat((vgg_path, branch1, branch3))
        out = self.bn(out)

        # 残差连接
        shortcut = x if self.shortcut is None else self.shortcut(x)
        return self.relu(out + shortcut)


# 完整网络架构
class HybridNet(nn.Cell):
    def __init__(self, num_class=10, num_channel=1):
        super().__init__()
        self.net = nn.SequentialCell([
            # 初始卷积
            nn.Conv2d(num_channel, 32, kernel_size=3, stride=1, pad_mode='same'),
            nn.BatchNorm2d(32),
            nn.ReLU(),

            # 混合模块堆叠
            HybridBlock(32, 64),
            nn.MaxPool2d(kernel_size=2, stride=2),

            HybridBlock(64, 128),
            nn.MaxPool2d(kernel_size=2, stride=2),

            # 分类器
            nn.Flatten(),
            nn.Dense(128 * 8 * 8, 256),  # 32x32经过两次池化变为8x8
            nn.ReLU(),
            nn.Dense(256, num_class)
        ])

    def construct(self, x):
        return self.net(x)


from mindspore.train.callback import Callback


class EpochLossMonitor(Callback):
    def epoch_end(self, run_context):
        cb_params = run_context.original_args()
        epoch_loss = cb_params.net_outputs
        print(f"Epoch {cb_params.cur_epoch_num}, Loss: {epoch_loss}")


def count_parameters(model):
    """计算模型的总参数量"""
    total_params = 0
    for param in model.trainable_params():
        total_params += np.prod(param.shape)
    return total_params


# 训练函数
def train_net(model, epoch_size, data_path, repeat_size, ckpoint_cb, sink_mode):
    ds_train = create_dataset(os.path.join(data_path, "train"), 128, repeat_size)
    model.train(epoch_size, ds_train, callbacks=[ckpoint_cb, LossMonitor(125), EpochLossMonitor()], dataset_sink_mode=sink_mode)


# 测试函数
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

    # 计算混淆矩阵
    cm = confusion_matrix(all_labels, all_predictions)

    # 计算准确率
    accuracy = np.trace(cm) / np.sum(cm)
    print(f"Test Accuracy: {accuracy:.4f}")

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


if __name__ == "__main__":
    # 初始化网络
    net = HybridNet()

    # 计算并输出总参数量
    total_params = count_parameters(net)
    print(f"模型总参数量: {total_params}")

    net_loss = nn.SoftmaxCrossEntropyWithLogits(sparse=True, reduction='mean')
    net_opt = nn.Momentum(net.trainable_params(), learning_rate=0.01, momentum=0.9)

    # 模型保存配置
    config_ck = CheckpointConfig(save_checkpoint_steps=1875, keep_checkpoint_max=10)
    ckpoint = ModelCheckpoint(prefix="checkpoint_hybrid", config=config_ck)

    # 训练参数
    train_epoch = 5
    mnist_path = "./data/MNIST"
    dataset_size = 1

    # 创建模型
    model = Model(net, net_loss, net_opt, metrics={"Accuracy": Accuracy()})

    # 执行训练和测试
    train_net(model, train_epoch, mnist_path, dataset_size, ckpoint, False)
    results = test_net(model, mnist_path)
