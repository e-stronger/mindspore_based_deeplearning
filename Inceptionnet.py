from mindspore import ops
import os
import mindspore.nn as nn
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
import matplotlib.pyplot as plt
import matplotlib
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


class InceptionModule(nn.Cell):
    def __init__(self, in_channels):
        super().__init__()
        # 分支1：1×1卷积
        self.branch1 = nn.Conv2d(in_channels, 16, kernel_size=1, pad_mode='same')

        # 分支2：1×1→3×3卷积
        self.branch2 = nn.SequentialCell([
            nn.Conv2d(in_channels, 16, kernel_size=1, pad_mode='same'),
            nn.Conv2d(16, 24, kernel_size=3, pad_mode='same')
        ])

        # 分支3：1×1→5×5卷积
        self.branch3 = nn.SequentialCell([
            nn.Conv2d(in_channels, 16, kernel_size=1, pad_mode='same'),
            nn.Conv2d(16, 24, kernel_size=5, pad_mode='same')
        ])

        # 分支4：3×3池化→1×1卷积
        self.branch4 = nn.SequentialCell([
            nn.MaxPool2d(kernel_size=3, stride=1, pad_mode='same'),
            nn.Conv2d(in_channels, 16, kernel_size=1, pad_mode='same')
        ])

    def construct(self, x):
        # 先计算各分支输出
        branch1 = self.branch1(x)
        branch2 = self.branch2(x)
        branch3 = self.branch3(x)
        branch4 = self.branch4(x)
        concat_op = ops.Concat(axis=1)
        return concat_op((branch1, branch2, branch3, branch4))


# Inception网络结构
class InceptionNet(nn.Cell):
    def __init__(self, num_class=10,num_channel=1):
        super().__init__()
        self.conv1 = nn.Conv2d(num_channel, 32, kernel_size=3, stride=2, pad_mode='same')

        # Inception模块堆叠
        self.inception1 = InceptionModule(32)
        self.inception2 = InceptionModule(80)  # 16+24+24+16=80

        # 分类器
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.flatten = nn.Flatten()
        self.fc = nn.Dense(80 * 4 * 4, num_class)

        # 辅助层
        self.relu = nn.ReLU()

    def construct(self, x):
        # print(x)
        x = self.conv1(x)
        x = self.relu(x)
        x = self.pool(self.inception1(x))
        x = self.pool(self.inception2(x))
        x = self.flatten(x)
        return self.fc(x)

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

# 训练和测试函数
def train_net(model, epoch_size, data_path, repeat_size, ckpoint_cb, sink_mode):
    ds_train = create_dataset(os.path.join(data_path, "train"), 128, repeat_size)
    model.train(epoch_size, ds_train, callbacks=[ckpoint_cb, LossMonitor(125),EpochLossMonitor()], dataset_sink_mode=sink_mode)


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

    # 返回准确率和混淆矩阵
    return {"accuracy": accuracy, "confusion_matrix": cm}


# def test_network_with_random_input():
#     # 初始化网络
#     net = InceptionNet()
#     input_shape = (1, 1, 32, 32)  # batch_size=1, 1通道, 32x32大小
#     random_input = Tensor(np.random.rand(*input_shape).astype(np.float32))
#     output = net(random_input)
#     print("网络测试成功！")
#     print(f"输入形状: {random_input.shape}")
#     print(f"输出形状: {output.shape}")
#     print(f"输出值示例: {output.asnumpy()[0][:]}")
#     return output

# 主程序
if __name__ == "__main__":
    # 初始化网络
    net = InceptionNet()

    # 计算并输出总参数量
    total_params = count_parameters(net)
    print(f"模型总参数量: {total_params}")

    net_loss = nn.SoftmaxCrossEntropyWithLogits(sparse=True, reduction='mean')
    net_opt = nn.Momentum(net.trainable_params(), learning_rate=0.01, momentum=0.9)

    # 模型保存配置
    config_ck = CheckpointConfig(save_checkpoint_steps=10000, keep_checkpoint_max=10)
    ckpoint = ModelCheckpoint(prefix="checkpoint_inception", config=config_ck)

    # 训练参数
    train_epoch = 5
    mnist_path = "./data/MNIST"
    dataset_size = 1

    # 创建模型
    model = Model(net, net_loss, net_opt, metrics={"Accuracy": Accuracy()})

    # 训练和测试
    train_net(model, train_epoch, mnist_path, dataset_size, ckpoint, False)
    results = test_net(model, mnist_path)

    # test_network_with_random_input()