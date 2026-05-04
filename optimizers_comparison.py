from mindspore import ops
import os
import matplotlib.pyplot as plt
from mindspore import context, Tensor
import mindspore.nn as nn
from mindspore import dtype as mstype
import mindspore.dataset as ds
import mindspore.dataset.transforms.c_transforms as C
import mindspore.dataset.vision.c_transforms as CV
from mindspore.dataset.vision import Inter
from mindspore.train.callback import Callback, LossMonitor
from mindspore import Model
from mindspore import amp

context.set_context(mode=context.GRAPH_MODE, device_target='CPU')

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


class HybridBlock(nn.Cell):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        # VGG风格的双3x3卷积
        self.conv1 = nn.Conv2d(in_channels, out_channels // 2, kernel_size=3, pad_mode='same')
        self.conv2 = nn.Conv2d(out_channels // 2, out_channels // 2, kernel_size=3, pad_mode='same')

        # Inception风格的1x1和3x3分支
        self.branch1 = nn.Conv2d(in_channels, out_channels // 4, kernel_size=1, pad_mode='same')
        self.branch3 = nn.Conv2d(in_channels, out_channels // 4, kernel_size=3, pad_mode='same')

        # ResNet风格的残差连接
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


# 自定义回调记录损失值
class IterationLossCallback(Callback):
    def __init__(self):
        super(IterationLossCallback, self).__init__()
        self.losses = []
        self.iterations = 0

    def on_train_step_end(self, run_context):
        cb_params = run_context.original_args()
        loss = cb_params.net_outputs
        if isinstance(loss, (tuple, list)) and loss:
            loss = loss[0]
        if isinstance(loss, Tensor):
            loss = float(loss.asnumpy())
        self.losses.append(loss)
        self.iterations += 1



# 训练函数（适配HybridNet）
def train_with_optimizer(optimizer_name, epochs=10):
    net = HybridNet()
    net_loss = nn.SoftmaxCrossEntropyWithLogits(sparse=True, reduction='mean')

    # 优化器配置
    if optimizer_name == 'SGD':
        net_opt = nn.SGD(net.trainable_params(), learning_rate=0.001)
    elif optimizer_name == 'Momentum':
        net_opt = nn.Momentum(net.trainable_params(), learning_rate=0.001, momentum=0.9)
    elif optimizer_name == 'Adam':
        net_opt = nn.Adam(net.trainable_params(), learning_rate=0.001, eps=1e-8)
    elif optimizer_name == 'RMSProp':
        net_opt = nn.RMSProp(net.trainable_params(), learning_rate=0.001, epsilon=1e-8)
    elif optimizer_name == 'AdaGrad':
        net_opt = nn.Adagrad(net.trainable_params(), learning_rate=0.001)
    elif optimizer_name == 'AdaDelta':
        net_opt = nn.Adadelta(net.trainable_params(), learning_rate=0.001, epsilon=1e-8)
    else:
        raise ValueError(f"Unknown optimizer: {optimizer_name}")

    model = Model(net, net_loss, net_opt)
    iteration_loss = IterationLossCallback()
    loss_monitor = LossMonitor(per_print_times=125)

    mnist_path = "./data/MNIST"
    ds_train = create_dataset(os.path.join(mnist_path, "train"), 128)

    print(f"\nTraining with {optimizer_name} optimizer...")
    model.train(epochs, ds_train, callbacks=[iteration_loss, loss_monitor], dataset_sink_mode=False)

    return iteration_loss.losses


# 绘制损失对比图
def plot_loss_comparison(results):
    plt.figure(figsize=(12, 5))

    for opt_name, losses in results.items():
        plt.plot(range(len(losses)), losses, label=f'{opt_name}')

    plt.title('Training Loss Comparison (by Iteration)')
    plt.xlabel('Iterations')
    plt.ylabel('Loss')
    plt.legend()
    plt.tight_layout()
    plt.savefig('hybridnet_optimizer_comparison.png')
    plt.show()


if __name__ == "__main__":
    optimizers = ['RMSProp', 'Adam', 'Momentum', 'AdaGrad', 'AdaDelta', 'SGD']
    results = {}

    for opt in optimizers:
        losses = train_with_optimizer(opt, epochs=5)
        results[opt] = losses

    plot_loss_comparison(results)
