import mindspore.nn as nn
from mindspore import context, Model
from mindspore.train.callback import ModelCheckpoint, CheckpointConfig, LossMonitor, TimeMonitor
from mindspore import dataset as ds
import mindspore.dataset.vision.c_transforms as CV
import mindspore.dataset.transforms.c_transforms as C
from mindspore.common import dtype as mstype
from mindspore.dataset.vision import Inter
from mindspore.nn.metrics import Accuracy
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, classification_report
import matplotlib
matplotlib.rcParams['font.sans-serif'] = ['SimHei']
matplotlib.rcParams['axes.unicode_minus'] = False


context.set_context(mode=context.GRAPH_MODE, device_target="CPU")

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


# Softmax回归模型
class SoftmaxRegression(nn.Cell):
    def __init__(self, num_classes=10):
        super(SoftmaxRegression, self).__init__()
        self.flatten = nn.Flatten()
        self.dense = nn.Dense(32 * 32, num_classes)

    def construct(self, x):
        x = self.flatten(x)
        logits = self.dense(x)
        return logits


# 前馈神经网络模型
class FeedForwardNN(nn.Cell):
    def __init__(self, num_classes=10):
        super(FeedForwardNN, self).__init__()
        self.flatten = nn.Flatten()
        self.sequential = nn.SequentialCell(
            nn.Dense(32 * 32, 512),
            nn.ReLU(),
            nn.Dense(512, 256),
            nn.ReLU(),
            nn.Dense(256, num_classes)
        )

    def construct(self, x):
        x = self.flatten(x)
        logits = self.sequential(x)
        return logits


# 训练模型
def train_model(model, model_name, train_dataset, epochs):
    # 定义损失函数和优化器
    loss_fn = nn.SoftmaxCrossEntropyWithLogits(sparse=True, reduction='mean')
    optimizer = nn.Adam(model.trainable_params(), learning_rate=1e-3)

    # 定义评估指标
    metrics = {'accuracy': Accuracy()}

    # 创建模型
    model = Model(model, loss_fn=loss_fn, optimizer=optimizer, metrics=metrics)

    # 设置检查点配置
    config_ck = CheckpointConfig(save_checkpoint_steps=1875, keep_checkpoint_max=10)
    ckpoint = ModelCheckpoint(prefix=f"mnist_{model_name}", directory=f"./checkpoints_{model_name}", config=config_ck)

    # 训练模型
    print(f"开始训练{model_name}模型...")
    model.train(epochs, train_dataset, callbacks=[ckpoint, LossMonitor(per_print_times=100),
                                                  TimeMonitor(data_size=train_dataset.get_dataset_size())])
    print(f"{model_name}模型训练完成！")

    return model


# 评估模型
def evaluate_model(model, test_dataset, model_name):
    print(f"开始评估{model_name}模型...")
    result = model.eval(test_dataset)
    print(f"{model_name}模型准确率: {result['accuracy'] * 100:.2f}%")

    # 收集预测结果和真实标签用于混淆矩阵
    y_true = []
    y_pred = []
    for data in test_dataset.create_tuple_iterator():
        images, labels = data
        outputs = model.predict(images)
        predicted = np.argmax(outputs.asnumpy(), axis=1)
        y_true.extend(labels.asnumpy())
        y_pred.extend(predicted)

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

    return result['accuracy'], cm


def main():
    # 下载MNIST数据集（如果需要）
    # 注意：需要手动下载MNIST数据集并放在指定路径
    train_data_path = "./data/MNIST/train"
    test_data_path = "./data/MNIST/test"

    # 为Softmax回归模型创建数据集
    batch_size = 32
    softmax_train_dataset = create_dataset(train_data_path, batch_size=batch_size)
    softmax_test_dataset = create_dataset(test_data_path, batch_size=batch_size)

    # 训练和评估Softmax回归模型
    softmax_model = SoftmaxRegression()
    trained_softmax = train_model(softmax_model, "softmax", softmax_train_dataset, epochs=5)
    softmax_acc, softmax_cm = evaluate_model(trained_softmax, softmax_test_dataset, "Softmax回归")

    # 为前馈神经网络模型创建新的数据集
    nn_train_dataset = create_dataset(train_data_path, batch_size=batch_size)
    nn_test_dataset = create_dataset(test_data_path, batch_size=batch_size)

    # 训练和评估前馈神经网络模型
    nn_model = FeedForwardNN()
    trained_nn = train_model(nn_model, "nn", nn_train_dataset, epochs=3)
    nn_acc, nn_cm = evaluate_model(trained_nn, nn_test_dataset, "前馈神经网络")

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