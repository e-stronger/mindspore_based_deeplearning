import os
import math
import gensim
import argparse
import numpy as np
import mindspore.dataset as ds
import mindspore.ops as ops
from itertools import chain
from easydict import EasyDict as edict
from mindspore import Model
from mindspore import Tensor, nn, context, Parameter
from mindspore.nn import Accuracy
from mindspore.mindrecord import FileWriter
from mindspore.common.initializer import initializer
from mindspore.train.serialization import load_checkpoint, load_param_into_net
from mindspore.train.callback import CheckpointConfig, ModelCheckpoint, TimeMonitor, LossMonitor
import shutil
from sklearn.metrics import confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns

# 清理预处理目录
if os.path.exists('./preprocess'):
    shutil.rmtree('./preprocess')

# 设置命令行参数
parser = argparse.ArgumentParser(description='MindSpore LSTM Example')
parser.add_argument('--preprocess', type=str, default='false', choices=['true', 'false'],
                    help='whether to preprocess data.')
parser.add_argument('--aclimdb_path', type=str, default="./aclImdb",
                    help='path where the dataset is stored.')
parser.add_argument('--glove_path', type=str, default="./glove",
                    help='path where the GloVe is stored.')
parser.add_argument('--preprocess_path', type=str, default="./preprocess",
                    help='path where the pre-process data is stored.')
parser.add_argument('--ckpt_path', type=str, default="./",
                    help='the path to save the checkpoint file.')
parser.add_argument('--pre_trained', type=str, default=None,
                    help='the pretrained checkpoint file path.')
parser.add_argument('--device_target', type=str, default="Ascend", choices=['GPU', 'CPU', 'Ascend'],
                    help='the target device to run, support "GPU", "CPU","Ascend". Default: "Ascend".')
args = parser.parse_args(['--device_target', 'CPU', '--preprocess', 'true'])

# 设置运行环境
context.set_context(
    mode=context.GRAPH_MODE,
    save_graphs=False,
    device_target='CPU'
)

# 配置参数
lstm_cfg = edict({
    'num_classes': 2,  # 分类类别为2
    'learning_rate': 0.1,  # 学习率
    'momentum': 0.9,  # 动量系数
    'num_epochs': 10,  # 训练次数
    'batch_size': 32,  # 批大小
    'embed_size': 200,  # 词向量长度为200
    'num_hiddens': 128,  # 隐藏层神经元数量
    'num_layers': 1,  # 隐藏层数量
    'bidirectional': False,  # 是否双向
    'save_checkpoint_steps': 390 * 5,
    'keep_checkpoint_max': 10
})
cfg = lstm_cfg


class ImdbParser():
    """将aclImdb数据解析为特征和标签"""

    def __init__(self, imdb_path, glove_path, embed_size=200):
        self.__segs = ['train', 'test']  # 分训练集和测试集
        self.__label_dic = {'pos': 1, 'neg': 0}  # 正例为1，负例为0
        self.__imdb_path = imdb_path
        self.__glove_dim = embed_size
        self.__glove_file = os.path.join(glove_path, 'glove.6B.' + str(self.__glove_dim) + 'd.txt')

        # 属性初始化
        self.__imdb_datas = {}
        self.__features = {}
        self.__labels = {}
        self.__vacab = {}
        self.__word2idx = {}
        self.__weight_np = {}
        self.__wvmodel = None

    def parse(self):
        """将imdb数据解析到内存中"""
        self.__wvmodel = gensim.models.KeyedVectors.load_word2vec_format(self.__glove_file)

        for seg in self.__segs:
            self.__parse_imdb_datas(seg)
            self.__parse_features_and_labels(seg)
            self.__gen_weight_np(seg)

    def __parse_imdb_datas(self, seg):
        """从模型txt文件读取数据"""
        data_lists = []
        for label_name, label_id in self.__label_dic.items():
            sentence_dir = os.path.join(self.__imdb_path, seg, label_name)
            for file in os.listdir(sentence_dir):
                with open(os.path.join(sentence_dir, file), mode='r', encoding='utf8') as f:
                    sentence = f.read().replace('\n', '')
                    data_lists.append([sentence, label_id])
        self.__imdb_datas[seg] = data_lists

    def __parse_features_and_labels(self, seg):
        """解析特征和标签"""
        features = []
        labels = []
        for sentence, label in self.__imdb_datas[seg]:
            features.append(sentence)
            labels.append(label)

        self.__features[seg] = features
        self.__labels[seg] = labels

        # 更新特性到tokenized
        self.__updata_features_to_tokenized(seg)
        # 解析vacab
        self.__parse_vacab(seg)
        # 编码特征
        self.__encode_features(seg)
        # padding
        self.__padding_features(seg)

    def __updata_features_to_tokenized(self, seg):
        tokenized_features = []
        for sentence in self.__features[seg]:
            tokenized_sentence = [word.lower() for word in sentence.split(" ")]
            tokenized_features.append(tokenized_sentence)
        self.__features[seg] = tokenized_features

    def __parse_vacab(self, seg):
        tokenized_features = self.__features[seg]
        vocab = set(chain(*tokenized_features))
        self.__vacab[seg] = vocab

        word_to_idx = {word: i + 1 for i, word in enumerate(vocab)}
        word_to_idx['<unk>'] = 0
        self.__word2idx[seg] = word_to_idx

    def __encode_features(self, seg):
        word_to_idx = self.__word2idx['train']
        encoded_features = []
        for tokenized_sentence in self.__features[seg]:
            encoded_sentence = []
            for word in tokenized_sentence:
                encoded_sentence.append(word_to_idx.get(word, 0))
            encoded_features.append(encoded_sentence)
        self.__features[seg] = encoded_features

    def __padding_features(self, seg, maxlen=200, pad=0):
        padded_features = []
        for feature in self.__features[seg]:
            if len(feature) >= maxlen:
                padded_feature = feature[:maxlen]
            else:
                padded_feature = feature
                while len(padded_feature) < maxlen:
                    padded_feature.append(pad)
            padded_features.append(padded_feature)
        self.__features[seg] = padded_features

    def __gen_weight_np(self, seg):
        weight_np = np.zeros((len(self.__word2idx[seg]), self.__glove_dim), dtype=np.float32)
        for word, idx in self.__word2idx[seg].items():
            if word not in self.__wvmodel:
                continue
            word_vector = self.__wvmodel.get_vector(word)
            weight_np[idx, :] = word_vector
        self.__weight_np[seg] = weight_np

    def get_datas(self, seg):
        features = np.array(self.__features[seg]).astype(np.int32)
        labels = np.array(self.__labels[seg]).astype(np.int32)
        weight = np.array(self.__weight_np[seg])
        return features, labels, weight


def _convert_to_mindrecord(data_home, features, labels, weight_np=None, training=True):
    """将IMDB转化为mindrecord数据"""
    if weight_np is not None:
        np.savetxt(os.path.join(data_home, 'weight.txt'), weight_np)

    schema_json = {"id": {"type": "int32"},
                   "label": {"type": "int32"},
                   "feature": {"type": "int32", "shape": [-1]}}

    data_dir = os.path.join(data_home, "aclImdb_train.mindrecord")
    if not training:
        data_dir = os.path.join(data_home, "aclImdb_test.mindrecord")

    def get_imdb_data(features, labels):
        data_list = []
        for i, (label, feature) in enumerate(zip(labels, features)):
            data_json = {"id": i,
                         "label": int(label),
                         "feature": feature.reshape(-1)}
            data_list.append(data_json)
        return data_list

    writer = FileWriter(data_dir, shard_num=4)
    data = get_imdb_data(features, labels)
    writer.add_schema(schema_json, "nlp_schema")
    writer.add_index(["id", "label"])
    writer.write_raw_data(data)
    writer.commit()


def convert_to_mindrecord(embed_size, aclimdb_path, preprocess_path, glove_path):
    """将IMDB数据集转化为mindrecord数据格式"""
    parser = ImdbParser(aclimdb_path, glove_path, embed_size)
    parser.parse()

    if not os.path.exists(preprocess_path):
        print(f"preprocess path {preprocess_path} is not exist")
        os.makedirs(preprocess_path)

    # 训练集
    train_features, train_labels, train_weight_np = parser.get_datas('train')
    _convert_to_mindrecord(preprocess_path, train_features, train_labels, train_weight_np)

    # 测试集
    test_features, test_labels, _ = parser.get_datas('test')
    _convert_to_mindrecord(preprocess_path, test_features, test_labels, training=False)


if args.preprocess == "true":
    print("============== Starting Data Pre-processing ==============")
    convert_to_mindrecord(cfg.embed_size, args.aclimdb_path, args.preprocess_path, args.glove_path)
    print("======================= Successful =======================")


def lstm_create_dataset(data_home, batch_size, repeat_num=1, training=True):
    """创建数据集"""
    ds.config.set_seed(1)
    data_dir = os.path.join(data_home, "aclImdb_train.mindrecord0")
    if not training:
        data_dir = os.path.join(data_home, "aclImdb_test.mindrecord0")

    data_set = ds.MindDataset(data_dir, columns_list=["feature", "label"], num_parallel_workers=4)
    data_set = data_set.shuffle(buffer_size=data_set.get_dataset_size())
    data_set = data_set.batch(batch_size=batch_size, drop_remainder=True)
    data_set = data_set.repeat(count=repeat_num)
    return data_set


# 创建训练和测试数据集
ds_train = lstm_create_dataset(args.preprocess_path, cfg.batch_size)
ds_eval = lstm_create_dataset(args.preprocess_path, cfg.batch_size, training=False)

# 打印第一批的标签以及第一批第一个数据的特征
iterator = ds_train.create_dict_iterator()._get_next()
first_batch_label = iterator["label"].asnumpy()
first_batch_first_feature = iterator["feature"].asnumpy()[0]
print(f"The first batch contains label below:\n{first_batch_label}\n")
print(f"The feature of the first item in the first batch is below vector:\n{first_batch_first_feature}")


def lstm_default_state(batch_size, hidden_size, num_layers, bidirectional):
    """初始化默认状态"""
    num_directions = 2 if bidirectional else 1
    h = Tensor(np.zeros((num_layers * num_directions, batch_size, hidden_size)).astype(np.float32))
    c = Tensor(np.zeros((num_layers * num_directions, batch_size, hidden_size)).astype(np.float32))
    return h, c


class SentimentNet(nn.Cell):
    """定义情感分析网络"""

    def __init__(self,
                 vocab_size,
                 embed_size,
                 num_hiddens,
                 num_layers,
                 bidirectional,
                 num_classes,
                 weight,
                 batch_size):
        super(SentimentNet, self).__init__()
        # 词嵌入层
        self.embedding = nn.Embedding(vocab_size,
                                      embed_size,
                                      embedding_table=weight)
        self.embedding.embedding_table.requires_grad = False
        self.trans = ops.Transpose()
        self.perm = (1, 0, 2)
        self.squeeze = ops.Squeeze(0)

        # 使用内置LSTM
        self.encoder = nn.LSTM(
            input_size=embed_size,
            hidden_size=num_hiddens,
            num_layers=num_layers,
            has_bias=True,
            bidirectional=bidirectional,
            batch_first=False
        )

        # 初始化隐藏状态
        num_directions = 2 if bidirectional else 1
        self.h0, self.c0 = lstm_default_state(batch_size, num_hiddens, num_layers, bidirectional)

        self.concat = ops.Concat(1)

        # 全连接层
        if bidirectional:
            self.decoder = nn.Dense(num_hiddens * 2, num_classes)
        else:
            self.decoder = nn.Dense(num_hiddens, num_classes)

    def construct(self, inputs):
        # 词嵌入
        embeddings = self.embedding(inputs)
        embeddings = self.trans(embeddings, self.perm)

        # LSTM处理
        output, (hn, cn) = self.encoder(embeddings, (self.h0, self.c0))

        # 取最后一个时间步的输出
        outputs = self.decoder(self.squeeze(output[-1:]))
        return outputs


# 加载词向量权重
embedding_table = np.loadtxt(os.path.join(args.preprocess_path, "weight.txt")).astype(np.float32)
network = SentimentNet(
    vocab_size=embedding_table.shape[0],
    embed_size=cfg.embed_size,
    num_hiddens=cfg.num_hiddens,
    num_layers=cfg.num_layers,
    bidirectional=cfg.bidirectional,
    num_classes=cfg.num_classes,
    weight=Tensor(embedding_table),
    batch_size=cfg.batch_size
)

# 定义损失函数和优化器
loss = nn.SoftmaxCrossEntropyWithLogits(sparse=True, reduction='mean')
opt = nn.Momentum(network.trainable_params(), cfg.learning_rate, cfg.momentum)

from mindspore.train.callback import Callback


class EvalCallBack(Callback):
    """自定义评估回调"""

    def __init__(self, model, eval_dataset, eval_per_epoch, epoch_per_eval):
        self.model = model
        self.eval_dataset = eval_dataset
        self.eval_per_epoch = eval_per_epoch
        self.epoch_per_eval = epoch_per_eval

    def epoch_end(self, run_context):
        cb_param = run_context.original_args()
        cur_epoch = cb_param.cur_epoch_num
        if cur_epoch % self.eval_per_epoch == 0:
            acc = self.model.eval(self.eval_dataset, dataset_sink_mode=False)
            self.epoch_per_eval["epoch"].append(cur_epoch)
            self.epoch_per_eval["acc"].append(acc["acc"])
            print(acc)


# 训练模型
model = Model(network, loss, opt, {'acc': Accuracy()})
loss_cb = LossMonitor()
print("============== Starting Training ==============")

# 训练回调配置
config_ck = CheckpointConfig(
    save_checkpoint_steps=cfg.save_checkpoint_steps,
    keep_checkpoint_max=cfg.keep_checkpoint_max
)
ckpoint_cb = ModelCheckpoint(prefix="lstm", directory=args.ckpt_path, config=config_ck)
time_cb = TimeMonitor(data_size=ds_train.get_dataset_size())

# 添加评估回调
epoch_per_eval = {"epoch": [], "acc": []}
eval_cb = EvalCallBack(model, ds_eval, 1, epoch_per_eval)

# 开始训练
model.train(
    cfg.num_epochs,
    ds_train,
    callbacks=[time_cb, ckpoint_cb, loss_cb, eval_cb],
    dataset_sink_mode=False
)

print("============== Training Success ==============")

# 测试模型
print("============== Starting Testing ==============")
# 收集所有预测结果和真实标签
all_preds = []
all_labels = []

# 创建评估数据集的迭代器
eval_iter = ds_eval.create_dict_iterator()
for item in eval_iter:
    features = item["feature"]
    labels = item["label"]
    # 模型前向传播得到预测logits
    logits = network(features)
    # 获取预测类别（取最大概率的索引）
    preds = ops.Argmax(axis=1)(logits).asnumpy()
    # 收集预测结果和真实标签
    all_preds.extend(preds.tolist())
    all_labels.extend(labels.asnumpy().tolist())

# 计算混淆矩阵
cm = confusion_matrix(all_labels, all_preds)

# 可视化混淆矩阵
plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=['Negative', 'Positive'],
            yticklabels=['Negative', 'Positive'])
plt.xlabel('Predicted')
plt.ylabel('True')
plt.title('Confusion Matrix')
plt.show()

ds_eval = lstm_create_dataset(args.preprocess_path, cfg.batch_size, training=False)
param_dict = load_checkpoint(os.path.join(args.ckpt_path, 'lstm-10_781.ckpt'))
load_param_into_net(network, param_dict)
acc = model.eval(ds_eval, dataset_sink_mode=False)
print(f"Test Accuracy: {acc}")