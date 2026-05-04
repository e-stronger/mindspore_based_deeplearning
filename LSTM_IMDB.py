import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import os
import re
import numpy as np
from tqdm import tqdm
from collections import Counter

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


# 配置参数
class Config:
    max_vocab_size = 10000
    max_seq_len = 300
    embed_size = 300
    hidden_size = 128
    num_layers = 3
    batch_size = 256
    test_batch_size = 64
    lr = 5e-3
    epochs = 20


# 文本预处理
def preprocess_text(text):
    text = text.lower()
    text = re.sub(r"[^a-z0-9]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text.split()


# 数据集类
class IMDBDataset(Dataset):
    def __init__(self, data_dir, vocab=None):
        self.texts = []
        self.labels = []

        # 读取数据
        for label_type in ['pos', 'neg']:
            dir_name = os.path.join(data_dir, label_type)
            for fname in os.listdir(dir_name):
                if fname.endswith('.txt'):
                    with open(os.path.join(dir_name, fname), 'r', encoding='utf-8') as f:
                        text = preprocess_text(f.read())
                        self.texts.append(text)
                        self.labels.append(1 if label_type == 'pos' else 0)

        # 构建词汇表
        if vocab is None:
            word_counts = Counter(word for text in self.texts for word in text)
            self.vocab = {'<PAD>': 0, '<UNK>': 1}
            self.vocab.update({word: i + 2 for i, (word, _) in
                               enumerate(word_counts.most_common(Config.max_vocab_size - 2))})
        else:
            self.vocab = vocab

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        text = self.texts[idx]
        # 转换为索引序列并填充/截断
        indices = [self.vocab.get(word, 1) for word in text][:Config.max_seq_len]
        indices += [0] * (Config.max_seq_len - len(indices))
        return torch.LongTensor(indices), torch.tensor(self.labels[idx])


# LSTM模型
class SentimentLSTM(nn.Module):
    def __init__(self, vocab_size):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, Config.embed_size)
        self.lstm = nn.LSTM(Config.embed_size, Config.hidden_size,
                            Config.num_layers, batch_first=True)
        self.fc = nn.Linear(Config.hidden_size, 2)

    def forward(self, x):
        embedded = self.embedding(x)
        lstm_out, _ = self.lstm(embedded)
        out = self.fc(lstm_out[:, -1, :])
        return out


# 训练和评估函数
def train_model(model, train_loader, criterion, optimizer):
    model.train()
    total_loss = 0
    correct = 0
    total = 0

    for inputs, labels in tqdm(train_loader, desc='Training'):
        inputs, labels = inputs.to(device), labels.to(device)

        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        total_loss += loss.item()
        _, predicted = torch.max(outputs.data, 1)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()

    return total_loss / len(train_loader), correct / total


def evaluate(model, loader, criterion):
    model.eval()
    total_loss = 0
    correct = 0
    total = 0

    with torch.no_grad():
        for inputs, labels in tqdm(loader, desc='Evaluating'):
            inputs, labels = inputs.to(device), labels.to(device)
            outputs = model(inputs)
            loss = criterion(outputs, labels)

            total_loss += loss.item()
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()

    return total_loss / len(loader), correct / total


def main():
    # 加载数据
    train_dataset = IMDBDataset('./aclImdb/train')
    test_dataset = IMDBDataset('./aclImdb/test', vocab=train_dataset.vocab)

    # 创建数据加载器
    train_loader = DataLoader(train_dataset, batch_size=Config.batch_size, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=Config.test_batch_size)

    # 初始化模型
    model = SentimentLSTM(len(train_dataset.vocab)).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=Config.lr)

    # 训练循环
    for epoch in range(Config.epochs):
        train_loss, train_acc = train_model(model, train_loader, criterion, optimizer)
        test_loss, test_acc = evaluate(model, test_loader, criterion)

        print(f'Epoch {epoch + 1}/{Config.epochs}:')
        print(f'Train Loss: {train_loss:.4f} | Train Acc: {train_acc * 100:.2f}%')
        print(f'Test Loss: {test_loss:.4f} | Test Acc: {test_acc * 100:.2f}%')

    # 保存模型
    torch.save(model.state_dict(), 'sentiment_lstm.pth')


if __name__ == '__main__':
    main()