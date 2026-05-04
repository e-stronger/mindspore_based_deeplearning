import torch
import torch.nn as nn
import torch.optim as optim
from torchtext.datasets import IMDB
from torchtext.data.utils import get_tokenizer
from torchtext.vocab import GloVe
from torch.utils.data import Dataset, DataLoader
from torch.nn.utils.rnn import pad_sequence
from torchtext.data.functional import to_map_style_dataset
import os
from sklearn.metrics import confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import random

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.backends.cudnn.deterministic = True
# ======= 使用 GloVe 词向量 =======
def load_glove_embedding(embedding_dim=100):
    # 加载 GloVe 词向量，假设使用 100d 的词向量
    glove = GloVe(name='6B', dim=embedding_dim)
    return glove

# ======= IMDB 数据集封装 =======
class IMDBDataset(Dataset):
    def __init__(self, data_iter, vocab, tokenizer, max_len=300):
        self.samples = []
        self.labels = []
        self.vocab = vocab
        self.tokenizer = tokenizer
        self.max_len = max_len
        # 转换为map-style数据集
        self.data = list(data_iter)
        for label, line in self.data:
            tokens = self.tokenizer(line)
            tokens = tokens[:self.max_len]  # 截断
            token_ids = [self.vocab[token] if token in self.vocab else self.vocab['<unk>'] for token in tokens]
            self.samples.append(torch.tensor(token_ids, dtype=torch.long))
            self.labels.append(0 if label == 1 else 1)  # IMDB标签是'pos'和'neg'

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        return self.samples[idx], self.labels[idx]

# padding collate_fn
def collate_fn(batch, pad_idx=1):
    text, labels = zip(*batch)
    text = pad_sequence(text, batch_first=True, padding_value=pad_idx)
    labels = torch.tensor(labels, dtype=torch.long)
    return text, labels

# ======= LSTM 网络结构 =======
class LSTMModel(nn.Module):
    def __init__(self, vocab_size, embedding_dim, hidden_size, num_classes, num_layers=2):
        super(LSTMModel, self).__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim)
        self.lstm = nn.LSTM(
            input_size=embedding_dim,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True
        )
        # 双向LSTM输出维度是 hidden_size * 2
        self.fc = nn.Linear(hidden_size * 2, num_classes)

    def forward(self, x):
        embedded = self.embedding(x)               # (batch, seq_len, embedding_dim)
        lstm_out, _ = self.lstm(embedded)          # (batch, seq_len, hidden_size*2)
        last_output = lstm_out[:, -1, :]           # 取最后时间步的输出
        out = self.fc(last_output)                 # (batch, num_classes)
        return out

# ======= 训练模型 =======
def train_imdb_model():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = get_tokenizer("basic_english")
    glove = load_glove_embedding(embedding_dim=100)

    vocab = glove.stoi.copy()
    if '<unk>' not in vocab:
        vocab['<unk>'] = len(vocab)
    if '<pad>' not in vocab:
        vocab['<pad>'] = len(vocab)
    pad_idx = vocab['<pad>']
    unk_idx = vocab['<unk>']
    vocab_size = len(vocab)

    train_iter, test_iter = to_map_style_dataset(IMDB(split='train')), to_map_style_dataset(IMDB(split='test'))
    train_dataset = IMDBDataset(train_iter, vocab, tokenizer)
    test_dataset = IMDBDataset(test_iter, vocab, tokenizer)

    train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True, collate_fn=lambda x: collate_fn(x, pad_idx))
    test_loader = DataLoader(test_dataset, batch_size=64, shuffle=False, collate_fn=lambda x: collate_fn(x, pad_idx))

    hidden_size = 256
    num_epochs = 20
    embedding_dim = 100
    model = LSTMModel(vocab_size, embedding_dim, hidden_size, 2).to(device)

    with torch.no_grad():
        for word, idx in vocab.items():
            if word in glove.stoi:
                model.embedding.weight[idx] = glove.vectors[glove.stoi[word]]
            else:
                model.embedding.weight[idx] = torch.randn(embedding_dim)

    model.embedding.weight.requires_grad = False
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    criterion = nn.CrossEntropyLoss()

    best_acc = 0.0
    save_dir = "saved_models"
    os.makedirs(save_dir, exist_ok=True)
    best_model_path = os.path.join(save_dir, "best_model.pth")

    # === 用于记录每个 epoch 的训练和测试结果 ===
    train_losses, test_losses = [], []
    train_accuracies, test_accuracies = [], []

    for epoch in range(num_epochs):
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0
        for text, labels in train_loader:
            text, labels = text.to(device), labels.to(device)
            outputs = model(text)
            loss = criterion(outputs, labels)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            running_loss += loss.item() * text.size(0)
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()

        train_loss = running_loss / len(train_loader.dataset)
        train_acc = 100 * correct / total
        train_losses.append(train_loss)
        train_accuracies.append(train_acc)

        model.eval()
        test_correct = 0
        test_total = 0
        test_loss = 0.0
        all_preds = []
        all_labels = []

        with torch.no_grad():
            for text, labels in test_loader:
                text, labels = text.to(device), labels.to(device)
                outputs = model(text)
                loss = criterion(outputs, labels)
                test_loss += loss.item() * text.size(0)
                _, predicted = torch.max(outputs.data, 1)
                test_total += labels.size(0)
                test_correct += (predicted == labels).sum().item()
                all_preds.extend(predicted.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())

        test_loss = test_loss / len(test_loader.dataset)
        test_acc = 100 * test_correct / test_total
        test_losses.append(test_loss)
        test_accuracies.append(test_acc)

        if test_acc > best_acc:
            best_acc = test_acc
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'loss': test_loss,
                'acc': test_acc,
            }, best_model_path)
            print(f"New best model saved at epoch {epoch + 1} with accuracy {test_acc:.2f}%")

        print(f"Epoch [{epoch + 1}/{num_epochs}]")
        print(f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.2f}%")
        print(f"Test Loss: {test_loss:.4f} | Test Acc: {test_acc:.2f}%")
        print("-" * 60)

    # === 最后一次测试的混淆矩阵绘图 ===
    cm = confusion_matrix(all_labels, all_preds)
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=['neg', 'pos'], yticklabels=['neg', 'pos'])
    plt.title('Confusion Matrix on Test Set')
    plt.xlabel('Predicted')
    plt.ylabel('True')
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, "confusion_matrix.png"))
    plt.show()

    # === 可选：绘制训练曲线 ===
    plt.figure(figsize=(10, 4))
    plt.subplot(1, 2, 1)
    plt.plot(train_losses, label='Train Loss')
    plt.plot(test_losses, label='Test Loss')
    plt.legend()
    plt.title("Loss Curve")

    plt.subplot(1, 2, 2)
    plt.plot(train_accuracies, label='Train Acc')
    plt.plot(test_accuracies, label='Test Acc')
    plt.legend()
    plt.title("Accuracy Curve")

    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, "training_curves.png"))
    plt.show()


train_imdb_model()
