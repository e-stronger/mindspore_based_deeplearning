import numpy as np
from sklearn import datasets
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# 加载数据集
iris = datasets.load_iris()
X = iris.data[:, :2]  # 只取前两个特征
y = iris.target

# 划分训练集和测试集
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

# 数据标准化
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)


# 交叉熵损失计算函数
def cross_entropy_loss(y_true, y_pred_prob):
    epsilon = 1e-15
    y_pred_prob = np.clip(y_pred_prob, epsilon, 1 - epsilon)
    return -np.mean(np.sum(y_true * np.log(y_pred_prob), axis=1))


# 1. Logistic回归 (二分类，只处理前两类)
class LogisticRegression:
    def __init__(self, learning_rate=0.01, n_iter=1000):
        self.learning_rate = learning_rate
        self.n_iter = n_iter
        self.weights = None
        self.bias = None

    def sigmoid(self, z):
        return 1 / (1 + np.exp(-z))

    def fit(self, X, y):
        # 只处理二分类问题
        self.classes_ = np.unique(y[y != 2])
        X = X[y != 2]
        y = y[y != 2]

        n_samples, n_features = X.shape
        self.weights = np.zeros(n_features)
        self.bias = 0

        for _ in range(self.n_iter):
            linear_model = np.dot(X, self.weights) + self.bias
            y_pred = self.sigmoid(linear_model)

            dw = (1 / n_samples) * np.dot(X.T, (y_pred - y))
            db = (1 / n_samples) * np.sum(y_pred - y)

            self.weights -= self.learning_rate * dw
            self.bias -= self.learning_rate * db

    def predict_proba(self, X):
        linear_model = np.dot(X, self.weights) + self.bias
        y_pred = self.sigmoid(linear_model)
        return np.column_stack([1 - y_pred, y_pred])

    def predict(self, X):
        proba = self.predict_proba(X)
        return np.argmax(proba, axis=1)


# 2. Softmax回归 (多分类)
class SoftmaxRegression:
    def __init__(self, learning_rate=0.01, n_iter=1000):
        self.learning_rate = learning_rate
        self.n_iter = n_iter
        self.weights = None
        self.bias = None

    def softmax(self, z):
        exp_z = np.exp(z - np.max(z, axis=1, keepdims=True))
        return exp_z / np.sum(exp_z, axis=1, keepdims=True)

    def fit(self, X, y):
        self.classes_ = np.unique(y)
        n_samples, n_features = X.shape
        n_classes = len(self.classes_)

        # 将y转换为one-hot编码
        y_onehot = np.zeros((n_samples, n_classes))
        y_onehot[np.arange(n_samples), y] = 1

        self.weights = np.zeros((n_features, n_classes))
        self.bias = np.zeros(n_classes)

        for _ in range(self.n_iter):
            linear_model = np.dot(X, self.weights) + self.bias
            y_pred = self.softmax(linear_model)

            dw = (1 / n_samples) * np.dot(X.T, (y_pred - y_onehot))
            db = (1 / n_samples) * np.sum(y_pred - y_onehot, axis=0)

            self.weights -= self.learning_rate * dw
            self.bias -= self.learning_rate * db

    def predict_proba(self, X):
        linear_model = np.dot(X, self.weights) + self.bias
        return self.softmax(linear_model)

    def predict(self, X):
        proba = self.predict_proba(X)
        return np.argmax(proba, axis=1)


# 3. 感知机
class Perceptron:
    def __init__(self, learning_rate=0.01, n_iter=1000):
        self.learning_rate = learning_rate
        self.n_iter = n_iter
        self.weights = None
        self.bias = None

    def fit(self, X, y):
        # 感知机是二分类模型，我们只处理前两类
        self.classes_ = np.unique(y[y != 2])
        X = X[y != 2]
        y = y[y != 2]
        y = np.where(y == 0, -1, 1)  # 转换为-1和1

        n_samples, n_features = X.shape
        self.weights = np.zeros(n_features)
        self.bias = 0

        for _ in range(self.n_iter):
            for idx, x_i in enumerate(X):
                linear_output = np.dot(x_i, self.weights) + self.bias
                y_pred = np.sign(linear_output)

                if y_pred * y[idx] <= 0:
                    self.weights += self.learning_rate * y[idx] * x_i
                    self.bias += self.learning_rate * y[idx]

    def predict(self, X):
        linear_output = np.dot(X, self.weights) + self.bias
        y_pred = np.sign(linear_output)
        return np.where(y_pred == -1, 0, 1)


# 4. 支持向量机 (使用梯度下降实现)
class SVM:
    def __init__(self, learning_rate=0.001, n_iter=1000, C=1.0):
        self.learning_rate = learning_rate
        self.n_iter = n_iter
        self.C = C
        self.weights = None
        self.bias = None

    def fit(self, X, y):
        # SVM是二分类模型，我们只处理前两类
        self.classes_ = np.unique(y[y != 2])
        X = X[y != 2]
        y = y[y != 2]
        y = np.where(y == 0, -1, 1)  # 转换为-1和1

        n_samples, n_features = X.shape
        self.weights = np.zeros(n_features)
        self.bias = 0

        for _ in range(self.n_iter):
            for idx, x_i in enumerate(X):
                condition = y[idx] * (np.dot(x_i, self.weights) + self.bias) >= 1
                if condition:
                    dw = self.weights
                    db = 0
                else:
                    dw = self.weights - self.C * y[idx] * x_i
                    db = -self.C * y[idx]

                self.weights -= self.learning_rate * dw
                self.bias -= self.learning_rate * db

    def predict(self, X):
        linear_output = np.dot(X, self.weights) + self.bias
        return np.where(linear_output < 0, 0, 1)


# 训练和评估模型
def train_and_evaluate(models, X_train, y_train, X_test, y_test):
    results = []

    for name, model in models.items():
        print(f"\nTraining {name}...")
        # 训练模型
        model.fit(X_train, y_train)

        # 预测
        train_pred = model.predict(X_train)
        test_pred = model.predict(X_test)

        # 对于二分类模型，我们只考虑前两类
        if len(model.classes_) == 2:
            # 筛选出前两类的样本
            train_mask = (y_train != 2)
            test_mask = (y_test != 2)

            X_train_sub = X_train[train_mask]
            y_train_sub = y_train[train_mask]
            X_test_sub = X_test[test_mask]
            y_test_sub = y_test[test_mask]

            # 重新预测
            train_pred = model.predict(X_train_sub)
            test_pred = model.predict(X_test_sub)

            # 计算概率 (对于不支持概率预测的模型，我们使用简单的转换)
            if hasattr(model, 'predict_proba'):
                train_proba = model.predict_proba(X_train_sub)
                test_proba = model.predict_proba(X_test_sub)
            else:
                train_proba = np.zeros((len(X_train_sub), 2))
                train_proba[np.arange(len(X_train_sub)), train_pred] = 1

                test_proba = np.zeros((len(X_test_sub), 2))
                test_proba[np.arange(len(X_test_sub)), test_pred] = 1

            # 将y转换为one-hot编码
            y_train_onehot = np.zeros((len(y_train_sub), 2))
            y_train_onehot[np.arange(len(y_train_sub)), y_train_sub] = 1

            y_test_onehot = np.zeros((len(y_test_sub), 2))
            y_test_onehot[np.arange(len(y_test_sub)), y_test_sub] = 1
        else:
            # 多分类模型
            if hasattr(model, 'predict_proba'):
                train_proba = model.predict_proba(X_train)
                test_proba = model.predict_proba(X_test)
            else:
                train_proba = np.zeros((len(X_train), len(model.classes_)))
                train_proba[np.arange(len(X_train)), train_pred] = 1

                test_proba = np.zeros((len(X_test), len(model.classes_)))
                test_proba[np.arange(len(X_test)), test_pred] = 1

            # 将y转换为one-hot编码
            y_train_onehot = np.zeros((len(y_train), len(model.classes_)))
            y_train_onehot[np.arange(len(y_train)), y_train] = 1

            y_test_onehot = np.zeros((len(y_test), len(model.classes_)))
            y_test_onehot[np.arange(len(y_test)), y_test] = 1

        # 计算交叉熵损失
        train_loss = cross_entropy_loss(y_train_onehot, train_proba)
        test_loss = cross_entropy_loss(y_test_onehot, test_proba)

        # 计算准确率
        if len(model.classes_) == 2:
            train_acc = np.mean(train_pred == y_train_sub)
            test_acc = np.mean(test_pred == y_test_sub)
        else:
            train_acc = np.mean(train_pred == y_train)
            test_acc = np.mean(test_pred == y_test)

        results.append({
            'Model': name,
            'Train Loss': train_loss,
            'Test Loss': test_loss,
            'Train Accuracy': train_acc,
            'Test Accuracy': test_acc
        })

    return results


# 定义模型
models = {
    'Logistic Regression': LogisticRegression(),
    'Softmax Regression': SoftmaxRegression(),
    'Perceptron': Perceptron(),
    'SVM': SVM()
}

# 训练和评估
results = train_and_evaluate(models, X_train, y_train, X_test, y_test)

# 打印结果
print("\n模型对比:")
print("{:<20} {:<15} {:<15} {:<15} {:<15}".format(
    'Model', 'Train Loss', 'Test Loss', 'Train Acc', 'Test Acc'))
for res in results:
    print("{:<20} {:<15.4f} {:<15.4f} {:<15.4f} {:<15.4f}".format(
        res['Model'], res['Train Loss'], res['Test Loss'],
        res['Train Accuracy'], res['Test Accuracy']))
