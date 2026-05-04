import numpy as np

# 真实参数
w_true = 2
b_true = 5
np.random.seed(42)
num_samples = 1000
x = np.random.uniform(0, 10, num_samples)
noise = np.random.normal(0,  num_samples)
y = w_true * x + b_true + noise

def compute_gradient(x_batch, y_batch, w, b):
    y_pred = w * x_batch + b
    error = y_pred - y_batch
    dw = np.dot(x_batch, error) / len(x_batch)
    db = np.sum(error) / len(x_batch)
    return dw, db

def bgd(x, y, learning_rate=0.01, max_iter=1000):
    w, b = 0.0, 0.0
    for _ in range(max_iter):
        dw, db = compute_gradient(x, y, w, b)
        w -= learning_rate * dw
        b -= learning_rate * db
    return w, b

def sgd(x, y, learning_rate=0.001, max_iter=1000):
    w, b = 0.0, 0.0
    n = len(x)
    for _ in range(max_iter):
        idx = np.random.randint(n)
        xi, yi = x[idx], y[idx]
        dw, db = compute_gradient(np.array([xi]), np.array([yi]), w, b)
        w -= learning_rate * dw
        b -= learning_rate * db
    return w, b

def mbgd(x, y, learning_rate=0.001, batch_size=32, max_iter=1000):
    w, b = 0.0, 0.0
    n = len(x)
    for _ in range(max_iter):
        indices = np.random.choice(n, batch_size, replace=True)
        x_batch, y_batch = x[indices], y[indices]
        dw, db = compute_gradient(x_batch, y_batch, w, b)
        w -= learning_rate * dw
        b -= learning_rate * db
    return w, b

# 多次实验
num_experiments = 100
methods = ['BGD', 'SGD', 'MBGD']
results = {method: {'ws': [], 'bs': []} for method in methods}

for method in methods:
    for _ in range(num_experiments):
        if method == 'BGD':
            w_est, b_est = bgd(x, y)
        elif method == 'SGD':
            w_est, b_est = sgd(x, y)
        elif method == 'MBGD':
            w_est, b_est = mbgd(x, y)
        results[method]['ws'].append(w_est)
        results[method]['bs'].append(b_est)

# 计算统计量
for method in methods:
    ws = np.array(results[method]['ws'])
    bs = np.array(results[method]['bs'])
    w_mean, w_var = np.mean(ws), np.var(ws)
    b_mean, b_var = np.mean(bs), np.var(bs)
    print(f"Method: {method}")
    print(f"W偏差: {w_mean - w_true:.6f}, 方差: {w_var:.6f}")
    print(f"B偏差: {b_mean - b_true:.6f}, 方差: {b_var:.6f}\n")
