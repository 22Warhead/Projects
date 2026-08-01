import numpy as np

class LinearRegression:
    def __init__(self):
        self.weight=None
        self.bias = 0
        self.learningrate = 0.01
        self.lamda = 0.01
            
    def predict(self, X, w, b):
        return X@w+b


    def loss(self, y, y2):
        return np.average((y-y2)**2)

    def train(self, x, y, bias=0, learningrate=0.01, weight=None, iter=1000):
        if weight is not None:
            if weight.shape[0] != x.shape[1]:
                raise ValueError(f"weight has {weight.shape[0]} entries, expected {x.shape[1]}")
            self.weight = weight.copy()
        else:
            self.weight = np.zeros(x.shape[1])
        self.bias = bias
        self.learningrate=learningrate
        for i in range(iter):
            y_pred = self.predict(x, self.weight, self.bias)
            c = -2 * (y-y_pred)
            error = (x.T@c)/x.shape[0]
            self.bias -= np.average(c) * learningrate
            self.weight -= error * learningrate
        print("Training Complete")
class Regularization(LinearRegression):
    def ridge(self, x, y, bias=0, learningrate=0.01, weight=None, lamda=0.01, iter=1000):
        if weight is not None:
            if weight.shape[0] != x.shape[1]:
                raise ValueError(f"weight has {weight.shape[0]} entries, expected {x.shape[1]}")
            self.weight = weight.copy()
        else:
            self.weight = np.zeros(x.shape[1])
        self.bias = bias
        self.lamda = lamda
        self.learningrate=learningrate
        for i in range(iter):
            y_pred = self.predict(x, self.weight, self.bias)
            c = -2 * (y-y_pred)
            error = (x.T@c)/x.shape[0] + lamda * self.weight * 2
            self.bias -= np.average(c) * learningrate
            self.weight -= error * learningrate
        print("Training Complete")

    def lasso(self, x, y, bias=0, learningrate=0.01, weight=None, lamda=0.01, iter=1000):
        if weight is not None:
            if weight.shape[0] != x.shape[1]:
                raise ValueError(f"weight has {weight.shape[0]} entries, expected {x.shape[1]}")
            self.weight = weight.copy()
        else:
            self.weight = np.zeros(x.shape[1])
        self.bias = bias
        self.learningrate=learningrate
        self.lamda = lamda
        for i in range(iter):
            y_pred = self.predict(x, self.weight, self.bias)
            c = -2 * (y-y_pred)
            error = (x.T@c)/x.shape[0] + lamda * np.sign(self.weight)
            self.bias -= np.average(c) * learningrate
            self.weight -= error * learningrate
        print("Training Complete")

np.random.seed(32)
rows, cols = 50, 10
data = np.random.randn(rows, cols)
w_true = np.random.randint(-10, 10, 10)
b_true = 2
y_true = data @ w_true + b_true
data = np.column_stack([data, np.random.randn(rows, 30)])
y = y_true + np.random.randn(rows) * 0.3

n = 40
X_tr, X_te = data[:n], data[n:]
y_tr, y_te = y[:n], y[n:]

m = Regularization()

m.train(X_tr, y_tr, learningrate=0.1, iter=1000)
print("Plain  — train:", m.loss(y_tr, m.predict(X_tr, m.weight, m.bias)),
      "test:", m.loss(y_te, m.predict(X_te, m.weight, m.bias)))
# expect test ≈ 15.66

m.ridge(X_tr, y_tr, learningrate=0.1, lamda=0.109, iter=1000)
print("Ridge  — test:", m.loss(y_te, m.predict(X_te, m.weight, m.bias)))
# expect ≈ 4.20

m.lasso(X_tr, y_tr, learningrate=0.1, lamda=0.109, iter=1000)
print("Lasso  — test:", m.loss(y_te, m.predict(X_te, m.weight, m.bias)))
# expect ≈ 0.06

