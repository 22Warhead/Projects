import numpy as np


class LinearRegression:
    def __init__(self):
        self.weight = None
        self.learningRate = 0.01
        self.bias = 0
    def predict(self, X, w, b):
        return X@w + b
    
    def valueProblem(self):
        raise ValueError("Mismatch shape in arguements Provided")

    def loss(self, y, y_pred):
        if y.shape != y_pred.shape:
            self.valueProblem()
        return sum((y-y_pred)**2)/y.shape[0]
    
    def train(self, X, y, bias=0, learningRate=0.01, weight=None, iter=1000):
        
        rows = X.shape[0]
        cols = X.shape[1]
        self.weight = np.zeros(cols)
        self.bias = bias
        for i in range(iter):
            y_pred = self.predict(X, self.weight, self.bias)
            c = -2*(y-y_pred)
            error =  (X.T@c)/rows
            self.bias -= learningRate * sum(c)/rows
            self.weight -= error * learningRate

    def normalEquation(self, X, y):
        X = np.column_stack([X, np.ones(X.shape[0], dtype=np.float64)])
        return np.linalg.solve(X.T@X, X.T@y)



rows = 10000
cols = 10

np.random.seed(42)
trueBias = np.random.randn()*np.random.randint(low=1, high=10)
# rng = np.random.default_rng(42)
trueWeights = np.random.randn(cols)*10
data = np.random.randn(rows, cols)*np.random.randint(low=1, high=100)
model = LinearRegression()
realValues = model.predict(data, trueWeights, trueBias)
trueValues = model.predict(data, trueWeights, trueBias)
y = trueValues + np.random.randn(rows) * 0.2

print("True Bias: ", trueBias, "\nTrue Weights: ", trueWeights)
print("True Loss: ", model.loss(trueValues, y))
print("Zero Loss: ", model.loss(trueValues, model.predict(data, np.zeros(cols, dtype=np.float64), 0)))

model.train(data, y)

print("Gotten Weight", model.weight)
print("Gotter Bias", model.bias)


new = LinearRegression()

n = int(0.8 * rows)
x_Train, x_Test, y_Train, y_test = data[:n], data[n:], y[:n], y[n:]

new.train(x_Train, y_Train)


print("True loss: ", new.loss(y_test, trueValues[n:]), "\nTrained Loss : ", new.loss(new.predict(x_Test, new.weight, new.bias), y_test))
gd = new.normalEquation(x_Train, y_Train)
gdWeight = gd[:-1]
gd_bias = gd[-1]
print("Gradient Descent Weight: ", gdWeight)
print("Gradient Descent Bias: ", gd_bias)