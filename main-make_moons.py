from micrograd.network import MLP
import random
from sklearn.datasets import make_moons

# reproducibility
random.seed(42)

# generate dataset
X, Y = make_moons(n_samples=200, noise=0.1, random_state=42)

# convert numpy arrays to normal Python lists
X = X.tolist()
Y = Y.tolist()

# convert labels from 0/1 to -1/+1
Y = [1.0 if y == 1 else -1.0 for y in Y]

# model: 2 input features -> hidden layers -> 1 output
model = MLP(2, [16, 16], 1)

learning_rate = 0.05
epochs = 20

for epoch in range(epochs):
    # forward pass
    preds = [model(x) for x in X]

    # mean squared error
    losses = [(pred - y) ** 2 for pred, y in zip(preds, Y)]
    loss = sum(losses) / len(losses)

    # backward
    model.zero_grad()
    loss.backprop()

    # update parameters
    for p in model.parameters():
        p.data -= learning_rate * p.gradient

    if epoch % 10 == 0 or epoch == epochs - 1:
        # accuracy
        correct = 0
        for pred, y in zip(preds, Y):
            predicted_class = 1.0 if pred.data > 0 else -1.0
            if predicted_class == y:
                correct += 1
        acc = correct / len(Y) * 100

        print(f"Epoch {epoch+1}: loss = {loss.data:.6f}, acc = {acc:.2f}%")

# final predictions
print("\nSample predictions:")
for i in range(10):
    pred = model(X[i])
    pred_class = 1 if pred.data > 0 else 0
    true_class = 1 if Y[i] == 1.0 else 0
    print(f"X={X[i]}, raw_pred={pred.data:.4f}, pred_class={pred_class}, true={true_class}")