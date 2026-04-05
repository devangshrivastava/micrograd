from micrograd.network import Neuron, Layer, MLP
import random

# reproducibility
random.seed(42)

# 20 data points, each with 3 input features
X = [
    [2.0, 3.0, -1.0],
    [3.0, -1.0, 0.5],
    [0.5, 1.0, 1.0],
    [1.0, 1.0, -1.0],
    [-1.0, 2.0, 3.0],
    [4.0, 0.0, -2.0],
    [1.5, -0.5, 2.0],
    [2.5, 2.0, 1.0],
    [-2.0, 1.0, 0.0],
    [0.0, -1.0, 2.0],
    [3.5, 2.5, -0.5],
    [-1.5, 2.5, 1.5],
    [2.2, -1.2, 0.3],
    [1.1, 0.7, -2.2],
    [-0.5, -1.5, 2.5],
    [4.5, 1.0, 1.5],
    [0.8, 2.2, -1.1],
    [-2.2, 0.4, 3.3],
    [1.7, -0.8, 2.4],
    [2.9, 1.3, -0.7],
]

# 20 target outputs
# these are scalar outputs, one for each input point
Y = [
    1.0, -1.0, -1.0, 1.0, 1.0,
    -1.0, 1.0, 1.0, -1.0, -1.0,
    1.0, 1.0, -1.0, -1.0, 1.0,
    1.0, 1.0, -1.0, 1.0, 1.0
]

model = Neuron(3, nonlin=False)
model = MLP(3, [4, 4], 1)


learning_rate = 0.05
epochs = 100

for epoch in range(epochs):
    # forward pass
    preds = [model(x) for x in X]

    losses = [(pred-y)**2 for pred,y in zip(preds,Y)]
    loss = sum(losses)/len(losses)

    model.zero_grad()
    loss.backprop()

    for p in model.parameters():
        p.data += -learning_rate * p.gradient

    print(f"Epoch {epoch+1}: loss = {loss.data:.6f}")


# final predictions
print("\nFinal predictions:")
for x, y in zip(X, Y):
    pred = model(x)
    print(f"Input: {x}, Target: {y}, Predicted: {pred.data:.4f}")
