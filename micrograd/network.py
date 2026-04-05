from micrograd.value import Value
import random

# 
class BaseClass():
    def zero_grad(self):
        for p in self.parameters():
            p.gradient = 0

    def parameters(self):
        return []
    
class Neuron(BaseClass):

    def __init__(self, nin, nonlin=True):
        self.w = [Value(random.uniform(-1,1)) for _ in range(nin)] 
        self.b = Value(random.uniform(-1,1))
        self.nonlin = nonlin

    def __call__(self, X):
        out = sum((w1*x1 for w1,x1 in zip(self.w, X)), self.b)
        return out.relu() if self.nonlin else out
    
    def parameters(self):
        return self.w + [self.b]
    
    def __repr__(self):
        return f"{'Relu' if self.nonlin else 'Linear'} Neuron ({len(self.w)})"
    
class Layer(BaseClass):

    def __init__(self, nin, layer_len, **kwargs):
        self.neurons = [Neuron(nin, **kwargs) for _ in range(layer_len)]
    
    def __call__(self, X):
        out = [n(X) for n in self.neurons]
        return out[0] if len(out) == 1 else out
    
    def parameters(self):
        return [p for n in self.neurons for p in n.parameters()]
    
    def __repr__(self):
        return f"Layer of [{', '.join(str(n) for n in self.neurons)}]"
    

class MLP(BaseClass):

    def __init__ (self, nin, size_of_each_layer, nout):
        mlp_bp = [nin] + size_of_each_layer + [nout]  # mlp blueprint
        self.layers = [Layer(mlp_bp[i], mlp_bp[i+1], nonlin = (i != len(size_of_each_layer))) for i in range(len(size_of_each_layer)+1)]

    def __call__(self, X):

        for layer in self.layers:
            X = layer(X)

        out = X
        return out
    

    def parameters(self):
        return [p for layer in  self.layers for p in layer.parameters()]
    
    def __repr__(self): 
        return f"MLP of [{', '.join(str(layer) for layer in self.layers)}]"
    
