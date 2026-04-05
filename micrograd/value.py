"""
This will be used to define value object. We define value object because it makes certain feature such as back propogation easier. 
"""


class Value:
    def __init__ (self, data, prev_nodes = ()):
        self.data = data
        self.prev_nodes = set(prev_nodes)
        self.gradient = 0
        self.chain_rule_for_children = lambda: None

    def __add__(self, other): # self + add
        other= other if isinstance(other, Value) else Value(other)
        out = Value(other.data + self.data, prev_nodes=(self, other))

        def chain_rule_for_children():
            self.gradient += out.gradient
            other.gradient += out.gradient
        
        out.chain_rule_for_children = chain_rule_for_children

        return out
    
    def __mul__(self, other): # self * other
        other= other if isinstance(other, Value) else Value(other)
        out = Value(other.data * self.data, prev_nodes=(self, other))

        def chain_rule_for_children():
            self.gradient += out.gradient * other.data
            other.gradient += out.gradient * self.data
        
        out.chain_rule_for_children = chain_rule_for_children

        return out

    
    def relu(self):
        out = Value(self.data if self.data > 0 else 0, prev_nodes=(self,))


        def chain_rule_for_children():
            self.gradient += (out.data > 0) * out.gradient
        
        out.chain_rule_for_children = chain_rule_for_children
        return out
        # val = self.data if self.data > 0 else 0
 

    def backprop(self):
        
        # build topological order of neural network
        backprop_order = []
        visited = set()

        def topo(v):
            if v not in visited:
                visited.add(v)
                for child in v.prev_nodes:
                    topo(child)
                backprop_order.append(v)
        
        
        topo(self)
        self.gradient = 1 # seed
        for node in reversed(backprop_order):
            node.chain_rule_for_children()
    
    def __pow__(self, val):
        assert isinstance(val, (int, float)), "only supporting int/float powers for now"
        out = Value(self.data ** val, prev_nodes= (self,))
        def chain_rule_for_children():
            self.gradient += (val * self.data ** (val - 1)) * out.gradient
        out.chain_rule_for_children = chain_rule_for_children

        return out

    def __radd__(self, other): # other + self
        return self + other

    def __rmul__(self, other): # other * self
        return self * other

    def __neg__(self): # -self
        return self * -1
        
    def __sub__(self, other): # self - other
        return self + (-other)

    def __rsub__(self, other): # other - self
        return(-self) + other

    def __truediv__(self, other): # self / other
        return self * other**-1
    
    def __rtruediv__(self, other): # other / self
        return other * self**-1

    def __repr__(self):
        return f"Value(data={self.data}, grad={self.gradient})"




        
# zer_grad here instead of module