import random
from femtograd.engine import Value


class Neuron:
    def __init__(self, nin, layer_idx, neuron_idx):
        self.w = [
            Value(random.uniform(-1, 1), label=f"L{layer_idx}N{neuron_idx}w{i}")
            for i in range(nin)
        ]
        self.b = Value(0, label=f"L{layer_idx}N{neuron_idx}b")

    def __call__(self, x):
        act = sum((wi * xi for wi, xi in zip(self.w, x)), self.b)
        act.label = self.b.label.replace("b", "act")
        out = act.tanh()
        out.label = self.b.label.replace("b", "out")
        return out

    def parameters(self):
        return self.w + [self.b]


class Layer:
    def __init__(self, nin, nout, layer_idx):
        self.neurons = [Neuron(nin, layer_idx, i) for i in range(nout)]

    def __call__(self, x):
        return [n(x) for n in self.neurons]

    def parameters(self):
        return [p for n in self.neurons for p in n.parameters()]


class MLP:
    def __init__(self, nin, nouts):
        sizes = [nin] + nouts
        self.layers = [Layer(sizes[i], sizes[i + 1], i) for i in range(len(sizes) - 1)]

    def __call__(self, x):
        for layer in self.layers:
            x = layer(x)
        return x[0] if len(x) == 1 else x

    def parameters(self):
        return [p for layer in self.layers for p in layer.parameters()]
