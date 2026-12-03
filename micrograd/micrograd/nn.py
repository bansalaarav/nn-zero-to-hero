import random
from micrograd.engine import *


class Neuron:
    def __init__(self, nin, nonlin=True):
        self.ws = [Value(random.uniform(-1, 1)) for _ in range(nin)]
        self.b = Value(random.uniform(-1, 1))
        self.nonlin = nonlin

    def __call__(self, xs):
        act = sum(wi*xi for wi, xi in zip(self.ws, xs)) + self.b
        return act.relu() if self.nonlin else act

    def parameters(self):
        return self.ws + [self.b]


class Layer:
    def __init__(self, nin, nout, nonlin=True): # nout neurons with each neuron linked to nin input neurons
        self.neurons = [Neuron(nin, nonlin) for _ in range(nout)]

    def __call__(self, xs):
        out = [n(xs) for n in self.neurons]
        return out[0] if len(out) == 1 else out

    def parameters(self):
        return [p for n in self.neurons for p in n.parameters()]


class MLP:
    def __init__(self, nin: int, nouts: list[int]):
        sizes = [nin] + nouts
        self.layers = [Layer(sizes[i], sizes[i+1], nonlin=(i != len(nouts) - 1)) for i in range(len(sizes) - 1)]

    def __call__(self, xs):
        for layer in self.layers:
            xs = layer(xs)
        return xs

    def parameters(self):
        return [p for l in self.layers for p in l.parameters()]
