from FC_layer import fc_layer
import numpy as np
class nn:
    def __init__(self):
        self.blocks= []

    def add_layer(self, _in, _out, activation):
        if self.blocks!=[] and self.blocks[-1].weight.shape[1]!=_in:
            raise Exception('you have a problem of compatibility of dims')
        else:
            self.blocks.append(fc_layer(_in, _out, activation))

    def feedforward(self, X):
        for layer in self.blocks:
            X = layer.feedforward(X)
        return X

    def backprop(self, Y):
        for layer in reversed(self.blocks):
            Y = layer.backprop(Y)
        return Y

    def optimize(self, lr):
        for layer in self.blocks:
            layer.optimize(lr)