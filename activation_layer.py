import numpy as np

class Activation_layer:
    def __init__(self, type):
        self.type = type
        self.feed_result=None

    def feedforward(self, X):
        if self.type == 'sigmoid':
            Y=1/(1+np.exp(-X))

        elif self.type == 'relu':
            Y=np.maximum(0, X)

        elif self.type == 'tanh':
            Y=np.tanh(X)

        else:
            raise Exception("Sorry, no activation function")

        self.feed_result = Y[:]
        return Y

    def backprop(self, Y):
        if self.type == 'sigmoid':
            return Y*self.feed_result*(1-self.feed_result)
        elif self.type =='relu':
            return Y*(self.feed_result!=0).astype(int)
        elif self.type == 'tanh':
            return (Y*(1-(self.feed_result)**2))


