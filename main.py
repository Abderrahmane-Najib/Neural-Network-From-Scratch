from activation_layer import Activation_layer
import numpy as np
from FC_layer import fc_layer
from NN import nn
import cv2
import matplotlib.pyplot as plt

if __name__ == '__main__':
    # print('neural net')
    # neural_net = [2,5,50,50,40,10,3]
    # nn_instance=nn()
    # for i in range(len(neural_net)-1):
    #     nn_instance.add_layer(neural_net[i], neural_net[i+1], 'sigmoid')
    #
    # X = np.random.normal(0,1, (3,2))
    # Y = nn_instance.feedforward(X)
    # print(Y)
    # print(Y.shape)

    # nn1 = nn()
    # X = np.random.normal(0,1,(1,3))
    # nn1.add_layer(X.shape[1],5, 'relu')
    # nn1.add_layer(5, 50, 'relu')
    #
    # Y = nn1.feedforward(X)
    # print(Y)
    # print(Y.shape)

    # print("neural net")
    # fc = fc_layer(5,10,'relu')
    # X = np.random.normal(0,1, (3,5))
    # Y = fc.feedforward(X)
    # print(Y)
    # print(Y.shape)    #it will be 3, 10 because the out is 10 so the num of neurons in the layer is 10 so each sample will have now 10 features
    #
    #
    # X = np.random.normal(0, 1, (5, 1))
    # act = Activation_layer('tanh')
    # Y = act.feedforward(X)
    # print(Y)
    # print(Y.shape)
    # Z = np.full((5,1), 2)
    # dZ = act.backprop(Z)
    # print(dZ)
    #check it by multiplying Z*(Y)*(1-y)
    # print('neural net')
    # neural = nn()
    # neural.add_layer(3,5,'relu')
    # neural.add_layer(5, 10, 'relu')
    # neural.add_layer(10, 1, 'relu')
    #
    # X = np.random.normal(0, 1, (1,3))    #if we have an output with a lot of samples, we do the mean of them
    # out = neural.feedforward(X)
    # print("out ", out)
    # dZ = np.full((1,1), 2)
    # d_in = neural.backprop(dZ)
    # print("d_in ", d_in)
    # #print("weight ", neural.blocks[0].d_weight)


    #each time im doing backprop, i should remove the bias, the first neuron of the layer
    img = cv2.imread(r"C:\Users\wiame\Downloads\digit pic.png", 0)/255
    w,h = img.shape
    # cv2.imshow("test", img)
    # cv2.waitKey(10000)
    # cv2.destroyAllWindows()

    neural = nn()
    neural.add_layer(5,1,'relu')
    neural.add_layer(1, w*h, 'relu')
    # for i in range(2000):
    #     _in = img.reshape((1,-1))
    #     _out = neural.feedforward(_in)
    #
    #     _out_reshaped = _out.reshape((h, w))
    #     _global = np.concatenate([img,_out_reshaped], axis=0)
    #     cv2.imshow("test1", _global)
    #     _in_fliped = img.T.reshape((1,-1))
    #
    #     loss = (_out-_in_fliped)**2
    #     neural.backprop(loss)
    #     neural.optimize(0.01)
    #     cv2.waitKey(10000)
    #
    # cv2.destroyAllWindows()


    # neural.add_layer(10, 1, 'relu')
    #
    # X = np.random.normal(0, 1, (1,3))    #if we have an output with a lot of samples, we do the mean of them
    # out = neural.feedforward(X)
    # print("out ", out)
    # dZ = np.full((1,1), 2)
    # d_in = neural.backprop(dZ)
    # print("d_in ", d_in)
    # #print("weight ", neural.blocks[0].d_weight)
