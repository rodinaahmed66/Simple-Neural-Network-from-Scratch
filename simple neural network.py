import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
neuron=5
def sigmoid(x):
     return 1.0/(1+ np.exp(-x))
 
def sigmoid_derivative(x):
     return x * (1.0 - x)

class NN:
    
    def __init__(self,x,y):
        self.input=x
        self.y=y
        self.output=np.zeros(self.y.shape)
        self.weight1=np.random.rand(x.shape[1],neuron)
        self.weight2=np.random.rand(neuron,1)
        
    def forward_prop(self):
        
        self.layer1=sigmoid(np.dot(self.input,self.weight1))
        self.output=sigmoid(np.dot(self.layer1,self.weight2))
        #return output
        
    def back_prop(self):
        
        d_weight2 = np.dot(self.layer1.T, (2*(self.y - self.output) *sigmoid_derivative(self.output)))

        d_weight1 = np.dot(self.input.T,(np.dot(2*(self.y - self.output) * sigmoid_derivative(self.output),self.weight2.T) * sigmoid_derivative(self.layer1)))

        self.weight1 += d_weight1
        self.weight2 += d_weight2
  
x = np.array([[0,0,1],
[0,1,1],
[1,0,1],
[1,1,1]])

y = np.array([[0],
[1],
[1],
[0]])

nn=NN(x,y)
for i in range(10):
    nn.forward_prop()
    nn.back_prop()
print(nn.output)