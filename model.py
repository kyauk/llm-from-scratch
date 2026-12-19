import numpy as np

class Attention(nn.module):
    def __init__(self):
        self.pos_encoding = []
        pass

    def forward(self,x):
        # first take your embeddings, and add your positonal encodings
        # initialize Q, W, K matrices
        # perform softmax(WK^T/sqrt(d_model)) @ V
        pass


class FFN(nn.module):
    def __init__(self):
        pass
    
    def forward():
        pass

    def backward():
        pass