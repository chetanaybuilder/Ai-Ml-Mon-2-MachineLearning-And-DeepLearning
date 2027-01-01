#importing numpy for operations
import numpy as np


#creating the input data
x = np.array([
    [2.,5.,9.],
    [4.,8.,10.],
    [10.,12.,10.]
])


#epsilon
eps = 1e-5


#gamma and beta
gamma = np.ones(3)
beta = np.zeros(3)


#batchnorm calculation
bn_mean = x.mean(axis=0)
bn_vr = x.var(axis=0)
bn = gamma * (x - bn_mean) / np.sqrt(bn_vr + eps) + beta


#layernorm calculation
ln_mean = x.mean(axis=1, keepdims=True)
ln_vr = x.var(axis=1 , keepdims=True)
ln = gamma * (x - ln_mean)/np.sqrt(ln_vr + eps) + beta

print("BatchNorm:",bn)
print("LayerNorm:",ln)


#verifying normalization
print("BN Mean:",bn.mean(axis=0))
print("BN Variance:",bn.var(axis=0))
print("LN Mean:",ln.mean(axis=1, keepdims=True))
print("LN Variance:",ln.var(axis=1, keepdims=True))
