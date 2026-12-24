#importing numpy for calculations
import numpy as np


#step calculating the softmax and cross entropy

#creating a softmax_cross_entropy function
def softmax_cross_entropy(logits,target):

    #making softmax stable
    shifted = logits - np.max(logits)

    #calculating the probabilities
    exp_values = np.exp(shifted)
    probabilities = exp_values/np.sum(exp_values)

    #calculating cross entropy
    loss = -np.log(probabilities[target])

    #calculating gradients
    gradients = probabilities.copy()
    gradients[target] -=1

    return probabilities , gradients, loss


#testing our implementation
logits = np.array([2.0,1.0,0.1])
target = 0

prob,grad,loss = softmax_cross_entropy(logits,target)

print("gradient:",grad)
print("probabilities",prob)
print("loss:",loss)
