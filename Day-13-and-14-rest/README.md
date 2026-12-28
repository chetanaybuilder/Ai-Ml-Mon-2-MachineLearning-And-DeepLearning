# Learning Recap: Days 7–13

This recap connects the documented exercises from Days 7 through 12. The
repository does not currently contain Day 13 materials, so no Day 13 topic is
assumed or invented; add that day's notes when they are available.

## Day 7 - Machine-learning build recap

Day 7 revisits the earlier projects and the weekly MLKit build:

- **Ridge and Lasso regression:** L2 regularization shrinks coefficients;
  L1 regularization can drive some coefficients to zero.
- **K-nearest neighbors:** classify a sample by the labels of its closest
  training examples.
- **Decision trees:** make interpretable predictions through learned
  feature-based rules.
- **Gradient boosting:** combine sequentially improved learners for
  regression.
- **Model evaluation:** use train/test splits, scaling, thresholds, confusion
  matrices, ROC and precision-recall curves, and error analysis.
- **MLKit:** bring several algorithms and metrics together in a small
  NumPy-based educational toolkit and compare selected results with
  scikit-learn.

The key theme is moving from individual algorithms to evaluating and
organizing them into a small, reusable toolkit.

## Day 8 - Scalar automatic differentiation

The scalar autograd exercise builds a computational graph from values and
operations. A forward pass computes intermediate values; a reverse pass
applies the chain rule to calculate gradients and accumulates contributions
at graph nodes. Its example, `z = (a + b) * c`, demonstrates how a gradient
flows from an output back to each input.

## Day 9 - Tensor automatic differentiation

The tensor engine extends the same idea from scalars to NumPy arrays. It
introduces element-wise operations, broadcast-aware gradient reduction,
two-dimensional matrix multiplication, sum reduction, and reverse traversal
of a topologically ordered graph. A finite-difference gradient check compares
the analytical gradient with a numerical approximation.

This shows why tensor autograd must account for array shapes and broadcasting,
not just apply scalar derivatives element by element.

## Day 10 - Multilayer perceptron classifier

The classifier learns the XOR pattern with a small feed-forward network. It
uses a hidden layer with ReLU activations, a softmax output, cross-entropy
loss, and manually implemented backpropagation and gradient-descent updates.
A fixed random seed makes this small example reproducible.

The main lesson is that a hidden nonlinear layer lets a network represent
patterns that a single linear classifier cannot separate.

## Day 11 - Stable softmax and cross-entropy

This exercise turns class scores (logits) into probabilities with softmax,
computes cross-entropy against a target class, and derives the gradient used
to update the scores. Subtracting the largest logit before exponentiation
improves numerical stability without changing the resulting probabilities.

It connects the output layer's probability calculation to the loss and
gradient used in classifier training.

## Day 12 - Weight initialization and activation scale

The experiment compares very small and large weight scales with Xavier and He
initialization in a multi-layer ReLU network. It tracks activation standard
deviation and the fraction of zero activations across layers.

The results illustrate how poor scales can shrink or amplify signals as they
pass through a network. Initialization methods such as Xavier and He choose
scales based on layer sizes and activation behavior to help preserve useful
signal during the forward pass.

## How the topics fit together

The documented progression moves from classical machine-learning methods
and evaluation (Day 7), to scalar and tensor differentiation (Days 8–9), and
then to neural-network training concepts (Days 10–12). Computational graphs
and gradients provide the mechanism for learning; stable losses and suitable
initialization help make that learning numerically practical.

## Day 13

No Day 13 project or notes are present in the repository at the time this
recap was written. Add the verified Day 13 material here when it becomes
available.

## Related projects

- [Day 7 recap](../Day-07-Rest/README.md)
- [Day 8 scalar autograd engine](../Day-08-Scalar-Autograd-Engine/)
- [Day 9 tensor autograd engine](../Day-09-Tensor-Autograd-Engine/)
- [Day 10 MLP classifier](../Day-10-Mlp-classifier/)
- [Day 11 stable softmax and cross-entropy](../Day-11-Stable-Softmax-and-Cross-Entropy/)
- [Day 12 initialization and gradient-scale experiment](../Day-12-Weight-Intialization-And-Vanishing-Exploding-Gradients/)
