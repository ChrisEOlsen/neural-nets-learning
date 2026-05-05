# The Math Behind the MLP — A Complete Reference

This covers the actual mechanics of everything happening in `v2.ipynb`. The goal is that after reading this, you understand *why* each operation works and what it's doing mathematically, so that when you encounter deeper architectures (transformers, RNNs, CNNs) you recognise the same underlying machinery.

---

## 1. Notation

| Symbol | Meaning |
|---|---|
| `X` | Input tensor, shape (N, 3) — N examples, 3 context chars each |
| `Y` | Target tensor, shape (N,) — correct next character for each example |
| `C` | Embedding matrix, shape (27, 10) |
| `W1` | First weight matrix, shape (30, 200) |
| `b1` | First bias vector, shape (200,) |
| `W2` | Second weight matrix, shape (200, 27) |
| `b2` | Second bias vector, shape (27,) |
| `emb` | Embedded input, shape (B, 3, 10) — B = batch size (32) |
| `h` | Hidden layer activations, shape (B, 200) |
| `logits` | Raw output scores, shape (B, 27) |
| `L` | Loss — a single scalar number |
| `lr` | Learning rate — a scalar (0.1 or 0.01) |

Superscript `T` means matrix transpose. The symbol `@` means matrix multiply (dot product).

---

## 2. Matrix Multiplication — The Core Mechanic

Matrix multiplication is the engine of every neural network. Understanding it mechanically is non-negotiable.

### What a single dot product means

The dot product of two vectors **a** and **b** of length n is:

```
a · b = a[0]*b[0] + a[1]*b[1] + ... + a[n-1]*b[n-1]
```

It's a weighted sum. Each element of **b** acts as a weight on the corresponding element of **a**. The result is a single number.

**What it means geometrically:** the dot product measures how much **a** and **b** point in the same direction. If they point the same way, it's large and positive. If perpendicular, it's zero. If opposite, it's large and negative.

**What it means in the network:** neuron `j` in W1 has a weight vector `W1[:, j]` of length 30. It computes `input · W1[:, j]` — a weighted sum of all 30 inputs. The weights in that column determine *which* aspects of the input this neuron cares about and how much.

### Full matrix multiply: A @ B

If A is shape (m, n) and B is shape (n, p), then `A @ B` produces shape (m, p).

Each output element `[i, j]` is the dot product of row i of A with column j of B:

```
output[i, j] = sum over k of: A[i, k] * B[k, j]
```

Concretely, `(32, 30) @ (30, 200)` → `(32, 200)`:
- Row i of the left matrix: the 30-number flattened embedding for example i
- Column j of the right matrix (W1): the 30 weights for neuron j
- Output[i, j]: how strongly neuron j fires for example i

You're computing all 32 × 200 = 6,400 dot products simultaneously. That's what a single `@` does.

### In the network — emb_flat @ W1

```python
emb_flat = emb.view(32, 30)   # shape: (32, 30)
pre_act  = emb_flat @ W1 + b1 # shape: (32, 200)
```

Step by step:
1. For each of the 32 examples, you have a 30-number input vector (3 character embeddings concatenated)
2. W1 has 200 columns — each is a different "pattern detector" (a set of weights over the 30 inputs)
3. For each example, each column of W1 computes a weighted sum of the 30 inputs
4. Adding `b1` shifts each neuron's output by a fixed amount (bias)

The result is a (32, 200) matrix: 200 pre-activation values for each of 32 examples.

**What training does to W1:** gradient descent adjusts the weights in each column of W1 so that certain patterns in the 30-dim input produce large positive or large negative pre-activations. Over time, one column might learn to fire strongly when the last two characters were consonants. Another might fire when the preceding character was 'q'. These aren't labels you assign — they emerge automatically from the loss signal.

### In the network — h @ W2

```python
logits = h @ W2 + b2  # (32, 200) @ (200, 27) → (32, 27)
```

W2 maps from hidden activations to character scores. Each row of W2 (shape 27 rows × 200 cols... wait — W2 is (200, 27), so each *column* of W2, length 200, represents one output character.

For output character `j`, `W2[:, j]` is a 200-number vector of weights. The score for character `j` for example `i` is:

```
logits[i, j] = h[i] · W2[:, j] + b2[j]
```

High score for character j means: the combination of hidden neuron activations that fired for example i is the kind of combination that historically precedes character j.

---

## 3. The Embedding Lookup — C[X]

Technically, `C[Xtr[ix]]` is matrix indexing not matrix multiplication. But mathematically, it's equivalent to multiplying a one-hot encoded vector by C.

If character `e` has index 5, a one-hot vector for `e` is:
```
[0, 0, 0, 0, 0, 1, 0, 0, ..., 0]  (27 elements, 1 at position 5)
```

Multiplying this by C picks out row 5 of C — that's the embedding. The index trick `C[5]` skips the expensive multiplication and just grabs the row directly.

The key point: C is a **learnable parameter** just like W1. It has gradients. `loss.backward()` computes `d(loss)/d(C)` and the update step adjusts C. Characters whose embeddings helped make correct predictions get nudged in their current direction. Characters whose embeddings contributed to wrong predictions get nudged away.

This is why the embeddings become meaningful — they're shaped by the same loss signal that shapes everything else.

---

## 4. tanh — The Non-Linearity

### The function

```
tanh(x) = (e^x - e^(-x)) / (e^x + e^(-x))
```

It maps any real number to the range (-1, 1):
- tanh(0) = 0
- tanh(2) ≈ 0.96
- tanh(-2) ≈ -0.96
- tanh(100) ≈ 1.0 (saturated)
- tanh(-100) ≈ -1.0 (saturated)

### Why it's necessary

Without any non-linearity, stacking two linear layers is algebraically equivalent to one linear layer:

```
output = (x @ W1 + b1) @ W2 + b2
       = x @ (W1 @ W2) + b1 @ W2 + b2
       = x @ W_combined + b_combined
```

No matter how many layers or neurons you add, the whole network is still just one big linear function `y = xW + b`. Linear functions can only learn linear patterns. Names are not generated by linear patterns.

tanh wraps the hidden layer:
```
h = tanh(x @ W1 + b1)
```

Now `h` is no longer a linear function of `x`. The composition `tanh(linear(x))` is non-linear. Stack two of these and you can theoretically approximate any continuous function (Universal Approximation Theorem).

### The gradient of tanh

The derivative is:
```
d/dx [tanh(x)] = 1 - tanh(x)²
```

When tanh(x) = 0 (x near 0), the gradient is 1 — signal flows back cleanly.  
When tanh(x) = ±1 (x very large or small, "saturated"), the gradient is nearly 0 — almost no gradient flows back through that neuron.

This is the **vanishing gradient problem** in embryo. Neurons that are saturated stop learning. This is why weight initialisation matters — if W1 is initialised too large, many neurons saturate immediately and training stalls. (You'll deal with this more in batch normalisation in later videos.)

---

## 5. Softmax — Logits to Probabilities

Logits are raw scores — any real number, no constraints. To make predictions you need probabilities: non-negative, summing to 1.

Softmax does this:
```
softmax(z)[i] = exp(z[i]) / sum_j(exp(z[j]))
```

For a vector of 27 logits, softmax produces 27 probabilities that sum to 1.

**Why exp?** It maps any real number to a positive number. It also amplifies differences — a logit 2× higher than another becomes e² ≈ 7× higher in probability. The network is rewarded for being not just correct but confident.

**Why not just normalise by dividing by the sum?** Some logits can be negative. Division by sum of raw values wouldn't work if values can be negative. exp makes everything positive first.

`F.cross_entropy` runs softmax internally — you don't call it explicitly. This is deliberate: computing log(softmax(x)) together is numerically more stable than computing them separately (the intermediate exp values can overflow to inf).

---

## 6. Cross-Entropy Loss — Why This Specific Function

The loss after softmax is:
```
L = -log(p_correct)
```

where `p_correct` is the probability the model assigned to the character that actually came next.

### Why negative log?

| Model confidence | p_correct | -log(p_correct) |
|---|---|---|
| Perfect | 1.0 | 0.0 |
| Good | 0.8 | 0.22 |
| Random (1/27) | 0.037 | 3.3 |
| Overconfident wrong | 0.001 | 6.9 |
| Extremely wrong | 0.0001 | 9.2 |

The function is convex — easy to optimise. It heavily penalises confident mistakes (p close to 0). It reaches its minimum only when the model is perfectly certain about the correct answer.

### Why not Mean Squared Error?

MSE would compute `(predicted_probability - 1)²` for the correct class and `(predicted_probability - 0)²` for others. This works but has poor gradient properties for classification — the gradients are small when the model is confidently wrong (because the output is already close to 0 and squaring makes it even smaller). Cross-entropy keeps the gradient large even when the model is confident and wrong, which is exactly when learning is most needed.

### The full average

For a minibatch of 32 examples, the loss is the mean:
```
L = (1/32) * sum over i of: -log(p_correct[i])
```

This is a single scalar. Every gradient in the network flows from this one number.

---

## 7. Gradient Descent — The Optimisation

### The problem

You have a loss function L that depends on 11,897 parameters. You want to find the values of all those parameters that make L as small as possible.

### The partial derivative

For a single parameter `w`, the partial derivative `∂L/∂w` tells you:

> "If I increase w by a tiny amount ε, L changes by approximately ε × (∂L/∂w)"

If `∂L/∂w` is positive → increasing w increases L → we should decrease w.  
If `∂L/∂w` is negative → increasing w decreases L → we should increase w.

### The update rule

```
w ← w - lr × (∂L/∂w)
```

The minus sign moves w in the direction that *decreases* L. `lr` controls how big a step we take.

In code:
```python
p.data += -lr * p.grad
```

`p.grad` contains `∂L/∂p` for every element of p. This update is applied element-wise.

### Learning rate intuition

Think of the loss as a hilly landscape and you're trying to find the valley (minimum). The learning rate is your step size:

- Too large: you overshoot the valley, bounce back and forth, might even climb uphill
- Too small: you get to the valley but very slowly
- Just right: steady descent, fast convergence

The schedule `lr=0.1` then `lr=0.01` is a practical heuristic: take big steps early when you're far from the optimum, then take small careful steps when you're close.

---

## 8. Backpropagation — The Chain Rule

Backprop is just the chain rule from calculus applied systematically to the computation graph.

### The chain rule

If `y = f(g(x))`, then:
```
dy/dx = (dy/dg) × (dg/dx)
```

The derivative of the outer function times the derivative of the inner function.

### Applied to the network

The network computes:
```
emb  = C[X]
pre  = emb_flat @ W1 + b1
h    = tanh(pre)
logits = h @ W2 + b2
L    = cross_entropy(logits, Y)
```

Each is a function of the previous. Backprop walks backwards:

**Step 1:** `∂L/∂logits` — gradient of loss w.r.t. logits.  
Cross-entropy + softmax has a clean derivative: `softmax(logits) - one_hot(Y)`.  
This is the difference between what the model predicted and what it should have predicted.

**Step 2:** `∂L/∂W2` and `∂L/∂b2`  
Using the chain rule: `∂L/∂W2 = h.T @ (∂L/∂logits)`  
And `∂L/∂b2 = sum(∂L/∂logits, axis=0)`

**Step 3:** `∂L/∂h`  
`∂L/∂h = (∂L/∂logits) @ W2.T`

**Step 4:** `∂L/∂pre` — gradient through tanh  
`∂L/∂pre = (∂L/∂h) × (1 - h²)`  
The `(1 - h²)` is the tanh derivative. Where h is near ±1 (saturated), this is near 0 — the gradient barely passes through.

**Step 5:** `∂L/∂W1`, `∂L/∂b1`  
Same pattern: `∂L/∂W1 = emb_flat.T @ (∂L/∂pre)`

**Step 6:** `∂L/∂C`  
Gradients flow back through the embedding lookup. For each character index that appeared in the minibatch, the corresponding row of C gets a gradient update.

PyTorch does all of this automatically when you call `loss.backward()`. It recorded the computation graph during the forward pass and just applies the chain rule at each node.

### Why every step must be differentiable

If any operation in the forward pass is not differentiable (has no well-defined gradient), backprop cannot pass gradients back through it. The parameters on the input side of that operation would receive no gradient and never update.

This is why we use tanh (smooth, differentiable everywhere) instead of, say, a step function (gradient is zero everywhere, undefined at the step). The entire field of deep learning is built on choosing operations that are differentiable so that gradients can flow from the loss all the way back to the first layer.

---

## 9. Why Embeddings Learn

This is worth making explicit because it's non-obvious.

`C` is shape (27, 10). It is initialised with `torch.randn`. During the forward pass, we do `C[Xtr[ix]]` — this is just reading rows from C, not a matrix multiply. Yet C still gets trained.

Why? Because PyTorch tracks the indexing operation. When `loss.backward()` runs, it knows which rows of C were read during this forward pass (via the indices in `Xtr[ix]`) and computes a gradient for each of those rows. The gradient for row i of C tells us: "if we had shifted the embedding of character i slightly in some direction, the loss would have decreased."

So every character that appears in the current minibatch gets its embedding updated. Characters that rarely appear get updated rarely. Over 200,000 steps with batch size 32, every character gets updated thousands of times.

The result: the 10 numbers in each row of C organise themselves into positions in 10-dimensional space that are geometrically meaningful — similar characters end up close together because they consistently appear in similar contexts and receive similar gradient signals.

---

## 10. One Complete Training Step — All the Math Together

Here is what happens in a single iteration of the loop, written out fully:

```
# 1. Sample minibatch
ix = random indices, shape (32,)
x = Xtr[ix]   # shape (32, 3)
y = Ytr[ix]   # shape (32,)

# 2. Embedding lookup
emb = C[x]                    # (32, 3, 10) — read 3 rows of C per example
emb_flat = emb.view(32, 30)   # (32, 30) — concatenate

# 3. Hidden layer
pre = emb_flat @ W1 + b1      # (32, 200) — each neuron: weighted sum of 30 inputs
h   = tanh(pre)                # (32, 200) — squash to (-1, 1)

# 4. Output layer
logits = h @ W2 + b2           # (32, 27) — 27 raw scores per example

# 5. Loss
probs  = softmax(logits)       # (32, 27) — normalise to probabilities
L      = -mean(log(probs[i, y[i]] for i in range(32)))   # scalar

# 6. Gradients (what loss.backward() computes)
∂L/∂logits = (probs - one_hot(y)) / 32             # (32, 27)
∂L/∂W2     = h.T @ ∂L/∂logits                      # (200, 27)
∂L/∂b2     = sum(∂L/∂logits, axis=0)               # (27,)
∂L/∂h      = ∂L/∂logits @ W2.T                     # (32, 200)
∂L/∂pre    = ∂L/∂h × (1 - h²)                      # (32, 200)  [tanh derivative]
∂L/∂W1     = emb_flat.T @ ∂L/∂pre                  # (30, 200)
∂L/∂b1     = sum(∂L/∂pre, axis=0)                  # (200,)
∂L/∂emb_flat = ∂L/∂pre @ W1.T                      # (32, 30)
∂L/∂C      = scatter(∂L/∂emb_flat, indices=x)      # (27, 10)  [only rows that appeared]

# 7. Update
W2 -= lr × ∂L/∂W2
b2 -= lr × ∂L/∂b2
W1 -= lr × ∂L/∂W1
b1 -= lr × ∂L/∂b1
C  -= lr × ∂L/∂C
```

Every single step here is either a matrix multiply, an element-wise function, a sum, or a scatter — all differentiable. The chain rule connects them all. The loss flows backward, each parameter gets its gradient, and everything shifts imperceptibly closer to the minimum.

That's the whole thing.

---

## 11. What to Carry Forward to Deeper Architectures

The mechanics you just learned are the same in every neural network you will encounter:

| Concept | Appears in |
|---|---|
| Embedding lookup | Transformers (token embeddings, positional embeddings) |
| Linear layer (matmul + bias) | Every layer of every network |
| Non-linearity | ReLU, GELU, SiLU in transformers — same purpose as tanh |
| Softmax + cross-entropy | Language model output heads |
| Backprop via chain rule | Unchanged — PyTorch does it everywhere |
| Gradient descent | Adam, AdamW, SGD — all variations on this |
| Minibatches | Universal — every modern training loop uses them |

The next layers of complexity (batch norm, attention, residual connections) are not different machinery — they're additional differentiable operations inserted into the same forward-backward loop. Understanding this MLP at the level above means you already understand the skeleton of GPT.
