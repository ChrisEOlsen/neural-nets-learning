# Bengio et al. 2003 — "A Neural Probabilistic Language Model"
*JMLR Vol. 3, pp. 1137–1155*

---

## The Problem: Curse of Dimensionality

Statistical language models need to estimate $P(w_t \mid w_{t-1}, w_{t-2}, \ldots, w_1)$ — the probability of the next word given all previous ones. The problem: a vocabulary of 100,000 words means $100000^{10}$ possible 10-word sequences. Most sequences the model sees at test time were never seen during training.

**Old fix (n-grams):** Only look at the last $n-1$ words. Unseen combos fall back to shorter contexts. Generalization comes from "gluing together short overlapping pieces" of training sequences — it never learns that "dog" and "cat" are similar.

**This paper's fix:** Learn a continuous vector (embedding) for each word. Similar words get similar vectors. The probability function becomes smooth over this space — if you've seen "the cat walked", your model automatically knows "a dog ran" is also likely, because cat≈dog, the≈a, walked≈ran in embedding space.

---

## The Architecture

The model has two parts trained jointly:

### Part 1 — Embedding Lookup Table $C$

$C$ is a $|V| \times m$ matrix. Every word in vocabulary $V$ gets a row — a real-valued vector of length $m$. These are the "word features". $C$ is learned from scratch (or could be initialized with prior knowledge). No non-linearity here.

### Part 2 — Neural Network $g$

Takes the concatenated embeddings of the $n-1$ context words and outputs a probability distribution over all words.

The context vector is the concatenation of embeddings for the previous $n-1$ words:

$$x = (C(w_{t-1}),\ C(w_{t-2}),\ \ldots,\ C(w_{t-n+1}))$$

The unnormalized output scores (logits) — **Equation 1 from the paper**:

$$y = b + Wx + U \tanh(d + Hx)$$

Softmax to get probabilities:

$$\hat{P}(w_t = i \mid \text{context}) = \frac{e^{y_i}}{\sum_j e^{y_j}}$$

**Parameters:**

| Symbol | Role | Shape |
| ------ | ---- | ----- |
| $C$ | word embedding table | $\|V\| \times m$ |
| $H$ | input→hidden weights | $h \times (n-1)m$ |
| $d$ | hidden biases | $h$ |
| $U$ | hidden→output weights | $\|V\| \times h$ |
| $W$ | optional direct input→output connections (skip connections) | $\|V\| \times (n-1)m$ |
| $b$ | output biases | $\|V\|$ |

$W=0$ means no direct connections — pure bottleneck through the hidden layer.

### Training

Maximize log-likelihood of the training corpus with optional weight decay (L2 regularization on weights but not biases):

$$\mathcal{L} = \frac{1}{T} \sum_t \log \hat{P}(w_t \mid w_{t-1}, \ldots, w_{t-n+1};\ \theta) + R(\theta)$$

Stochastic gradient ascent (equivalently: minimize negative log-likelihood). Update rule:

$$\theta \leftarrow \theta + \varepsilon \cdot \frac{\partial \log \hat{P}(w_t \mid \text{context})}{\partial \theta}$$

Learning rate schedule: $\varepsilon_t = \varepsilon_0 / (1 + rt)$ — starts at $10^{-3}$, decays slowly.

---

## Results

Metric: **perplexity** = geometric mean of $1/\hat{P}(w_t \mid \text{context})$. Lower = better.

**Brown corpus (1.18M words, $|V|=16{,}383$):**

| Model | Test Perplexity |
|-------|----------------|
| Interpolated trigram | 336 |
| Best Kneser-Ney n-gram | 321 |
| Best class-based n-gram | 312 |
| **MLP (neural net)** | **252–268** |

**~24% lower perplexity** than best n-gram. Neural net also benefited from longer context ($n=5$ beat $n=3$), while n-grams got no benefit beyond $n=3$.

**AP News corpus (14M words):** ~8% improvement over n-grams.

Mixing neural net output with trigram always helped further — they make errors in different places.

---

## How `v2.ipynb` Implements This

The notebook is a **character-level** version of the same architecture applied to name generation. Same math, different scale.

### Direct mapping

| Paper | v2.ipynb | Notes |
|-------|----------|-------|
| Vocabulary $V$ | 27 characters (a–z + `.`) | Paper uses ~17k words |
| Embedding table $C$ — shape $\|V\| \times m$ | `C = torch.randn((27, 10))` | $m=10$ embedding dims |
| Context window $n-1$ | `block_size = 3` | $n=4$ in paper's notation |
| Context vector $x$ — shape $(n-1)m$ | `emb.view(batch, 30)` flattens `(32,3,10)→(32,30)` | 3 chars × 10 dims = 30 |
| Hidden weights $H$ — shape $h \times (n-1)m$ | `W1 = torch.randn((30, 200))` | $h=200$ hidden neurons |
| Hidden biases $d$ | `b1 = torch.randn(200)` | |
| $\tanh(d + Hx)$ | `h = torch.tanh(emb.view(...) @ W1 + b1)` | shape `(32, 200)` |
| Output weights $U$ — shape $\|V\| \times h$ | `W2 = torch.randn((200, 27))` | |
| Output biases $b$ | `b2 = torch.randn(27)` | |
| Softmax + log-likelihood | `F.cross_entropy(logits, Y)` | computes softmax internally |
| Stochastic gradient ascent | `loss.backward()` + `p.data += -lr * p.grad` | gradient descent = negative ascent |
| Learning rate decay | `lr = 0.1 if i < 100000 else 0.01` | simplified 2-phase schedule |
| Direct connections $W$ | **Not used** ($W=0$ case from paper) | logits = `h @ W2 + b2` only |

### Forward pass: paper equation vs code

**Paper (Eq. 1):**

$$y = b + Wx + U \tanh(d + Hx)$$

**v2.ipynb ($W=0$ case):**

```python
emb = C[X[ix]]                          # lookup: (32, 3, 10)
x = emb.view(batch_size, 30)            # concat: (32, 30)
h = torch.tanh(x @ W1 + b1)            # tanh(d + H·x): (32, 200)
logits = h @ W2 + b2                    # U·h + b: (32, 27)
loss = F.cross_entropy(logits, Y[ix])   # softmax + -log(p_correct)
```

### Key insight the paper explains

Why does the embedding lookup (`C[X]`) work? Because $C$ is a matrix of **free parameters** trained by gradient descent. Each character index is mapped to a real vector, and that vector gets updated such that characters appearing in similar contexts drift toward each other in the $m$-dimensional space. The paper calls this "fighting the curse of dimensionality" — similar characters generalize predictions to unseen contexts automatically.

The paper operated at word level with $|V| \approx 17\text{k}$ and $m=30$–$100$. The notebook operates at character level with $|V|=27$ and $m=10$. Both use the same architecture — the notebook is just a much smaller instance of the same idea.

---

## What the Paper Contributes That Wasn't Obvious

1. **Learn embeddings and language model jointly** — prior work tried fixed word features (e.g., from LSI/PCA of co-occurrence matrices). The paper showed joint training is crucial; fixed features didn't work.

2. **Generalization via similarity** — the model doesn't need to have seen "a dog ran" to assign it high probability. Seeing "the cat walked" is enough, as long as the embeddings encode dog≈cat, a≈the, ran≈walked.

3. **Scales to longer context** — n-grams plateau at $n=3$ (data sparsity). Neural nets kept improving at $n=5+$ because embeddings share statistical strength across similar words, so the effective amount of training data doesn't drop as fast.

4. **The bottleneck is good** — removing direct connections ($W=0$) forced all information through 60 hidden units. This actually improved generalization on smaller corpora despite slower training (20 epochs vs 10). The notebook follows this cleaner bottleneck design.

---

## Losses Reached in v2.ipynb

| Split | Loss |
|-------|------|
| Train | 2.127 |
| Dev | 2.164 |
| Test | 2.444 |

Train $\approx$ Dev → underfitting. The network is too small to memorize training data, meaning it's the bottleneck. Paper's suggestion: increase $m$ (embedding dims) or $h$ (hidden units). Test being notably higher than dev suggests some dev-set leakage through hyperparameter choices.
