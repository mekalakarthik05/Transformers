# Transformers in Large Language Models (LLMs)
**A Complete Theoretical and Mathematical Study Guide**

---

## SECTION 1: Learning Objectives

Upon completing this comprehensive study guide, students will be able to:
*   Mathematically derive the Scaled Dot-Product Attention mechanism.
*   Trace exact, multidimensional tensor shapes through every stage of a Transformer block.
*   Contrast architectural variants (Encoder-only vs Decoder-only).
*   Understand the extreme computational complexities ($O(N^2)$) and the engineering breakthroughs required to scale LLMs (FlashAttention, MoE, LoRA).
*   Implement a generative GPT-style Transformer purely in PyTorch.

---

## SECTION 2: Prerequisites

To fully comprehend the mathematics and architectures discussed, students must possess foundational knowledge in:
*   **Basic Python:** Familiarity with arrays and loops.
*   **Linear Algebra:** Understanding vectors, matrices, dot products, and matrix multiplication.
*   **Probability:** Understanding probability distributions and exponential functions.
*   **Neural Networks:** Grasping the basics of Feed-Forward networks, backpropagation, and loss functions (Cross-Entropy).

---

## SECTION 3: Notation Table

This text utilizes standard academic notation for Transformer dimensions.

| Symbol | Meaning |
| :--- | :--- |
| **B** | Batch Size (Number of sequences processed simultaneously) |
| **N** | Sequence Length (Number of tokens in the sequence) |
| **d_model** | Embedding Dimension (Size of the vector representing a token) |
| **d_k** | Key/Query Dimension (Size of a single attention head's projection) |
| **d_v** | Value Dimension (Usually equal to $d_k$) |
| **H** | Number of Attention Heads |
| **V** | Vocabulary Size (Total number of unique tokens in the tokenizer) |

---

## SECTION 4: Complete Transformer Architecture Diagram

Below is the definitive data flow through a Generative (Decoder-only) Transformer.

```mermaid
graph TD
  Input[Input Text] --> Tokenizer[Tokenizer]
  Tokenizer --> TokenIDs[Token IDs]
  TokenIDs --> Embed[Embedding Layer]
  Embed --> Pos[Positional Encoding]
  Pos --> Block
  
  subgraph Transformer Blocks
    Block --> MHA[Multi-Head Attention]
    MHA --> AddNorm1[Add & Norm]
    AddNorm1 --> FFN[Feed Forward Network]
    FFN --> AddNorm2[Add & Norm]
  end
  
  AddNorm2 --> Final[Final Hidden States]
  Final --> Linear[Linear Layer]
  Linear --> Softmax[Softmax]
  Softmax --> Output[Output Token]
```

---

## SECTION 5: Mathematical Foundations

### Learning Outcome
Understand the foundational vector and matrix operations that power neural networks.

### Core Concepts
Transformers do not process strings; they process multidimensional grids of floating-point numbers.
*   **Vectors:** 1D arrays of numbers denoting a point in space ($v \in \mathbb{R}^n$).
*   **Matrices:** 2D grids of numbers ($M \in \mathbb{R}^{m \times n}$) acting as linear transformations.
*   **Probability Distributions:** An array of numbers between 0 and 1 that sum exactly to 1.0.

### Mathematical Explanation
**The Dot Product:** A geometric measurement of similarity between two vectors of equal length.
$$ A \cdot B = \sum_{i=1}^n a_i b_i $$

**Matrix Multiplication:** Projecting vectors into new dimensional spaces. If $X$ is shape $(N, d_1)$ and $W$ is shape $(d_1, d_2)$, $X \times W$ yields shape $(N, d_2)$.

**Softmax:** A function that converts raw, unbounded numbers (logits) into a strict probability distribution.
$$ \text{Softmax}(x_i) = \frac{e^{x_i}}{\sum_{j} e^{x_j}} $$
Because of the exponent $e^x$, Softmax heavily punishes negative values and massively rewards the highest value, forcing the network to "pick a winner."

### Numerical Example
Given $A = [2, -1, 3]$ and $B = [0, 4, 2]$:
$A \cdot B = (2 \times 0) + (-1 \times 4) + (3 \times 2) = -4 + 6 = 2$.
The positive dot product indicates slight similarity in this vector space.

### Chapter Summary
Transformers map words into continuous Vector spaces. They calculate semantic relevance using the Dot Product. Neural network layers transform these vectors using Matrix Multiplication. Finally, outputs are converted into human-readable percentages using the Softmax function.

### Exercises
1. Given a vector of logits $L = [1, 2, 5]$, calculate the exact probability of the 3rd element after applying the Softmax function.
2. If Matrix $A$ is $(512, 768)$ and Matrix $B$ is $(768, 64)$, what is the shape of $A \times B$?

---
## SECTION 6: Evolution Before Transformers

### Learning Outcome
Trace the historical progression of NLP algorithms to identify the critical flaws that necessitated the invention of the Transformer.

### Core Concepts
*   **Bag of Words / One-Hot Encoding:** Early methods that represented text as massive, sparse vectors. Failed entirely at capturing semantic similarity or word order.
*   **Word2Vec:** A breakthrough that mapped words to dense vectors, allowing math (e.g., $King - Man + Woman = Queen$). However, vectors were static. "Bank" had one vector regardless of context.
*   **RNNs (Recurrent Neural Networks):** Attempted to build context by processing text sequentially, passing a "hidden state" from left to right.
*   **LSTMs and GRUs:** Upgraded RNNs with "gates" to try and retain memory longer.

### Mathematical Explanation: The RNN Failure
RNNs calculate $h_t = f(W_h h_{t-1} + W_x x_t)$.
This mathematical sequence is the fatal flaw. To compute word 100, the GPU must wait for word 99. This strict $O(N)$ sequential bottleneck prevents modern GPU parallelization. Furthermore, repeated matrix multiplications of $W_h$ cause the gradients to exponentially decay (The Vanishing Gradient), destroying long-term memory.

### Chapter Summary
Static embeddings (Word2Vec) lacked context. Sequential models (RNNs, LSTMs) attempted to build context but suffered from catastrophic memory loss over long documents and were impossible to parallelize on GPUs.

### Exercises
1. Explain the mathematical reason why the dot product between any two unique One-Hot Encoded vectors is always 0.
2. In an RNN, why does the gradient "vanish" during backpropagation through time?

---

## SECTION 7: Tokenization

### Learning Outcome
Understand how raw text is converted into the discrete integer IDs that the Transformer processes.

### Core Concepts
Transformers do not natively understand characters or words. A tokenizer is a deterministic algorithm that maps strings to integer IDs and back.

*   **Byte-Pair Encoding (BPE):** An iterative merger of the most frequent byte/character pair. Tokenizers start with a base vocabulary of individual characters. They scan the corpus, find the most frequent adjacent pair (e.g., "t" + "h" = "th"), merge it into a new token, and repeat until a target vocabulary size is reached. BPE naturally handles unknown words by falling back to subword units.
*   **WordPiece:** Similar to BPE, but merges pairs based on likelihood gain rather than raw frequency. Used by BERT.
*   **SentencePiece / Unigram LM:** Operates on raw Unicode bytes without requiring pre-tokenized whitespace separation. Starts with a large seed vocabulary and iteratively prunes tokens that minimize the expected loss over the training corpus. Enables multilingual support without language-specific preprocessing.
*   **Special Tokens:** Every tokenizer reserves special tokens: `[PAD]` (padding), `[UNK]` (unknown), `[CLS]` (classification start), `[SEP]` (separator), `[EOS]` (end of sequence), `[BOS]` (beginning of sequence).

### Mathematical Explanation: BPE Training
1.  Initialize vocabulary with all unique characters/bytes in the corpus.
2.  Count frequency of every adjacent pair $(a, b)$ in tokenized corpus.
3.  Merge the most frequent pair into a single new token $ab$.
4.  Update the corpus: every occurrence of $(a, b)$ is replaced by $ab$.
5.  Repeat Step 2 until vocabulary reaches the target size.

### Numerical Example
Corpus: "low low low low low low lowest low"
1. Base vocab: {l, o, w, e, s, t}
2. Frequent pair: (l, o) appears 13 times $\rightarrow$ merge into "lo"
3. Vocab: {l, o, w, e, s, t, lo}
4. Frequent pair: (lo, w) appears 13 times $\rightarrow$ merge into "low"
5. Vocab: {l, o, w, e, s, t, lo, low}
6. After further merges: "lowest" becomes ["low", "e", "s", "t"] rather than 5 individual characters.

### Chapter Summary
Tokenization bridges human language and machine integers. BPE and its variants ensure every input string maps to a finite vocabulary of subword tokens, eliminating unknown words while keeping vocabulary size manageable.

### Exercises
1. If a BPE tokenizer merges "ing" as a token, what happens to the word "running" during tokenization?
2. Why does SentencePiece not require a pre-tokenizer step for languages like Chinese or Japanese?

---

## SECTION 8: The Attention Mechanism

### Learning Outcome
Understand the conceptual shift from the Encoder-Decoder bottleneck to Bahdanau Attention.

### Core Concepts
*   **The Encoder-Decoder Bottleneck:** Early translation models compressed an entire English sentence into a single vector (the final hidden state), then asked a Decoder to translate it. For long sentences, this single vector was an impossible bottleneck.
*   **Bahdanau Attention (2014):** A breakthrough where the Decoder, while generating French, was allowed to "look back" at *all* the English hidden states and dynamically weight which English word was most important *right now*.

### Mathematical Explanation
Attention creates a context vector $c_i$ by taking a weighted sum of the encoder hidden states $h_j$:
$$ c_i = \sum_{j} \alpha_{ij} h_j $$
Where $\alpha_{ij}$ is the Attention Weight.

### Numerical Example
If the Decoder is generating the French word "chat", it calculates $\alpha$ weights over the English source: "The" (0.1), "fluffy" (0.2), "cat" (0.7). The context vector becomes heavily influenced by "cat".

### Chapter Summary
Attention solved the Encoder-Decoder bottleneck by allowing the network to dynamically focus on specific parts of the source text at every step of generation.

### Exercises
1. What is the fundamental problem with compressing a 500-word document into a single hidden state vector?

---

## SECTION 9: Self-Attention

### Learning Outcome
Understand how the Transformer repurposed Attention to operate on a single sequence.

### Core Concepts
The 2017 paper *"Attention Is All You Need"* made a radical claim: discard RNNs entirely. Take the Attention mechanism used for translation and apply it *internally* to a single sequence.
*   **Self-Attention:** Every word evaluates its mathematical relevance to every other word in the same sequence, simultaneously.
*   **Contextual Representation:** The word "bank" dynamically merges with the word "river", altering its vector space away from "finance" and towards "nature".
*   **Parallel Processing:** Because no word waits for a hidden state from a previous word, the entire matrix operation computes instantly in parallel on a GPU.

### Chapter Summary
Self-Attention mathematically resolves context polysemy (words with multiple meanings) while completely eliminating the sequential computational bottleneck of RNNs.

### Exercises
1. In the sentence "The bank of the river was beautiful", how does Self-Attention resolve the meaning of "bank" differently than Word2Vec?
2. Why does Self-Attention not require the sequential $O(N)$ processing that RNNs need? Explain in terms of matrix operations.

---

## SECTION 10: Query, Key, Value (QKV)

### Learning Outcome
Understand the three vectors that facilitate Self-Attention.

### Core Concepts
To allow words to look at each other, the model generates three vectors for every token:
*   **Query (Q):** What am I looking for?
*   **Key (K):** What do I contain?
*   **Value (V):** What is my actual semantic meaning?

### Mathematical Explanation
Given an input embedding matrix $X$ of shape $(N, d_{model})$, the model uses three learnable weight matrices ($W^Q, W^K, W^V$) to project the data:
$$ Q = X W^Q $$
$$ K = X W^K $$
$$ V = X W^V $$
**Tensor Shapes:**
If $X$ is $(B, N, d_{model})$, and $W$ is $(d_{model}, d_k)$, the resulting $Q, K, V$ matrices have the shape $(B, N, d_k)$.

### Chapter Summary
The QKV paradigm acts like a library search system. Queries search against Keys to find relevance, and when a match occurs, the Values are extracted.

### Exercises
1. If the query for "cat" has a high dot product with the key for "feline" but a low dot product with the key for "apple", what does this tell us about how the model represents these words?
2. Why must the Query and Key have the same dimension $d_k$?

---

## SECTION 11: Scaled Dot-Product Attention

### Learning Outcome
Mathematically derive the core formula of the Transformer and trace a full numerical example.

### Core Concepts
$$ \text{Attention}(Q, K, V) = \text{Softmax}\left(\frac{QK^T}{\sqrt{d_k}}\right)V $$

### Mathematical Explanation
1.  **Dot Product ($QK^T$):** By multiplying Queries by transposed Keys, we calculate a raw similarity score between every word and every other word. Shape: $(N, N)$.
2.  **Scaling ($\sqrt{d_k}$):** If the dimension $d_k$ is large, the dot products explode into massive numbers. This pushes the Softmax function into flat regions with near-zero gradients. Dividing by the square root of the dimension stabilizes variance.
3.  **Softmax:** Converts the scores into percentages (Attention Weights).
4.  **Value Aggregation ($\times V$):** We multiply the weights by the Value vectors to compute the final contextualized outputs.

### Numerical Example Walkthrough
Sequence: "The cat". Dimension: 3.
$Q = \begin{bmatrix} 1 & 0 & 2 \\ 2 & 2 & 1 \end{bmatrix}$ (Row 1: "The", Row 2: "cat")
$K^T = \begin{bmatrix} 0 & 2 \\ 1 & 1 \\ 1 & 0 \end{bmatrix}$

**Step 1: QK^T**
"cat" $Q \cdot$ "cat" $K$: $(2\times2) + (2\times1) + (1\times0) = 6$
"cat" $Q \cdot$ "The" $K$: $(2\times0) + (2\times1) + (1\times1) = 3$
Raw Matrix: $\begin{bmatrix} 2 & 2 \\ 3 & 6 \end{bmatrix}$

**Step 2: Scale** (Divide by $\sqrt{3} \approx 1.73$)
Scaled Matrix: $\begin{bmatrix} 1.15 & 1.15 \\ 1.73 & 3.46 \end{bmatrix}$

**Step 3: Softmax** (Row-wise)
Row 2 ("cat"): $e^{1.73} / (e^{1.73} + e^{3.46}) \approx 0.15$.
"cat" gives 15% attention to "The", and 85% attention to itself.

**Step 4: Multiply by V**
The new vector for "cat" becomes $0.15 \times V_{\text{The}} + 0.85 \times V_{\text{cat}}$.

### Chapter Summary
Scaled Dot-Product attention computes an $N \times N$ similarity matrix, scales it for gradient stability, converts it to probabilities, and uses it to weight the final output vectors.

### Exercises
1. If sequence length $N = 512$, what is the exact shape of the $QK^T$ matrix?
2. Mathematically explain why exceptionally large numbers in the Softmax function lead to the Vanishing Gradient problem during backpropagation.

---
## SECTION 12: Multi-Head Attention

### Learning Outcome
Understand how Multi-Head Attention (MHA) isolates different linguistic features simultaneously.

### Core Concepts
A single attention calculation averages out context. To capture complex grammar, the $d_{model}$ vector is mathematically split into $H$ heads.
*   Head 1 calculates $QK^T \times V$ and finds verbs.
*   Head 2 calculates $QK^T \times V$ and finds adjectives.
*   The heads execute in parallel and are concatenated at the end.

### Mathematical Explanation
Input shape: $(B, N, d_{model})$.
1.  **Split:** Reshape to $(B, N, H, d_k)$. 
2.  **Transpose:** Swap dimensions to $(B, H, N, d_k)$. Now, the $H$ dimension acts like an independent batch dimension.
3.  **Attention:** Compute Scaled Dot-Product Attention independently for all $H$ heads.
4.  **Concatenation:** Transpose back to $(B, N, H, d_k)$, then flatten the last two dimensions to return to $(B, N, d_{model})$.

### Chapter Summary
MHA allows the model to jointly attend to information from different representation subspaces at different positions.

### Exercises
1. If $d_{model} = 1024$ and $H = 16$, what is the specific dimension $d_k$ of a single head?

---

## SECTION 13: Cross-Attention

### Learning Outcome
Understand how the Transformer bridges two different sequences using Cross-Attention.

### Core Concepts
While Self-Attention operates within a single sequence, Cross-Attention operates *between* two sequences. This is the mechanism that connects the Encoder to the Decoder in the original Transformer.
*   **Encoder-Decoder Cross-Attention:** The Decoder's Queries attend to the Encoder's Keys and Values. This allows the Decoder to "read" the source sequence (e.g., English) while generating the target sequence (e.g., French).
*   **Key Difference vs Self-Attention:** In Cross-Attention, $Q$ comes from the Decoder, but $K$ and $V$ come from the Encoder output. The target sequence queries the source sequence.

### Mathematical Explanation
Given Decoder hidden states $X_{dec}$ and Encoder output states $X_{enc}$:
$$ Q = X_{dec} W^Q $$
$$ K = X_{enc} W^K $$
$$ V = X_{enc} W^V $$
$$ \text{CrossAttention}(Q, K, V) = \text{Softmax}\left(\frac{QK^T}{\sqrt{d_k}}\right)V $$

**Tensor Shapes** ($B$ = batch, $N_{dec}$ = target length, $N_{enc}$ = source length):
*   $Q$: $(B, N_{dec}, d_k)$
*   $K$: $(B, N_{enc}, d_k)$
*   $V$: $(B, N_{enc}, d_v)$
*   Attention scores: $(B, N_{dec}, N_{enc})$ -- each target position attends to all source positions.
*   Output: $(B, N_{dec}, d_v)$

### Architectural Role
In the original Transformer Decoder, each block contains **three** sublayers:
1. Masked Self-Attention (Decoder attends to itself, causally)
2. Cross-Attention (Decoder attends to Encoder outputs)
3. Feed-Forward Network

This tri-layered block is what distinguishes Encoder-Decoder models (like T5) from Decoder-only models (like GPT).

### Chapter Summary
Cross-Attention is the bridge that allows a Decoder to condition its generation on a separate Encoder's representation. It replaces Self-Attention's shared QKV source with a cross-source Q-KV pair, enabling sequence-to-sequence tasks like translation and summarization.

### Exercises
1. If the Encoder output has shape $(4, 128, 512)$ and the Decoder hidden state has shape $(4, 32, 512)$, what is the shape of the Cross-Attention score matrix?
2. Why does GPT not use Cross-Attention?

---

## SECTION 14: Positional Encoding

### Learning Outcome
Understand how the Transformer overcomes its native inability to recognize sequence order.

### Core Concepts
Because Attention evaluates all tokens simultaneously via matrix multiplication, the model has absolutely no concept of word order. "Dog bites man" and "Man bites dog" yield identical mathematical representations.
*   **The Fix:** Before entering the Attention layer, we add a mathematical "time-stamp" vector to the embedding vector.

### Mathematical Explanation
The original paper used fixed sinusoidal waves of varying frequencies.
$$ PE_{(pos, 2i)} = \sin(pos / 10000^{2i/d_{\text{model}}}) $$
$$ PE_{(pos, 2i+1)} = \cos(pos / 10000^{2i/d_{\text{model}}}) $$
Modern implementations often use **Learned Positional Embeddings** (letting the network learn the time-stamps) or **RoPE** (Rotary Position Embedding), which rotates the vectors in the complex plane to encode relative distance.

### Chapter Summary
Positional Encodings inject temporal order into the static embedding vectors, giving the Transformer a sense of sequence.

### Exercises
1. Explain why adding a positional vector directly to the semantic embedding vector does not mathematically destroy the semantic meaning of the word.

---

## SECTION 15: Transformer Block

### Learning Outcome
Understand the auxiliary components that stabilize the core MHA mechanism in deep networks.

### Core Concepts
*   **Residual Connections:** Highways that add the original input to the output ($x + \text{Layer}(x)$). This prevents Vanishing Gradients during backpropagation in deep networks.
*   **LayerNorm:** Normalizes the data across the embedding dimension to a mean of 0 and variance of 1 to stabilize training.
*   **Feed Forward Network (FFN):** Processes each token independently. Expands dimensionality by 4x to memorize factual knowledge, then shrinks it back.

### Activation Functions in the FFN
The FFN's expansion-contraction pattern is always paired with a non-linear activation:
*   **ReLU:** $\max(0, x)$. Simple and cheap, but kills negative gradients (dying ReLU problem).
*   **GELU (Gaussian Error Linear Unit):** $x \cdot \Phi(x)$ where $\Phi$ is the standard Gaussian CDF. Smoother than ReLU; used in BERT, GPT-3. Approximated as $0.5x(1 + \tanh(\sqrt{2/\pi}(x + 0.044715x^3)))$.
*   **SwiGLU (Swish-Gated Linear Unit):** An element-wise product of two linear projections, one activated by Swish ($x \cdot \sigma(x)$). Used in LLaMA, PaLM. Introduces a gating mechanism that improves training dynamics.
$$ \text{SwiGLU}(x) = (xW_1) \odot \text{Swish}(xW_2) $$
*   **SwiGLU requires 3 weight matrices** (rather than 2 for standard FFN). To keep total parameters comparable to a standard 4x FFN, models using SwiGLU typically set the intermediate dimension to $\frac{8}{3}d_{model} \approx 2.67d_{model}$ (used in LLaMA, Mistral) rather than $4d_{model}$.

### Normalization Variants
*   **Post-Norm (Original Transformer):** LayerNorm applied *after* the residual add ($x + \text{MHA}(\text{LN}(x))$). Harder to train in deep stacks; requires careful learning rate scheduling and warmup.
*   **Pre-Norm (Modern Standard):** LayerNorm applied *before* each sublayer ($x + \text{MHA}(\text{LN}(x))$). Output grows with depth, but gradients flow more cleanly. Used in GPT-2, GPT-3, LLaMA.
*   **RMSNorm:** Replaces LayerNorm's mean-centering with pure root-mean-square scaling. Computes $\text{RMS}(x) = \sqrt{\frac{1}{d}\sum_i x_i^2}$, then $\bar{x} = x / \text{RMS}(x) \cdot \gamma$. Simpler and faster (~15% speedup); used in LLaMA, Mistral, Gemma.

### Mathematical Explanation
A modern (Pre-Norm) Transformer block sequences these operations:
1.  **LayerNorm** $\rightarrow x_{norm}$
2.  **Multi-Head Attention** on $x_{norm}$ $\rightarrow x_{attn}$
3.  **Residual Add:** $x = x + x_{attn}$
4.  **LayerNorm** $\rightarrow x_{norm2}$
5.  **FFN** on $x_{norm2}$ $\rightarrow x_{ffn}$
6.  **Residual Add:** $x = x + x_{ffn}$

### Chapter Summary
A Transformer block combines MHA, FFN, LayerNorm (or RMSNorm), and Residuals to create a stable, highly scalable architectural unit. Modern models overwhelmingly prefer Pre-Norm with RMSNorm and gated activation functions like SwiGLU.

### Exercises
1. Why does Post-Norm require a warmup schedule while Pre-Norm does not?
2. Compare the parameter counts of a standard FFN vs a SwiGLU FFN given $d_{model} = 4096$ and the expansion factor is 4.

---

## SECTION 16: Tensor Shape Walkthrough (IMPORTANT)

### Learning Outcome
Track the exact dimensions of a tensor through the entire architecture to bridge theory and implementation.

### Core Concepts
Let Batch Size $B=32$, Sequence Length $N=512$, Embedding Dimension $d_{model}=768$, Heads $H=12$, Vocab $V=50K$.

### Mathematical Explanation: The Shape Pipeline
*   **Input IDs:** `(B, N)` $\rightarrow$ `(32, 512)`
*   **Embeddings:** `(B, N, d_model)` $\rightarrow$ `(32, 512, 768)`
*   **Q, K, V Projections:** `(B, N, d_model)` $\rightarrow$ `(32, 512, 768)`
*   **Split into Heads:** `(B, H, N, d_k)` $\rightarrow$ `(32, 12, 512, 64)`
*   **Attention Scores ($QK^T$):** `(B, H, N, N)` $\rightarrow$ `(32, 12, 512, 512)`
*   **Attention Output ($\times V$):** `(B, H, N, d_k)` $\rightarrow$ `(32, 12, 512, 64)`
*   **Concatenation:** `(B, N, d_model)` $\rightarrow$ `(32, 512, 768)`
*   **FFN Expand:** `(B, N, 4 * d_model)` $\rightarrow$ `(32, 512, 3072)`
*   **FFN with SwiGLU (if applicable):** `(B, N, int(8/3 * d_model))` $\rightarrow$ `(32, 512, 2048)` per gate, requiring 3 weight matrices instead of 2 (to match standard FFN parameter count).
*   **Final Output:** `(B, N, d_model)` $\rightarrow$ `(32, 512, 768)`
*   **Logits:** `(B, N, V)` $\rightarrow$ `(32, 512, 50000)`

### Chapter Summary
The input tensor shape `(B, N, d_model)` is strictly preserved at the output of the block, allowing $N$ blocks to be stacked infinitely.

---

## SECTION 17: Padding and Attention Masks

### Learning Outcome
Understand how the Transformer handles variable-length sequences in a fixed-size batch.

### Core Concepts
Real-world sequences have different lengths. To batch them efficiently, shorter sequences are padded with a special `[PAD]` token to match the longest sequence in the batch. However, padding tokens must be prevented from participating in Attention.

*   **Padding Mask:** A binary mask (0s and 1s) indicating which positions are real tokens and which are padding.
*   **Combined Mask (Decoder):** In autoregressive models, the causal mask and padding mask are combined via element-wise logical AND. Positions that are padding OR future tokens both receive $-\infty$ before Softmax.

### Mathematical Explanation
Given a batch of sequences of lengths $[4, 7, 5]$, the batch pads all to $N=7$:

```
Sequence 1: [tok1, tok2, tok3, tok4, PAD, PAD, PAD]
Sequence 2: [tok1, tok2, tok3, tok4, tok5, tok6, tok7]
Sequence 3: [tok1, tok2, tok3, tok4, tok5, PAD, PAD]
```

The padding attention mask $M_{pad}$ is a matrix where $M_{ij} = 0$ if position $i$ or $j$ is padding, otherwise 1.

$$ \text{Attention}(Q, K, V) = \text{Softmax}\left(\frac{QK^T}{\sqrt{d_k}} + M\right)V $$

Where $M$ contains $-\infty$ at masked positions and 0 elsewhere. After adding $-\infty$, the Softmax outputs 0 for those positions, effectively erasing them.

### Mask Types Summary
| Mask Type | Shape | Purpose |
| :--- | :--- | :--- |
| **Padding Mask** | $(B, N)$ or $(B, 1, 1, N)$ | Prevents attending to `[PAD]` tokens |
| **Causal Mask** | $(N, N)$ | Prevents attending to future tokens |
| **Combined Mask** | $(B, 1, N, N)$ | Both padding and causality enforced |

### Chapter Summary
Padding masks ensure variable-length batched sequences do not attend to meaningless `[PAD]` tokens. Combined with causal masks, they produce the final attention matrix used in decoder inference and training.

### Exercises
1. Why is the padding mask broadcastable from shape $(B, 1, 1, N)$ to $(B, H, N, N)$ in the attention computation?
2. What happens mathematically if padding tokens are NOT masked during training?

---

## SECTION 18: Complexity Analysis

### Learning Outcome
Understand the mathematical bottlenecks that prevent Transformers from processing infinite text.

### Core Concepts
The defining characteristic of Self-Attention is calculating the relationship between every token and every other token. This creates a $N \times N$ matrix.

### Mathematical Explanation
*   **Time Complexity:** $O(N^2 \cdot d_{model})$
*   **Memory Complexity:** $O(N^2)$

If a sequence has 1,000 tokens, the attention matrix requires $1,000,000$ cells. If the sequence doubles to 2,000 tokens, the memory requirements do not double; they quadruple to $4,000,000$.

### Example
Why are long contexts expensive? A 1-Million token context window (like Gemini 1.5 Pro) requires mathematically evaluating 1 Trillion relationships per attention head, per layer. The GPU memory explodes instantly.

### Chapter Summary
The quadratic $O(N^2)$ scaling forced the invention of **FlashAttention**, an algorithm that calculates attention in tiny hardware tiles to prevent the full matrix from ever materializing in the GPU's memory.

### Exercises
1. If sequence length increases by 10x, by what factor does the memory requirement of the Attention Score matrix increase?

---

## SECTION 19: Efficient Attention Variants

### Learning Outcome
Understand alternative attention mechanisms that reduce the $O(N^2)$ bottleneck.

### Core Concepts
Full Self-Attention's quadratic cost is prohibitive for long sequences. Several variants reduce this complexity.

### Sparse / Sliding Window Attention
Instead of attending to all $N$ tokens, each token only attends to a local window of $W$ neighbors.
*   **Complexity:** $O(N \cdot W)$ where $W \ll N$.
*   **Used in:** Mistral, Longformer, BigBird, GPT-3 (for certain layers).
*   **Trade-off:** Loses direct access to distant tokens, but multiple stacked layers propagate information across the window.

### FlashAttention (Detailed)
FlashAttention is not an approximation; it computes exact attention but tiles the computation to fit in the GPU's fast SRAM (19 TB/s) rather than slow HBM (1.5 TB/s).
1.  **Tiling:** $Q$, $K$, $V$ are split into blocks that fit in SRAM.
2.  **On-Chip Computation:** The attention score block is computed, softmax is applied, and the output block is accumulated -- all within SRAM.
3.  **Incremental Softmax:** FlashAttention recomputes the normalization statistics on the fly, avoiding the need to write the full $N \times N$ matrix to HBM.

This yields **2-4x speedup** and **10-20x memory savings** for long sequences.

### Attention Variants Comparison
| Variant | Complexity | Key Idea |
| :--- | :--- | :--- |
| Full Attention | $O(N^2)$ | Every token attends to every token |
| Sliding Window | $O(N \cdot W)$ | Attend only to $W$ local neighbors |
| Dilated Sliding Window | $O(N \cdot W)$ | Sliding window with gaps to extend reach |
| Global + Sliding | $O(N \cdot W + N \cdot G)$ | Selected "global" tokens attend everywhere |
| FlashAttention | $O(N^2)$ | Exact attention, IO-aware tiling (practical speedup) |

### Chapter Summary
While the theoretical complexity of attention remains $O(N^2)$, clever algorithms like sliding window attention and FlashAttention make long-context processing feasible by either reducing the effective receptive field or optimizing memory access patterns.

### Exercises
1. If $N = 100,000$ and $W = 4096$, what is the memory ratio between full attention and sliding window attention?
2. Why does FlashAttention still compute exact attention despite using tiling?

---

## SECTION 20: Encoder Architecture

### Learning Outcome
Understand the unmasked architecture of BERT.

### Core Concepts
The Encoder uses **Unmasked Self-Attention**. Word 3 can mathematically look at Word 1 (past) and Word 5 (future) simultaneously.
*   **Bidirectional Context:** Achieves 100% reading comprehension of the sequence.
*   **BERT Foundations:** Trained via Masked Language Modeling (hiding a word in the middle and forcing the model to guess it using surrounding context).

### Chapter Summary
Encoders are strictly used for understanding, classification, and search ranking, as they cannot generate text autoregressively.

---

## SECTION 21: Decoder Architecture

### Learning Outcome
Understand the masked architecture of GPT and autoregressive generation.

### Core Concepts
The Decoder uses **Masked Self-Attention**. 
*   **The Causal Mask:** During the $QK^T$ matrix multiplication, the upper-right triangle (future tokens) is forcefully overwritten with negative infinity ($-\infty$). Softmax($-\infty$) = 0.
*   **Autoregressive Generation:** The model predicts Word 4 using only Words 1, 2, and 3. Word 4 is then appended to the input to predict Word 5.
*   **GPT Foundations:** Trained via Next-Token Prediction.

### Chapter Summary
Decoders are mathematically blinded to the future, forcing them to learn how to predict it. They are the engines of modern Generative AI chatbots.

---

## SECTION 22: Architecture Comparison Table

| Model | Architecture | Attention Type | Purpose |
| :--- | :--- | :--- | :--- |
| **Transformer** | Encoder-Decoder | Self + Cross | Translation, Summarization |
| **BERT** | Encoder Only | Bidirectional Self | Understanding, Classification |
| **GPT** | Decoder Only | Causal Self | Generation |
| **T5** | Encoder-Decoder | Self + Cross | Text-to-Text tasks |

---

## SECTION 23: Weight Tying

### Learning Outcome
Understand how input and output embeddings can share parameters to reduce model size.

### Core Concepts
The embedding matrix and the final linear (unembedding) layer both map between $d_{model}$ and $V$ dimensions. Weight tying sets these two matrices equal, sharing all parameters.

*   **Mechanism:** Instead of having a separate embedding matrix $W_{emb}$ of shape $(V, d_{model})$ and a separate output projection $W_{out}$ of shape $(d_{model}, V)$, we set $W_{out} = W_{emb}^T$.
*   **Benefit:** Saves $V \times d_{model}$ parameters. For a 50K vocabulary with 768-dim embeddings, this saves ~38M parameters.
*   **Used in:** GPT-2, Transformer (original paper), ALBERT (cross-layer tying).

### Mathematical Explanation
Standard: $\text{logits} = h \cdot W_{out}$ where $h$ is the final hidden state.
Tied: $\text{logits} = h \cdot W_{emb}^T$ (reusing the same embedding lookup table).

This works because the network must learn that the same vector space suffices for both encoding input tokens and predicting output tokens. Empirically, this constraint acts as a regularizer and improves perplexity in smaller models.

### Chapter Summary
Weight tying shares the embedding and unembedding matrices, saving hundreds of millions of parameters in large-vocabulary models without significant quality loss.

### Exercises
1. If $V = 100,000$ and $d_{model} = 2048$, how many parameters does weight tying save?
2. Why might weight tying be less effective for very large models?

---

## SECTION 24: Training Transformers

### Learning Outcome
Understand the mathematical pipeline of training an LLM.

### Core Concepts
*   **Forward Pass:** Pass a dataset (e.g., the internet) through the model. It outputs probabilities for the next word.
*   **Cross Entropy Loss:** Mathematically penalizes the model for predicting the wrong word.
*   **Backpropagation:** The Chain Rule of calculus calculates gradients backwards through the $N$ layers.
*   **AdamW & Gradient Descent:** The optimizer adjusts the billions of weights slightly to minimize the loss.
*   **Gradient Checkpointing (Activation Checkpointing):** During forward pass, only a subset of activations are stored. During backward pass, the discarded activations are recomputed on the fly. This trades compute (~15-25% overhead) for memory (~50-70% reduction), enabling training of larger models on limited GPU memory.

### Mathematical Explanation: Cross Entropy Loss
$$ H(p, q) = -\sum x p(x) \log q(x) $$
If the correct next word is "Paris", $p(x) = 1.0$. If the model predicted "Paris" with probability $q(x) = 0.01$, the log penalty is massively high.

### Chapter Summary
Training is a continuous loop of predicting a word, calculating the mathematical error, and updating weights via backpropagation until the loss approaches zero.

---

## SECTION 25: Inference

### Learning Outcome
Understand how probability sampling dictates the creativity of the generated text.

### Core Concepts
Once training is done, the model is "frozen". Generation is controlled by:
*   **Greedy Search:** Always picking the highest probability token. Very repetitive.
*   **Temperature ($T$):** A scalar applied to the logits before Softmax. $T=1.0$ is default. $T > 1.0$ increases creativity/hallucinations. $T \rightarrow 0$ makes it Greedy.
*   **Top-K:** Only sample from the top $K$ most likely tokens.
*   **Top-P (Nucleus):** Only sample from the top tokens whose cumulative probability equals $P$.
*   **Beam Search:** Exploring multiple future paths simultaneously to find the best overall sentence.

### Mathematical Explanation: Temperature
$$ p_i = \frac{\exp(z_i / T)}{\sum_j \exp(z_j / T)} $$
If $T = 100$, all $\exp(z_i/T)$ values approach 1, flattening the distribution into pure random chance.

### Chapter Summary
Inference is probabilistic. We do not want the model to output the exact same sentence every time. Temperature and Top-P mathematically bound the creativity of the output.

### Exercises
1. Explain mathematically why $T = 0.0$ cannot actually be computed in the Temperature equation, and how it is implemented programmatically.

---

## SECTION 26: Prompting and In-Context Learning

### Learning Outcome
Understand how LLMs perform tasks without gradient updates by learning from the input context alone.

### Core Concepts
LLMs exhibit emergent abilities that are not explicitly trained. These capabilities arise from the autoregressive Next-Token Prediction objective combined with massive scale.

*   **Zero-Shot Prompting:** The model performs a task without any examples. E.g., "Translate to French: 'Hello' $\rightarrow$ 'Bonjour'". The model has internalized the task format during training.
*   **Few-Shot Prompting (In-Context Learning):** Provide $K$ input-output examples in the prompt before asking the target question. The model "learns" the pattern from the examples without any weight update. This works because the attention mechanism can recognize and repeat structural patterns within the context window.
*   **Chain-of-Thought (CoT) Prompting:** Adding intermediate reasoning steps ("Let's think step by step") dramatically improves performance on multi-step arithmetic and logic tasks. CoT effectively converts a single output prediction into a sequence of smaller predictions, each building on the previous.

### Mathematical Explanation
In Few-Shot learning, the prompt is structured as:
$$ [x_1, y_1, x_2, y_2, \ldots, x_k, y_k, x_{\text{query}}, ?] $$
The model predicts $y_{\text{query}}$ by attending to the $(x_i, y_i)$ pairs in the prefix. The causal mask ensures this is mathematically identical to standard autoregressive generation -- the model simply continues the sequence pattern it observed in the prompt.

### Capabilities Comparison
| Capability | Data Required | Generalization |
| :--- | :--- | :--- |
| **Zero-Shot** | No examples | Relies on training distribution coverage |
| **Few-Shot** | 2-5 examples | Pattern matching within context |
| **Chain-of-Thought** | Reasoning trace | Breaks complex tasks into sub-steps |
| **Fine-Tuning** | Thousands of examples | Actual weight updates |

### Chapter Summary
Prompting exploits the Transformer's autoregressive architecture to perform new tasks by conditioning on structured input alone. In-Context Learning is emergent at scale -- small models cannot do it, but models above ~6B parameters show reliable pattern copying within the context window.

### Exercises
1. Why does In-Context Learning NOT modify the model's weights? Trace the mathematical operations during a Few-Shot forward pass.
2. Why does Chain-of-Thought prompting improve performance on math problems specifically?

---

## SECTION 27: Modern Transformer Improvements

### Learning Outcome
Analyze the computational engineering required to scale the 2017 Transformer to modern Trillion-parameter bounds.

### Core Concepts
*   **RoPE (Rotary Position Embedding):** Rotates the $Q$ and $K$ vectors in the complex plane to encode relative position, allowing seamless extension of context windows.
*   **KV Cache:** Caches previously calculated Keys and Values in VRAM to prevent $O(N^2)$ recalculation during autoregressive inference.
*   **GQA / MQA:** Grouped Query Attention shares $K$ and $V$ heads among multiple $Q$ heads to radically shrink the VRAM footprint of the KV Cache.
*   **FlashAttention:** An IO-aware algorithm that tiles attention computations perfectly into the GPU's ultra-fast SRAM, bypassing the slow HBM.
*   **MoE (Mixture of Experts):** Slices the FFN into 8 smaller networks. A router calculates which 2 experts should process the current token, saving massive FLOPs while retaining high parameter counts.
*   **Quantization:** Reduces weights from 16-bit to 4-bit, dropping VRAM usage by 75%.
*   **LoRA (Low-Rank Adaptation):** Fine-tuning by freezing the massive base model and training tiny $A$ and $B$ decomposed matrices, enabling fine-tuning on consumer hardware.
*   **Speculative Decoding:** Accelerates inference by using a fast draft model to generate candidate tokens, then the target model verifies them in parallel. Achieves 2-3x speedup without quality loss because the verification pass is a single forward matrix multiplication.
*   **Gradient Checkpointing:** Trades compute for memory by discarding and recomputing intermediate activations during the backward pass. Enables training of very deep models on limited hardware.
*   **Distillation:** A smaller "student" model is trained to mimic the output distribution of a larger "teacher" model. The student learns from the teacher's soft probabilities rather than hard labels, capturing richer inter-class relationships. Used for model compression.
*   **Context Extension (ALiBi, YaRN, NTK-aware):**
    *   **ALiBi (Attention with Linear Biases):** Instead of adding position vectors to embeddings, ALiBi adds a bias penalty directly to the attention score proportional to the distance between tokens. This allows the model to extrapolate to longer sequences than it was trained on.
    *   **YaRN (Yet another RoPE extensioN):** Modifies the RoPE rotation frequencies to interpolate position indices, extending context length by 32x-64x with minimal fine-tuning.
    *   **NTK-aware Scaling:** Treats RoPE as a neural tangent kernel and scales frequencies non-uniformly to preserve high-frequency information when extending context.

### Mathematical Explanation: LoRA Matrix Decomposition
Fine-tuning a dense model updates $W_{old}$ to $W_{new}$ with $\Delta W$.
$$ W_{new} = W_{old} + \Delta W $$
LoRA mathematically approximates $\Delta W$ ($10000 \times 10000$) with two tiny matrices $A$ ($10000 \times 8$) and $B$ ($8 \times 10000$).
$$ \Delta W \approx B \times A $$
This drops trainable parameters from 100M to 160K (a 99.8% reduction).

### Mathematical Explanation: KV Cache Growth
During autoregressive generation at step $t$, the KV Cache stores all previous $(K, V)$ pairs:
$$ \text{KV Cache size} = 2 \times B \times H \times N_t \times d_k \times \text{bytes per param} $$
For a 70B model ($B=1$, $H=64$, $d_k=128$, FP16) at $N=4096$, this is $2 \times 1 \times 64 \times 4096 \times 128 \times 2 \approx 134\text{MB}$ per layer, or ~10GB for 80 layers. GQA reduces this by sharing KV heads.

### Chapter Summary
Scaling LLMs is a battle against the physics of GPU memory (VRAM) and bandwidth (HBM to SRAM). Algorithms like FlashAttention, MoE, LoRA, Speculative Decoding, and Context Extension methods solved these severe mathematical and physical bottlenecks.

### Exercises
1. If standard MHA uses 32 Q heads, 32 K heads, and 32 V heads, how many total heads are maintained in memory if we switch to GQA with 8 groups?
2. Why does Speculative Decoding not degrade output quality despite generating tokens without the target model's full evaluation?

---

## SECTION 28: Modern LLM Training Pipeline

### Learning Outcome
Understand the sequential multi-stage pipeline required to train a conversational AI like ChatGPT.

### Core Concepts
*   **Stage 1: Pretraining (Base Model):** Unsupervised Next-Token Prediction over the internet (Trillions of tokens). Teaches grammar, facts, and logic. Expensive and takes months.
*   **Stage 2: SFT (Supervised Fine-Tuning):** Formats the base model. Uses high-quality Q&A data to teach it the "Assistant" persona.
*   **Stage 3: RLHF (Reinforcement Learning from Human Feedback):** Humans rank AI outputs. A separate Reward Model mathematically scores responses. The LLM plays a game to maximize the Reward Model score.
*   **Stage 4: DPO (Direct Preference Optimization):** A modern replacement for RLHF that bypasses the separate Reward Model by injecting human preferences directly into the Loss function.

### Chapter Summary
A raw Base Model is useless as a chatbot; it will simply autocomplete your prompt. The pipeline of SFT and RLHF forces the model to adopt a helpful, harmless, and honest persona.

### Exercises
1. Why does an LLM require SFT and RLHF? What would happen if you deployed a pure Pre-trained Base Model as a customer service chatbot?

---

## SECTION 29: Architecture Families

### Learning Outcome
Understand the major architectural lineages of modern LLMs and how they differ from the original Transformer.

### Core Concepts
Since 2017, three dominant architectural families have emerged, each making distinct design choices.

### GPT Family (Decoder-Only, Causal)
The most widely deployed architecture for generative AI.
| Model | Key Innovations |
| :--- | :--- |
| **GPT-1** | Decoder-only, 117M params, pre-training + fine-tuning paradigm |
| **GPT-2** | LayerNorm moved to input (Pre-Norm), 1.5B params |
| **GPT-3** | Massive scale (175B), in-context learning discovered |
| **GPT-4** | MoE architecture, multimodal, 1.7T params (rumored) |
| **ChatGPT** | GPT-3.5 + RLHF alignment |

### LLaMA Family (Decoder-Only, Optimized)
Meta's open-weight family that established the modern blueprint for efficient training and inference.
| Variant | Deviations from GPT |
| :--- | :--- |
| **LLaMA-1** | Pre-RMSNorm, SwiGLU activation, RoPE, no bias terms |
| **LLaMA-2** | Same architecture, 40% more training data, GQA for 70B variant |
| **LLaMA-3** | 128K vocabulary (vs 32K), grouped query attention for all sizes, 15T training tokens |
| **Mistral** | Sliding window attention, 8x MoE (Mixtral) |

### Encoder-Decoder Family
| Model | Key Innovations |
| :--- | :--- |
| **T5** | Text-to-text framework, all NLP tasks cast as text generation |
| **Flan-T5** | Instruction fine-tuned T5 |
| **BART** | Denoising autoencoder, combines BERT encoder + GPT decoder |

### Architectural Decision Comparison
| Decision | GPT-3 | LLaMA-2 | T5 | BERT |
| :--- | :--- | :--- | :--- | :--- |
| Normalization | Pre-LayerNorm | Pre-RMSNorm | Pre-LayerNorm | Post-LayerNorm |
| Activation | GELU | SwiGLU | ReLU | GELU |
| Positional Encoding | Learned | RoPE | Relative | Absolute Learned |
| Bias Terms | Yes | No | Yes | Yes |
| FFN Gates | No | Yes (SwiGLU) | No | No |
| Attention | Causal | Causal | Bidirectional (Enc) + Causal (Dec) | Bidirectional |

### Chapter Summary
The LLaMA architecture (Pre-RMSNorm, SwiGLU, RoPE, no bias) has become the de facto standard for open-weight LLMs, while GPT-4 popularized MoE at scale. Understanding these architectural decisions is critical for both training and deploying modern models.

### Exercises
1. Why does LLaMA remove bias terms from linear layers? How does this affect parameter count?
2. What advantage does RoPE provide over learned positional embeddings when extending the context window?

---

## SECTION 30: End-to-End Data Flow Diagram

### Learning Outcome
Visualize the complete, uninterrupted data flow of a generative Transformer during inference.

### Core Concepts
When a user presses "Submit" on an LLM, a strict sequence of mathematical operations instantly triggers. The entire 96-layer architecture evaluates the input, calculates probabilities, samples a token, and repeats.

### Diagram
```mermaid
graph TD
  User[User Prompt] --> Tok[Tokenization BPE]
  Tok --> Embed[Embeddings & RoPE]
  Embed --> Layers[96 Transformer Layers]
  Layers --> Attn[Self-Attention mixes context]
  Attn --> FFN[FFN memorizes facts]
  FFN --> KV[KV Cache saves state]
  KV --> Logits[Final Logits computed]
  Logits --> Softmax[Softmax normalization]
  Softmax --> Sample[Top-p / Temp Sampling]
  Sample --> Token[Next Token Generated]
  Token -.->|Autoregressive Loop| Tok
```

### Chapter Summary
The LLM pipeline is an autoregressive loop. Every generated word is appended to the context window, and the entire mathematical process repeats to generate the next word until an `[EOS]` (End of Sequence) token is sampled.

---

## SECTION 31: Multimodal Transformers

### Learning Outcome
Understand how Transformer architectures extend beyond text to process images, audio, and video.

### Core Concepts
The Transformer's flexibility as a sequence processor makes it natural to extend to other modalities by converting non-text data into token-like sequences.

### Vision Transformer (ViT)
Instead of using convolutional layers, ViT splits an image into fixed-size patches (e.g., $16 \times 16$ pixels), flattens each patch into a vector, and projects it to $d_{model}$. These patch embeddings are treated exactly like token embeddings in a standard Transformer.
$$ \text{Image} \in \mathbb{R}^{H \times W \times C} \rightarrow \text{Patches} \in \mathbb{R}^{(H/16 \cdot W/16) \times (16 \cdot 16 \cdot C)} \rightarrow \text{Embeddings} \in \mathbb{R}^{N_{patches} \times d_{model}} $$
*   **Key insight:** The same Self-Attention mechanism that finds relationships between words can find relationships between image patches.
*   **Positional Encodings** are added to patch embeddings to preserve spatial layout.
*   ViT matches or exceeds CNNs on image classification once sufficient data is used.

### CLIP (Contrastive Language-Image Pretraining)
CLIP trains two separate Transformers -- a text encoder and an image encoder (ViT) -- to produce aligned embeddings.
*   **Contrastive Loss:** For a batch of $N$ image-text pairs, CLIP maximizes the cosine similarity between the $N$ correct pairs (diagonal of the similarity matrix) while minimizing it for the $N^2 - N$ incorrect pairs.
*   **Zero-Shot Transfer:** The trained model can classify images into arbitrary categories defined by text prompts (e.g., "a photo of a cat" vs "a photo of a dog") without fine-tuning.

### Multimodal LLMs
Modern systems like GPT-4V, LLaVA, and Gemini process images by projecting visual features into the text embedding space so the language model can reason about them:
1. A vision encoder (e.g., ViT or SigLIP) extracts visual features.
2. A projection layer (a learned linear or MLP) maps visual features to the LLM's embedding space.
3. The projected visual tokens are prepended to the text tokens in the context window.
4. The LLM performs autoregressive generation conditioned on both visual and text tokens.

### Chapter Summary
The Transformer is a general-purpose sequence processor. By converting images, audio, or video into sequences of patches or frames, the same Self-Attention machinery applies across modalities. Multimodal models combine modality-specific encoders with a unified language model backbone.

### Exercises
1. How many patches does a $224 \times 224$ image produce with a $16 \times 16$ patch size?
2. Why does CLIP use a contrastive loss rather than a generative loss (predicting text from images)?

---

## SECTION 32: References

The foundational academic literature underlying this study guide.

1.  **Vaswani et al.**, *"Attention Is All You Need"*, 2017. [Introduces the Transformer]
2.  **Devlin et al.**, *"BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding"*, 2018. [Introduces Encoders]
3.  **Radford et al.**, *"Improving Language Understanding by Generative Pre-Training"*, 2018. [Introduces GPT Decoders]
4.  **Brown et al.**, *"Language Models are Few-Shot Learners"*, 2020. [Proves massive scaling leads to in-context learning]
5.  **Hu et al.**, *"LoRA: Low-Rank Adaptation of Large Language Models"*, 2021. [Democratization of fine-tuning]
6.  **Dao et al.**, *"FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness"*, 2022. [Overcomes $O(N^2)$ memory limits]
7.  **Sennrich et al.**, *"Neural Machine Translation of Rare Words with Subword Units"*, 2016. [Introduces BPE tokenization]
8.  **Wu et al.**, *"Google's Neural Machine Translation System: Bridging the Gap between Human and Machine Translation"*, 2016. [Introduces WordPiece tokenization]
9.  **Kudo & Richardson**, *"SentencePiece: A simple and language independent subword tokenizer and detokenizer for Neural Text Processing"*, 2018. [Introduces SentencePiece]
10. **Dosovitskiy et al.**, *"An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale"*, 2021. [Introduces Vision Transformer]
11. **Radford et al.**, *"Learning Transferable Visual Models From Natural Language Supervision"*, 2021. [Introduces CLIP]
12. **Touvron et al.**, *"LLaMA: Open and Efficient Foundation Language Models"*, 2023. [Introduces LLaMA architecture]
13. **Raffel et al.**, *"Exploring the Limits of Transfer Learning with a Unified Text-to-Text Transformer"*, 2020. [Introduces T5]

14. **Wei et al.**, *"Chain-of-Thought Prompting Elicits Reasoning in Large Language Models"*, 2022. [Introduces CoT prompting]
15. **Ouyang et al.**, *"Training Language Models to Follow Instructions with Human Feedback"*, 2022. [Introduces InstructGPT / RLHF pipeline]
16. **Rafailov et al.**, *"Direct Preference Optimization: Your Language Model is Secretly a Reward Model"*, 2023. [Introduces DPO]
17. **Leviathan et al.**, *"Fast Inference from Transformers via Speculative Decoding"*, 2023. [Introduces Speculative Decoding]
18. **Press et al.**, *"Train Short, Test Long: Attention with Linear Biases Enables Input Length Extrapolation"*, 2022. [Introduces ALiBi]
19. **Peng et al.**, *"YaRN: Efficient Context Window Extension of Large Language Models"*, 2023. [Introduces YaRN context extension]
20. **Zhang & Sennrich**, *"Root Mean Square Layer Normalization"*, 2019. [Introduces RMSNorm]
21. **Shazeer**, *"GLU Variants Improve Transformer"*, 2020. [Introduces SwiGLU activation]
22. **Press & Wolf**, *"Using the Output Embedding to Improve Language Models"*, 2017. [Introduces Weight Tying]
23. **Beltagy et al.**, *"Longformer: The Long-Document Transformer"*, 2020. [Introduces sliding window attention]
24. **Jiang et al.**, *"Mistral 7B"*, 2023. [Introduces sliding window attention in a modern LLM]
