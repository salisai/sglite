# Foundations: 

## LLMs 
A **large language model** (LLM) is an AI program trained on huge amounts of text that works by guessing the next word or piece of text in a sentence, and doing this at a massive scale with billions or even trillions of internal settings lets it write, translate, answer questions, reason, and code. 

It became possible after Google introduced the **Transformer** design in 2017, which helped models pay attention to how words relate across a whole passage, followed by breakthroughs like BERT, GPT, GPT-3, ChatGPT(2022), and open models such as LLaMA, Qwen, DeepSeek, Kimi, GLM, Inkling, Ergo(from Amazon) that made AI much more capable and widespread. 

--- 

Running large language models at scale hits two big roadblocks: 
- **cost**, and 
- **speed**

As an LLM generates text word by word, its memory needs grow with longer prompts and more users, and the saved memory helper (called the KV Cache) can take up over 70% of GPU memory when traffic is heavy; when memory runs out, the system drops cached data and has to recalculate it, which NVIDIA estimates can make generating each token 2-3X more expensive (or up to 3.5 times at peak traffic) and even drove up to 78% of monthly costs in one medium-sized customer-service setup. 

Speed matters just as much for how smooth the chat feels, measured by how fast the first word appears (**TTFT**) and how fast each following word arrives (**TPOT**), with staying at or below 150 milliseconds per token (roughly human reading speed) being a key target for real-world apps.

## Transformer 
Introduced by Google in 2017 in the paper *Attention Is All You Need*, the **Transformer** became the backbone of modern AI by using a trick called **self-attention** instead of older step-by-step designs like RNNs and CNNs. 

Self-attention lets the model look at all words in a sequence together at once, making training and processing much faster while keeping track of connections between words far apart in a sentence. It is built by stacking two main building blocks multiple times: an **encoder** block (shown on the left) to read and understand input, and a **decoder** block (shown on the right) to generate output.

![](./assets/transformer.png)

### Input Embedding 
Input Embedding layer turns raw words into meaningful lists of numbers by mapping each token ID to a learned row in an embedding table $E \in \mathbb{R}^{V \times d_{\text{model}}}$, where words with similar meanings gradually learn similar numeric patterns during training. 

![](./assets/input-embeddings.png)


For example, with a tiny vocabulary of 3 words ("cat" = ID 0, "sat" = ID 1, "dog" = ID 2) and embedding size $d_{\text{model}} = 4$, looking up "cat" and "sat" simply pulls rows 0 and 1 from the table.  


### Positional Encoding 
Because a Transformer looks at all words in a sequence at the same time rather than one by one, it does not naturally know word order on its own, so "man bites dog" and "dog bites man" would look like the same set of words without extra help(but it's not). Sinusoidal positional encoding solves this by adding a fixed, wave-based position vector to each token's embedding vector ($X = \text{Token} + PE(pos)$) without needing any extra learned parameters. 

For each token at position $pos$ (starting at $0$) and each pair index $i = 0, 1, \dots, \frac{d_{\text{model}}}{2} - 1$ across a model dimension $d_{\text{model}}$ (which is $512$ in the original paper), even dimensions ($2i$) use sine and odd dimensions ($2i+1$) use cosine:

$$PE_{(pos, 2i)} = \sin\left(\frac{pos}{10000^{2i / d_{\text{model}}}}\right)$$

$$PE_{(pos, 2i+1)} = \cos\left(\frac{pos}{10000^{2i / d_{\text{model}}}}\right)$$

- $pos$: The token's position in the sequence ($0, 1, 2, \dots, N-1$)   
- $i$: The dimension-pair index, where each $(\sin, \cos)$ pair shares the same wavelength denominator $10000^{2i / d_{\text{model}}}$   
- $d_{\text{model}}$: The total embedding size of the model (e.g., $512$)   
- $10000$: The base frequency scale (configurable).

![](./assets/positional-encoding.png)

<br/>

Small *i* values create fast-changing waves that help tell nearby positions aparts, while larger *i* values create slower waves that track relationships across longer distances. Also the values come straight from a deterministic formula, os there are no extra params to learn. 

 A single sine wave goes up and down repeatedly, so two different positions can land on the exact same sine value. Having both $\sin(\theta)$ and $\cos(\theta)$ together acts like $(x, y)$ coordinates on a circle.


### Multi-Head Attention 
Multi-Head Attention (MHA) lets a Transformer look at a sequence from multiple "perspectives" at the same time instead of relying on a single attention pass. Just like when you look at a scene and notice colors, shapes, and people at once rather than squinting at just one detail, running several smaller attention heads in parallel lets the model track different kinds of word relationships (like grammar, nearby context, or longer-range connections) simultaneously.

For an input sequence $X$ of shape [batchSize, seqLen, d_model], the model first creates three projections using learned weight matrices $W^Q, W^K, W^V$ (each of shape [d_model, d_model])

$$Q = XW^Q, \quad K = XW^K, \quad V = XW^V$$

Think of Query ($Q$) as "what am I looking for?", Key ($K$) as "what do I offer/contain?", and Value ($V$) as "what actual information do I pass along once matched?"Then Scaled Dot-Product Attention scores how much every token should attend to every other token, turns those scores into weights with softmax, and takes a weighted sum of $V$:

$$\text{Attention}(Q, K, V) = \text{softmax}\left(\frac{QK^T}{\sqrt{d_k}}\right)V$$

Dividing by $\sqrt{d_k}$ keeps dot products from growing huge when dimensions are large, which prevents softmax from saturating and crushing gradients during training. The catch with a single head is that it only forms one set of attention weights at a time, so it can get spread thin trying to capture everything at once. 

![](./assets/mha.png)


<br/>

Instead of one big attention calculation across all d_model features, **MHA** splits the features across $h$ smaller parallel heads, where each head has dimension $d_k = d_{\text{model}} / h$:   

1. Split into heads: Reshape and transpose $Q$, $K$, and $V$ from `[batchSize, seqLen, d_model]` into `[batchSize, h, seqLen, d_k]` so the GPU can treat every head as an independent mini-batch and compute all heads(h) in parallel. Here we break down `d_model` into `h` small chunks of size `d_k` so that: $$d_{\text{model}} = h \times d_k$$



2. Run attention per head: Each head $i$ computes $\text{Head}_i = \text{Attention}(Q_i, K_i, V_i)$ in its smaller $d_k$-sized space, producing a `[batchSize, seqLen, d_k]` output.

3. Glue back & project: Concatenate all $h$ heads along the feature axis back to [batchSize, seqLen, h * d_k] = [batchSize, seqLen, d_model], then multiply by an output projection matrix $W^O$ (shape [d_model, d_model]) so the heads can mix information and match the residual connection shape.


### Normalization 
Normalization rescales numbers inside a neural network to a clean, standard range so training stays stable and learns faster. In a Transformer, LayerNorm normalizes across all features of a single token/sample at a time, resetting the distribution to roughly mean $0$ and variance $1$ before letting the model tune it back:

 - Average the values across the layer's $d$ features: $\mu = \frac{1}{d}\sum_{i=1}^{d} v_i$

 - Measure spread around the mean (adding a tiny $\varepsilon \approx 10^{-6}$ so we never divide by zero): $\sigma = \sqrt{\frac{1}{d}\sum_{i=1}^{d}(v_i - \mu)^2 + \varepsilon}$

 - Shift and scale each value: $\hat{v} = \frac{v - \mu}{\sigma}$

 - Multiply by learnable $\gamma$ and add learnable $\beta$ so the model can restore whatever scale/shift works best: $\text{Output} = \gamma \cdot \hat{v} + \beta$


 ### Residual Connection 
 A residual connection (or skip connection) is a direct shortcut that skips over one or more layers and adds the earlier input $x$ straight to the layer's output. 
 
 Instead of forcing a sub-layer $F(x)$ to learn a full target transformation on its own, the block learns the change/correction (the residual) on top of $x$, so if a layer isn't needed it can just push zeros and pass $x$ along, giving gradients a cleaner path backward and preventing deep networks from degrading as you stack more layers.In the original Transformer's Add & Norm block (Post-Norm), the order is: sub-layer → residual add → layer norm, written as:$$\text{Output} = \text{LayerNorm}\big(x + F(x)\big)$$


### Feed-Forward Network(FFN)
The Feed-Forward Network (FFN) is a two-layer dense block applied independently to each token position after attention. In the original Transformer, it expands each token's representation, applies a ReLU nonlinearity in the middle, and projects it back to the original size.

$$\text{FFN}(x) = \max(0,\; xW_1 + b_1)W_2 + b_2$$

- Expand ($d_{\text{model}} \to d_{\text{ff}}$): Project the input vector from $512$ up to $2048$ dimensions ($4\times$ wider) using $W_1$ and $b_1$.

- Activate ($\max(0, \cdot)$): Apply ReLU only after the first linear layer—zeroing out negative numbers and keeping positive ones as they are.

- Compress ($d_{\text{ff}} \to d_{\text{model}}$): Project back from $2048$ down to $512$ dimensions using a second linear layer ($W_2$ and $b_2$) with no activation function after it.

<br/>


ReLU is simply $\text{ReLU}(z) = \max(0, z)$, which is fast and easy to differentiate (slope is $0$ for $z < 0$ and $1$ for $z > 0$, unlike Sigmoid or Tanh). More broadly, a good activation function needs three things:

- Nonlinearity: Without a nonlinear activation, stacking linear layers still collapses into a single linear transformation

- Differentiability: It needs a clean derivative (or subgradient, like at $x = 0$) almost everywhere so backpropagation and gradient descent can train the weights.

- Computational efficiency: Because activations run billions of times during training and inference, keeping the math lightweight saves serious compute

--- 

## Inference 
**Inference** is the forward-pass process where an already-trained LLM takes a user prompt, converts it into token IDs and embeddings, computes contextual representations through layers like self-attention, and predicts the next token one step at a time, feeding each newly generated token back into the input autoregressively until completion or a stop condition is reached, without updating model weights or learning new capabilities.

LLM training shapes capabilities, inference makes those capabilities useful, and inference can also guide the evolution of training.

### Training and Inference 
---
At a single token step, both training and inference compute a probability distribution over the vocabulary using the same underlying math. The big difference is where the context comes from, how much can happen in parallel, and what gets updated:

- **Training (learning weights)**: Uses ground-truth tokens from the dataset with a causal mask so all positions can be scored in parallel in one forward pass, followed by backward propagation to update parameters. Intermediate activations must be saved for gradients.

- Inference (generating text): Uses the user prompt plus tokens the model itself has already generated, with fixed weights and no backward pass. Because each new token depends on the previous generated token, token-to-token generation is sequential, even though matrix math inside each step (like QKV projections, attention over context, and FFN) is heavily parallel.


### KV cache matters
--- 
In autoregressive inference, generating token after token without saving past work would mean recomputing Keys and Values across the entire growing context every single step, like re-reading everything from scratch every time you write a new word. 

- KV Cache stores past Keys and Values across layers so each new step only computes what is new, cutting redundant math and lowering latency.

- The trade-off: KV Cache eats extra GPU memory, which becomes tight under high concurrency or long contexts, making KV Cache management a central lever for balancing speed and serving cost.


### Training Run vs Serving at Scale 
---
Training is a massive upfront compute spike; inference is a recurring cost that accumulates across millions of requests. Using the 8B-parameter ($N = 8 \times 10^9$, BF16) example:

#### Training cost 
---
- Following a roughly 20:1 tokens-to-parameters scaling rule, an 8B model takes about 160B tokens ($D = 1.6 \times 10^{11}$).

- Training takes roughly $6ND$ FLOPs ($\approx 2N$ forward $+ 4N$ backward per token): $$6 \times (8 \times 10^9) \times (1.6 \times 10^{11}) \approx 7.7 \times 10^{21}\text{ FLOPs}$$

- One H100 GPU at 990 TFLOPs ($990 \times 10^{12}$ FLOPs/sec) runs for $24 \times 3600 = 86,400$ seconds in a day:

  - $$\text{FLOPs by 1 H100 in 1 day} = 990 \times 10^{12} \times 86,400 \approx 8.55 \times 10^{19}\text{ FLOPs}$$

  - Divide total training FLOPs by one H100's daily output: $$\frac{7.7 \times 10^{21}}{8.55 \times 10^{19}} \approx 90\text{ H100-days}$$

Because GPUs rarely hit 100% sustained peak utilization in real clusters (due to communication overhead, memory bounds, and kernel launch gaps), real-world GPU-days are higher than that ideal 90-day floor.

#### Inference cost 
---
- A forward-only pass uses roughly $2N \times (\text{len}_{\text{input}} + \text{len}_{\text{output}})$ FLOPs. 

- For a 512-token prompt and 128 generated tokens (640 total tokens):$$2 \times (8 \times 10^9) \times (512 + 128) \approx 1 \times 10^{13}\text{ FLOPs}$$

- Each single request looks tiny compared to training, but serving 1,000,000 requests/day adds up to tens of thousands of dollars per month, and over a year can exceed the original training cost. That is why inference optimization focuses on cutting latency and GPU memory, raising throughput, and driving down per-request cost.

<br/>


### Prefill and Decode 
---
Once an LLM is trained, turning a prompt into a response runs through two main execution stages with completely different compute and memory behavior:

- The user sends a multi-token prompt, and the inference engine's scheduler (such as SGLang's scheduler) routes it to an available GPU or GPU group.

- **Prefill stage**: Runs one forward pass over the entire prompt in parallel, builds and writes the initial KV cache, and outputs logits to sample the first output token. It has high total compute and high parallelism.

- **Decode stage**: Starts autoregressive generation one token at a time. Each step feeds only the newly generated token into a forward pass using the existing KV cache, emits the next token, and appends the new token's KV entry until an EOS token or max length is reached. Per-step math is small, while KV cache access grows every step.

- Generated token IDs are detokenized into text and sent back to the user. (Optimizations like prefix caching skip repeated work later on, so they sit outside this baseline flow.)

<br/>

Consider a batch totaling $N = 3000$ input tokens on LLaMA-7B ($L = 32$ layers, hidden size $d = 4096$, FFN intermediate size $\approx \frac{8}{3}d = 10923$, $32$ attention heads, BF16/FP16 at $2$ bytes/element).

#### FLOPs Estimate For One Forward Pass 
---
For a single layer with N tokens: 
- QKV + Output projections (4 linear layers): $2 \times 4 \times N d^2 = 8 N d^2$
- FFN (2 up-projections + 1 down-projection): $2 \times 3 \times \left(\frac{8}{3}d \times N d\right) = 16 N d^2$
- Attention core ($QK^\top$ and $\text{scores} \times V$): $2 \times 2 \times N^2 d = 4 N^2 d$

Combining all terms gives per-layer FLOPs of $24 N d^2 + 4 N^2 d$, and across $L$ layers:
$$\text{Total FLOPs}_{\text{prefill}} \approx L \times \left(24 N d^2 + 4 N^2 d\right)$$

For $N = 3000$ and $L = 32$:
- Linear projections + FFN per layer: $24 \times 3000 \times 4096^2 \approx 1.21 \times 10^{12}\text{ FLOPs/layer}$

- Attention per layer: $4 \times 3000^2 \times 4096 \approx 1.47 \times 10^{11}\text{ FLOPs/layer}$

- All 32 layers total: $\approx 43.4\text{ TFLOPs}$ (at a theoretical 312 TFLOPs A100 peak, ~0.14 s of pure compute, though real utilization is lower)

<br/>

![](./assets/comparison.png)
At medium lengths (a few thousand tokens), FLOPs grow roughly linearly with $N$, while very long prompts make the quadratic $N^2$ attention cost surge.

#### Prefill Memory Traffic and Arithmetic Intensity 
---
With FP16 LLaMA-7B weights taking ~14 GB and negligible activation traffic:
- Read model weights: ~14 GB (loaded once to serve all $N$ prompt tokens in parallel).
- Write KV cache: Each token uses $2\text{ (K and V)} \times 32\text{ layers} \times 4096 \times 2\text{ bytes} \approx 0.5\text{ MB}$ $\rightarrow$ $3000$ tokens write ~1.5 GB.
- Total memory traffic: ~15–16 GB

Because 43.4 TFLOPs of math amortizes over ~15–16 GB of data movement, Prefill has high arithmetic intensity (thousands of FLOPs per byte) and is compute-bound.


#### Decode 
---
After Prefill, Decode generates one token at a time using the saved KV cache. Starting with $S = 3000$ prior tokens (1.5 GB KV cache) and $2$ bytes/element:

With $S$ historical tokens in context, per-token FLOPs are approximately:
$$\text{FLOPs per token}_{\text{decode}} \approx L \times \left(24 d^2 + 4 S d\right)$$

For the first decoded token ($S = 3000$, $L = 32$):
- Linear projections + FFN per layer: $24 \times 4096^2 \approx 4.0 \times 10^8\text{ FLOPs/layer}$
- Attention per layer: $4 \times 3000 \times 4096 \approx 4.9 \times 10^7\text{ FLOPs/layer}$
- Total across 32 layers: ~14.4 GFLOPs

On an A100 40GB, raw compute takes only ~0.05 ms, so pure math is not the bottleneck.

#### Memory Traffic, KV accumulation 
--- 
For every single token generated at $S = 3000$:
- Read all model weights: 14 GB (must be read every step for a single token)
- Read existing KV cache: 1.5 GB
- Write new token's KV entry: ~0.5 MB (negligible)
- Total memory traffic: ~15.5 GB per token

On an A100 with 1.6 TB/s (1,600 GB/s) HBM bandwidth, reading 15.5 GB takes at least $\frac{15.5\text{ GB}}{1600\text{ GB/s}} \approx \mathbf{9.7\text{ ms}}$—meaning the GPU spends almost all its time waiting on memory bandwidth

As generation continues, the KV cache grows linearly with output length:
- After 1 token: $1.5\text{ GB} + 0.5\text{ MB} \approx 1.5\text{ GB}$
- After 100 tokens: $1.5\text{ GB} + 50\text{ MB} \approx 1.55\text{ GB}$
- After 2,000 tokens: $1.5\text{ GB} + 1,000\text{ MB} \approx 2.5\text{ GB}$


## Inference Bottlenecks 
During LLM inference, performance is governed by data-movement efficiency (memory bandwidth: how fast bytes move per second) and compute throughput (how many floating-point operations units like GPU Tensor Cores can execute per second).
  
The Roofline model combines hardware limits with workload traits to show visually whether an operation is memory-bound or compute-bound:

- Horizontal axis, Arithmetic Intensity ($\text{AI}$): Floating-point operations performed per byte moved ($\text{FLOP/Byte}$).

- Vertical axis, Performance: Actual execution speed ($\text{FLOP/s}$), capped by the hardware's peak compute rate.

<br/>

At this exact $\text{AI}$, compute capacity and memory bandwidth match:
$$\text{Ridge point} = \frac{\text{Peak compute (FLOP/s)}}{\text{Memory bandwidth (Byte/s)}}$$


- Left of ridge point ($\text{AI} < \text{Ridge point}$) — Memory-bound: Actual performance is roughly $\text{AI} \times \text{Memory bandwidth}$. Compute units sit idle waiting on memory reads/writes.

- Right of ridge point ($\text{AI} \ge \text{Ridge point}$) — Compute-bound: Actual performance approaches Peak compute. Memory feeds data fast enough to saturate compute units.

<br/>

$$\text{AI} = \frac{\text{Total floating-point operations (FLOPs)}}{\text{Total memory traffic (Bytes)}}$$

- FLOPs: Counts multiplications and additions required for the task.
- Bytes: Counts data read from and written to memory (inputs, outputs, weights, intermediate values), specifically DRAM/HBM traffic, excluding cache hits.


### Prefill vs Decode Bottlenecks 
---
Using notation $N$ = prefill input tokens, $S$ = decode context/KV-cache tokens, $d$ = hidden dimension, and $L$ = number of layers:

- **Prefill memory traffic**: Reads $12d^2$ weights per layer ($4d^2$ for QKV + output projections, $8d^2$ for FFN with $\frac{8}{3}d$ intermediate size) plus $2Nd$ for input/output activations, all at $2\text{ bytes}$:

$$\text{Bytes}_{\text{prefill}} = L \times (12d^2 + 2Nd) \times 2$$

$$\text{AI}_{\text{prefill}} = \frac{L(24Nd^2 + 4N^2d)}{L(12d^2 + 2Nd) \times 2} = \frac{24Nd^2 + 4N^2d}{24d^2 + 4Nd}$$

- **Decode memory traffic** (1 generated token): Still reads all $12d^2$ weights per layer, moves $2d$ for step input/output, and reads $2Sd$ of historical K and V cache at $2\text{ bytes}$:

$$\text{Bytes}_{\text{decode}} = L \times (12d^2 + 2d + 2Sd) \times 2$$

$$\text{AI}_{\text{decode}} = \frac{L(24d^2 + 4Sd)}{L(12d^2 + 2d + 2Sd) \times 2} = \frac{24d^2 + 4Sd}{24d^2 + 4d + 4Sd}$$

Notice the scaling behavior: $\text{AI}_{\text{prefill}}$ grows linearly with prompt length $N$, whereas as $S$ grows in Decode, $\text{AI}_{\text{decode}}$ levels off near $\approx 1$.

---
For LLaMA-7B on an A100 with $312\text{ TFLOPs}$ BF16 peak and $1.6\text{ TB/s}$ bandwidth, the ridge point is $\frac{312 \times 10^{12}}{1.6 \times 10^{12}} \approx 195\text{ FLOPs/Byte}$:

- **Prefill** at $N = 100$ ($d = 4096$):
$$\text{AI}_{\text{prefill}} = \frac{24 \times 100 \times 4096^2 + 4 \times 100^2 \times 4096}{24 \times 4096^2 + 4 \times 100 \times 4096} \approx \frac{4.03 \times 10^{10} + 1.6 \times 10^8}{4.03 \times 10^8 + 1.64 \times 10^6} \approx 100$$

At $N = 100$ and batch size 1, $100 < 195$, so it is still below the ridge point, yet $\text{AI}$ is relatively high and increasing batch size or sequence length pushes it toward compute-bound.

- **Decode** at $S = 100$ ($d = 4096$):
$$\text{AI}_{\text{decode}} = \frac{24 \times 4096^2 + 4 \times 100 \times 4096}{24 \times 4096^2 + 4 \times 4096 + 4 \times 100 \times 4096} \approx 1$$


<br/>

## GPU architecture 
![](./assets/gpu1.png)
![](./assets/gpu2.png)
![](./assets/gpu3.png)
![](./assets/gpu4.png)


## KV Cache 
The **KV Cache** saves historical **Keys (K)** and **Values (V)** in memory so the model doesn't recompute them for past tokens at every generation step. Before attention runs, each token's hidden state projects into:

* **Q (Query):** What the current token looks for to match against Keys.
* **K (Key):** What each token exposes to be matched and scored for attention.
* **V (Value):** The actual content weighted by attention scores to form the output.

**How it's built and updated:**

* **Prefill:** Processes the full prompt in one pass, computes `Q`, `K`, and `V` for all tokens, and stores all `K` and `V` tensors as the initial KV Cache (`Q` is discarded after the current step).
* **Decode:** For each new token, computes only its `Q`, `K`, and `V`, appends the new `K` and `V` to the cache at each layer, and attends the new `Q` over all past + current `K` and `V`.

### KV Cache Working 
Each transformer layer $l \in \{1, \dots, L\}$ has its own weight matrices $W_k^{(l)}$ and $W_v^{(l)}$, every layer maintains its own Key and Value tensors independently:

$$\text{KV Cache} = \left[\left(K^{(1)}, V^{(1)}\right),\; \left(K^{(2)}, V^{(2)}\right),\; \dots,\; \left(K^{(L)}, V^{(L)}\right)\right]$$

At step $t$, $K_{1:t}$ and $V_{1:t}$ hold all Keys and Values from token $1$ through token $t$.   

<br/>

Once tokens $1 \dots t$ are cached, generating at position $t + 1$ follows four clean operations:
1. Project only the new token: Embed the new token's hidden state $h_{t+1}$ and compute just its single-token vectors:
$$q_{t+1} = h_{t+1}W_q, \quad k_{t+1} = h_{t+1}W_k, \quad v_{t+1} = h_{t+1}W_v$$


2. Append to the cache: Concatenate the new Key and Value onto the cached history at that layer:
$$K_{1:t+1} = \text{concat}(K_{1:t},\; k_{t+1}), \quad V_{1:t+1} = \text{concat}(V_{1:t},\; v_{t+1})$$

3. Compute single-query attention: Score $q_{t+1}$ against all cached Keys $K_{1:t+1}$ (scaling by $\sqrt{d_h}$) and aggregate over $V_{1:t+1}$:
$$o_{t+1} = \text{softmax}\left(\frac{q_{t+1}K_{1:t+1}^\top}{\sqrt{d_h}}\right)V_{1:t+1}$$

4. Pass through layers & sample: Send $o_{t+1}$ through the FFN and residual connections into the next layer; after layer $L$, project the final hidden state through the LM Head into logits, sample the next token ID (since logit indices already correspond to vocabulary IDs), and feed that ID back into the next Decode step, detokenizing IDs into text only when producing the final output.


### GPU Memory Usage of a KV Cache(Naive)
---
#### GPU Memory occupied by the KV Cache built during Prefill 
Because every transformer layer stores both a Key ($K$) and a Value ($V$) vector (giving the factor of $2$) for every token across all requests, theoretical dense KV Cache memory depends on seven variables:

- $B$: Batch size (number of requests)
- $T$: Prompt/context token count per request
- $l$: Number of generated tokens during Decode
- $L$: Number of transformer layers
- $n_{\text{kv}}$: Number of KV heads per layer
- $d_h$: Dimension per head
- $s$: Bytes per element (e.g., $2$ bytes for BF16/FP16) 

<br/>

#### During Prefill 
$$\text{KV}_{\text{bytes}} = B \times T \times L \times 2 \times n_{\text{kv}} \times d_h \times s$$

#### Additional Memory during Decode (generating l tokens)
$$\text{KV}_{\text{bytes}} = B \times l \times L \times 2 \times n_{\text{kv}} \times d_h \times s$$

#### Total KV Cache after Decode 
$$\text{KV}_{\text{bytes}} = B \times (T + l) \times L \times 2 \times n_{\text{kv}} \times d_h \times s$$

Or use $\sum_{b=1}^{B}(T_b + l_b)$ for variable lengths; note that real engines also apply Prefix/Prompt Caching, which reduces actual usage below these theoretical dense figures.

<br/>

Using Qwen3-4B-Thinking-2507 ($L = 36$ layers, $n_{\text{kv}} = 8$ KV heads, $d_h = 128$, BF16 so $s = 2$ bytes) with $B = 1$ request: 

- Prefill ($T = 100$ tokens):
    $$\text{Size}_{\text{prefill}} = 2 \times 36 \times 100 \times 8 \times 128 \times 2 = 14,745,600\text{ B} \approx \mathbf{14.06\text{ MB}}$$

- Per new Decode token ($l = 1$):
    $$\text{Size}_{\text{new}} = 2 \times 36 \times 1 \times 8 \times 128 \times 2 \approx \mathbf{0.141\text{ MB/token}}$$

- After 1 Decode step ($100 + 1$ tokens): $\approx \mathbf{14.20\text{ MB}}
- $After 200 Decode tokens ($100 + 200$ tokens):
    $$\text{Size}_{\text{total}} = 2 \times 36 \times (100 + 200) \times 8 \times 128 \times 2 \approx \mathbf{42.19\text{ MB}}$$

---
Weights are fixed, KV Cache scales: Qwen3-4B weights take roughly $2 \times 4 \times 10^9 \approx \mathbf{7.45\text{ GB}}$ in BF16. A single $4\text{K}$-token request uses only ~0.56 GB of KV Cache, growing to ~4.50 GB at $32\text{K}$ tokens—and running 8 concurrent $32\text{K}$ requests demands ~36 GB just for the KV Cache, dwarfing the model weights.

: Intermediate activations (even with FlashAttention, fused kernels, and temporary workspaces) act as a small, short-lived scratchpad that is freed or reused immediately after each layer finishes. By contrast, the KV Cache must stay alive across every Decode step and grows linearly with both layers and sequence length—making multi-request KV Cache management a primary cause of GPU out-of-memory (OOM) bottlenecks.


## Benchmark
A benchmark is a standardized, reproducible test used to measure how well an LLM or serving stack performs. In systems and inference engineering, evaluation isn't just about whether a model writes good answers—it also has to account for speed and cost. 

### Two Kinds of Benchmarks 
When people talk about LLM benchmarks, they usually mean one of two very different things:
- **Model Capacility Benchmark:** Targets the model's raw output quality (whether it "answers well"). For example, suites like MMLU, GSM8K, HumanEval, and SWE-bench test knowledge, math reasoning, coding, and problem-solving.

- **Inference Workload Benchmark**: Targets a live, deployed inference service under a given request load (whether it "runs quickly and reliably"). Measures system behavior such as TTFT, TPOT, throughput, and P99 latency.

### Why Benchmarks 
Gut feelings about a system "feeling faster" aren't enough in production. Reproducible workload benchmarks give you objective ground truth in three main ways:
- Running the exact same request workload before and after a change shows real, measurable differences rather than guesswork, helping expose where a service or hardware setup hits limits.

- Comparing two implementations, model/engine versions, or hardware types only makes sense under identical workload conditions so you can measure true gains.

- Measuring concurrency limits and latency curves ahead of time tells you how many requests one GPU can handle safely—instead of discovering bottlenecks from live production failures.

### Core Metrics 
Inference-service metrics fall into two categories: latency, which describes the response speed of an individual request, and throughput, which describes the system's overall output capacity. 

### Latency Metrics 
There are four latency metrics. 
- TTFT (Time to First Token): Total time from sending the request until the first token is generated—covering queueing and Prefill (which produces token #1). It measures perceived startup wait time.

- TPOT (Time Per Output Token): Average time per generated token after the first token, driven primarily by Decode. It reflects overall token generation speed.

- ITL (Inter-Token Latency): Time elapsed between consecutive generated tokens. Like TPOT, it captures generation cadence, but because it looks step-by-step rather than averaging, it exposes generation jitter much more easily.

- E2E latency: Total wall-clock time from sending the request to finishing the entire response.

<br/>

Suppose a request has $1,000$ input tokens, targets $200$ output tokens, and achieves $\text{TTFT} = 250\text{ ms}$ and $\text{TPOT} = 25\text{ ms}$: 
- First token: Produced by Prefill in $\text{TTFT} = 250\text{ ms}$.
- Remaining $199$ tokens:
$$\text{Remaining generation time} = 25\text{ ms} \times 199 = 4,975\text{ ms}$$

- Total End-to-End (E2E) latency:
    $$\text{E2E} = \text{TTFT} + \text{Remaining generation time} = 250 + 4,975 = 5,225\text{ ms} \approx \mathbf{5.2\text{ s}}$$

Out of $5.2\text{ s}$, Prefill takes only $250\text{ ms}$ while Decode accounts for nearly everything else. That split points directly to where optimization pays off:   

- Long-output workloads: Prioritize TPOT (Decode optimization)
- Short-output, long-input workloads (such as document Q&A): Prioritize TTFT (Prefill / prompt processing optimization).

Converting TPOT into throughput makes user experience concrete: 
$$\text{Tokens/sec} = \frac{1000\text{ ms}}{\text{TPOT (ms)}}$$


<br/>

### Throughput Metrics 
While latency measures how fast individual requests or tokens move, throughput metrics capture how much work the inference engine completes over time:

- **Throughput**: Raw output rate per unit of time—measured in tokens/s or requests/s—reflecting overall system capacity and efficiency.

- **Goodput**: Useful throughput that meets strict latency constraints. For example, if TTFT must stay under 500 ms, requests that exceed 500 ms are excluded; only compliant requests count toward Goodput.

Pushing concurrency higher can inflate raw Throughput, yet if latency blows past SLA thresholds across the board, that speed isn't usable in practice. That is why inference engineering increasingly favors Goodput over raw Throughput.

![](./assets/benchmarks.png)


