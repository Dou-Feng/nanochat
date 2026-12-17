# Nanochat study notes · Day 1 · 2026-12-17

[Study plan](README.md) · [Python](#reading-the-training-script) · [Precision](#mixed-precision) · [Autograd](#autograd) · [Batching](#gradient-accumulation) · [Distributed training](#distributed-training)

These are discussion notes. For self-review, predict the answer before reading each example. The Day 1 implementation exercise is still open.

## Reading the training script

**Q1. What does `asdict(model_config)` do?**

[GPTConfig](../../nanochat/gpt.py#L28) is a Python dataclass, similar to a C++ struct with generated methods. [base_train.py](../../scripts/base_train.py#L148) turns its fields into a dictionary for JSON logging and checkpoint metadata. Nested dataclasses are converted recursively. Other ordinary values are deep-copied.

```python
from dataclasses import asdict
from nanochat.gpt import GPTConfig

config = GPTConfig(n_layer=12, sequence_len=1024)
fields = asdict(config)
restored = GPTConfig(**fields)  # unpack keys as named arguments
```

**Q2. Why use `print0()`?**

[common.py](../../nanochat/common.py) checks the global process rank in the environment variable `RANK`, defaulting to 0. Only rank 0 prints, avoiding duplicate logs. All ranks still evaluate function arguments. For example, `print0(f"{loss.item()}")` can synchronize a CUDA tensor on every rank. Guard the expression with `if master_process:` if only rank 0 needs the value.

## Mixed precision

**Q3. How do FP8, FP16, BF16 and FP32 differ?**

Exponent bits primarily determine range. Fraction bits determine the spacing between nearby representable values. Each format below also has one sign bit.

| Format | Bytes | Exponent bits | Fraction bits | Largest finite value |
|---|---:|---:|---:|---:|
| FP32 | 4 | 8 | 23 | ≈ 3.40 × 10³⁸ |
| BF16 | 2 | 8 | 7 | ≈ 3.39 × 10³⁸ |
| FP16 | 2 | 5 | 10 | 65,504 |
| FP8 E4M3FN | 1 | 4 | 3 | 448 |
| FP8 E5M2 | 1 | 5 | 2 | 57,344 |

One billion weights take 4, 2 or 1 decimal GB at 32, 16 or 8 bits, excluding scales and training state. FP8 often uses scaling. For E4M3FN with maximum absolute input 2,000, multiply by 448/2,000 before casting, then divide by that scale after widening. Rounding remains. The RTX 3080 supports BF16 and FP16 Tensor Core operations but lacks native FP8 Tensor Core acceleration. See [fp8.py](../../nanochat/fp8.py).

**Q4. Why prefer BF16 when FP16 has more fraction bits?**

BF16 has roughly FP32's dynamic range. In FP16, 100,000 overflows to infinity and 10⁻⁸ rounds to zero under round-to-nearest. The smallest positive FP16 **normal** is about 6.10 × 10⁻⁵. Subnormals extend down to about 5.96 × 10⁻⁸. BF16 can approximate both example inputs. This matters even on one GPU.

[base_train.py](../../scripts/base_train.py#L329) uses GradScaler for FP16. Scaling the loss increases the magnitude of backward gradients before they can underflow. The optimizer needs unscaled gradients. BF16 generally needs no loss scaling.

**Q5. Why does subtracting 10⁻⁶ from a BF16 weight of 1.0 a million times leave it at 1.0?**

The update itself fits in BF16. The exact result 0.999999 is closer to 1.0 than to the next lower BF16 value, 0.99609375. Rounding each update back to BF16 discards it every time. This is **absorption**, distinct from underflow. FP32 master weights allow small changes to accumulate across steps, although FP32 also rounds.

**Q6. Where does nanochat change dtype?**

- [Linear.forward](../../nanochat/gpt.py#L45) calls `F.linear(x, self.weight.to(dtype=x.dtype))`. With FP32 weights and BF16 activations, the cast creates a temporary BF16 tensor. The optimizer still owns the FP32 parameter.
- [Embedding initialization](../../nanochat/gpt.py#L262) explicitly converts some embedding modules to BF16 in this configuration. Module-level `.to()` modifies the module in place.
- [GPT.forward](../../nanochat/gpt.py#L514) widens logits to FP32 before softcapping and cross-entropy. This improves subsequent calculations. It cannot restore lost bits.

## Autograd

**Q7. Does a dtype cast break the gradient path?**

Floating-point casts are differentiable operations in PyTorch. Run this with ordinary FP32 defaults and autocast disabled.

```python
import torch

w = torch.randn(128, 128, dtype=torch.float32, requires_grad=True)
x = torch.randn(128, 128, dtype=torch.bfloat16)
w16 = w.to(torch.bfloat16)
y = x @ w16
loss = y.float().sum()
loss.backward()
print(w.dtype, y.dtype, loss.dtype, w.grad.dtype)
# torch.float32 torch.bfloat16 torch.float32 torch.float32
```

The cast's backward operation converts the gradient to the input dtype. FP32 gradient storage preserves subsequent accumulation precision. It cannot recover information lost earlier. The output dtype alone does not tell you the hardware's internal accumulation precision.

**Q8. What does `requires_grad=True` do?**

With gradient recording enabled, PyTorch tracks operations needed to differentiate the result with respect to this tensor. Trainable `nn.Parameter` objects default to True. Integer token IDs cannot require gradients, but the embedding weights they index can. Setting this flag alone never updates a parameter.

`model.eval()` changes behavior in layers such as dropout. Use `torch.no_grad()` or `torch.inference_mode()` to disable recording during inference.

**Q9. Which gradients are calculated and which are retained?**

```python
import torch

x = torch.tensor(3.0, requires_grad=True)
y = 2 * x
z = y ** 2
# Uncomment both before backward to inspect intermediate gradients.
# y.retain_grad()
# z.retain_grad()
z.backward()
print(x.grad)  # tensor(24.)
```

| Tensor | Value | Derivative of z | Default .grad after backward |
|---|---:|---:|---|
| x, leaf | 3 | 24 | tensor(24.) |
| y, intermediate | 6 | 12 | None |
| z, output | 36 | 1 | None |

Backward starts with dz/dz = 1, then computes dz/dy = 2y = 12 and dz/dx = 12 × 2 = 24. Non-leaf gradients are normally transient. Calling `retain_grad()` before backward makes them available afterward.

## Gradient accumulation

**Q10. What happens when we run backward three times?**

```python
import torch

x = torch.tensor(3.0, requires_grad=True)
for _ in range(3):
    (x ** 2).backward()  # builds a fresh graph each iteration
    print(x.grad.item())  # 6, 12, 18
```

Each backward adds to the existing gradient. Reusing the same graph after its saved tensors have been freed is a different case. Nanochat [clears gradients](../../scripts/base_train.py#L546) once per optimizer step.

**Q11. Why divide the loss by the number of microbatches?**

[The training loop](../../scripts/base_train.py#L516) divides each mean loss by K before backward. With four equally weighted microbatches producing gradients 2, 4, 6, 8, the mean is 5 and the sum is 20. Omitting division scales every contribution equally. For plain SGD this quadruples the update. AdamW and clipping can behave differently.

For a token-level mean with unequal numbers of valid targets, weight each microbatch mean by its valid-token count divided by the total valid-token count. Example: means 2 and 6 over 10 and 30 targets give (20 + 180)/40 = 5. An unweighted mean gives 4. This matters when SFT masks padding and user tokens.

**Q12. How many tokens contribute to an optimizer step?**

[Batch arithmetic](../../scripts/base_train.py#L416) for data parallelism uses the number of independent data replicas. Count token positions separately from supervised targets.

| Data replicas | Sequences per replica per microbatch | Sequence length | Accumulation steps | Global positions |
|---:|---:|---:|---:|---:|
| 8 | 8 | 1,024 | 4 | 262,144 |
| 1 | 8 | 1,024 | 32 | 262,144 |

Each replica processes 8,192 positions per microbatch. In the first row, 32,768 is the total **per replica**. Switching to one GPU requires 32 accumulation steps. Saved activations are normally released after each backward, so peak activation memory need not grow eightfold. Wall time per update can approach 8× under ideal scaling. The same effective batch and normalization usually allow the same learning rate. Sharded optimizer memory may change.

## Distributed training

**Q13. When should standard DDP synchronize accumulated gradients?**

For four microbatches, wrap the first three forward **and** backward passes in DDP's `no_sync()`. Use normal DDP behavior for the fourth. This avoids three of four gradient synchronization passes, saving about 75% of that traffic. Local backward still runs four times. Gradient buckets can overlap communication with the final backward pass.

**Q14. What do Reduce, Scatter, Gather and All mean?**

Suppose four ranks hold [1,2,3,4], [5,6,7,8], [9,10,11,12] and [13,14,15,16]. The elementwise sum is [28,32,36,40].

| Collective | Result |
|---|---|
| Reduce (SUM) | One designated rank gets the sum vector. |
| AllReduce (SUM) | Every rank gets the sum vector. Divide by four for the average. |
| Reduce-Scatter (SUM) | Ranks 0–3 receive [28], [32], [36], [40] respectively. |
| All-Gather | Starting from those four pieces, every rank gets [28,32,36,40]. No addition occurs. |
| Gather | One designated rank collects the pieces. |
| Broadcast | One rank sends its existing value to everyone. |

**Q15. Why is there a factor of two in Ring AllReduce?**

The two phases are Reduce-Scatter and All-Gather. Each phase has N−1 rounds. A rank sends S/N bytes per round, where S is the size of its full input tensor. It simultaneously receives another chunk from the opposite neighbor.

```text
sent per rank     = 2 × (N−1)/N × S
received per rank = 2 × (N−1)/N × S
ideal ring time   ≈ 2 × (N−1) × α + bytes sent / B
```

Here α is per-round latency and B is effective one-way bandwidth with simultaneous full-duplex transfer. The factor of two counts **phases**. Counting both sent and received bytes doubles the traffic figure again.

For 1 billion FP32 gradients on eight DDP ranks, each starts with 4 GB. Each chunk is 0.5 GB. Seven rounds per phase send 3.5 GB, totaling 7 GB sent and 7 GB received per rank. At 100 GB/s the bandwidth term is 70 ms. With 10 μs per round the estimate becomes 70.14 ms.

**Q16. Why does strong scaling eventually stall?**

At fixed global batch size the compute work per rank decreases. The ring's bytes sent per rank approach 2S, while the number of rounds grows with N. Less compute is available to hide latency. Stragglers, topology and link contention can add delays. The formula models a simple ring, not every collective implementation.

**Q17. Does a sharded optimizer need to All-Gather gradients immediately?**

No. [Nanochat's distributed optimizer](../../nanochat/optim.py#L230) illustrates another sequence for large parameters. Reduce-Scatter averages gradients, each rank updates its own slice, then All-Gather reconstructs the **updated parameters**. Small AdamW parameters use AllReduce. This differs from the standard DDP example above.

**Q18. Can eight 80 GB GPUs fit a 7B model using plain replicated DDP?**

Under the example assumptions, each parameter needs 2 bytes for BF16 weights, 4 for FP32 gradients, 8 for two FP32 Adam moments and 4 for an extra FP32 master weight. That is 18 bytes per parameter, or **126 GB per GPU** before activations and temporary buffers. Each 80 GB GPU needs a full replica, so this configuration does not fit. This is a hypothetical memory budget, not nanochat's exact storage layout.

## Return to Day 1

- Trace [GPT.forward](../../nanochat/gpt.py#L459) through Block and CausalSelfAttention. Predict the shapes of Q, K, V and logits, then verify them with a small input.
- Implement one causal Transformer block independently. Change a future token and check whether earlier outputs stay unchanged.
- Revisit distributed training in Week 6. Explain which tensor crosses the network before and after a sharded optimizer update.
