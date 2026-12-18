# nanochat study notes

Short answers plus where to look in the code. Started 2026-12-16.

## 1. `screen`

Runs a command in a session that survives SSH disconnects. The speedrun (~1.5h) uses it so a dropped connection doesn't kill training.

- `screen -L -Logfile runs/speedrun.log -S speedrun bash runs/speedrun.sh`: named session, output also logged to a file.
- Detach `Ctrl-a d` · list `screen -ls` · reattach `screen -r speedrun`. `tmux` does the same job.

## 2. `torchrun`

Starts one process per GPU. Every copy runs the same code; only the env vars `RANK`, `LOCAL_RANK` and `WORLD_SIZE` differ. `--standalone` means single machine, no rendezvous setup.

How nanochat uses it:
- `common.py` `get_dist_info` / `compute_init:199`: no env vars → plain single process; otherwise joins an NCCL group.
- `dataloader.py:56-68`: rank r reads row groups r, r+N, r+2N, …
- `optim.py:200-250`: no DDP wrapper; `MuonAdamW` does reduce_scatter → shard update → all_gather itself.
- Only rank 0 logs and saves (`print0`, `master_process`).

Docs: [torchrun](https://pytorch.org/docs/stable/elastic/run.html) · [DDP series](https://pytorch.org/tutorials/beginner/ddp_series_intro.html) · [collectives](https://pytorch.org/tutorials/intermediate/dist_tuto.html)

## 3. Why gradients can be averaged across GPUs

The loss is a mean over examples, and the gradient is linear, so the average of per-shard gradients is exactly the full-batch gradient:

```
∇L = (1/B) Σᵢ ∇ℓᵢ  =  (1/N) Σₖ ∇Lₖ      (N equal shards)
```

- Requires: identical weights on every GPU, per-example loss terms (BatchNorm breaks this; RMSNorm is fine), equal-sized shards. Matches only up to float rounding.
- `optim.py:284,291,316` uses `ReduceOp.AVG`.

## 4. Mini-batch SGD

`θ ← θ − η · g`, where g is the gradient on a random batch of B examples. g is an unbiased but noisy estimate of the full-data gradient; noise ∝ 1/√B.

- Bigger B: less noise and parallelizes well, but with diminishing returns. That's why learning rate scales ∝ √(B/B_ref) (`base_train.py:287-302`).
- `MuonAdamW` follows the same recipe but transforms g first (momentum / Adam scaling / Muon orthogonalization).

## 5. Training samples per document

Every token position is a sample: a row of T+1 tokens gives T next-token targets (`inputs = row[:-1]`, `targets = row[1:]`). A document of N tokens holds at most N−1 targets. A sliding window adds none.

nanochat's dataloader (`dataloader.py:93-189`):
- Short docs are packed into a row, each starting with BOS. There's no cross-document attention mask.
- A doc that doesn't fit is cropped and its tail is **discarded** (~35% of tokens at T=2048). It's a deliberate trade: every token sees its doc from the start.

## 6. Why one forward pass gives T losses

The model outputs logits `(B, T, vocab)`, a next-token distribution at every position (`gpt.py:511`). In training the true next tokens are known (**teacher forcing**), so all T are scored in parallel (`gpt.py:520`). Nothing is generated.

Inference is sequential: append the sampled token, run again, use only `logits[:, -1]` (`gpt.py:527-560`). The KV cache (`engine.py`) avoids recomputing earlier positions.

## 7. Generating past `max_seq_len`

General options: stop, left-truncate, KV eviction (+ attention sinks), summarize, extend context with RoPE scaling and fine-tuning.

nanochat:
- Every layer has a sliding window (L = 2048, S = 512) (`gpt.py:287-315`), so past 2048 tokens the oldest tokens just drop out of view. S = `ceil(L/512)*128` (≈ L/4, rounded up to the FA3 tile size); the "→ 768" comment at `gpt.py:302` is wrong. The d12 speedrun uses `--window-pattern L`, so S is unused there.
- RoPE is precomputed to 10× `sequence_len` (`gpt.py:197`). Beyond that, the assertion at `gpt.py:463` crashes. This is the hard limit.
- The KV cache is sized `prompt + max_tokens` and never evicted (`engine.py:209`). `chat_cli` never trims the conversation.
- Quality guess (untested): relative distances stay in the trained range, but BOS (the attention sink) scrolls out of view.

## 8. `grad_accum_steps = total_batch_size // (tokens_per_gpu * world_size)`

`total_batch_size` is chosen for optimization (from model size, `base_train.py:270-283`). The hardware does `device_batch_size × max_seq_len × world_size` tokens per forward/backward. Repeat forward/backward until you reach the target (`base_train.py:406-410`).

- Tokens per optimizer step stay constant across GPU counts and `--device-batch-size`, so results are the same and only speed changes. That's why lowering batch size on OOM is safe.
- Still exactly one big batch: AVG across GPUs, plus `loss / grad_accum_steps` across micro-steps (`base_train.py:513`).
- The `assert` needs an integer step count, which is why everything is a power of 2.

## Experiments to try (small, CPU)

- `torchrun` + `gloo`, 2–4 ranks: print ranks, `all_reduce`.
- Full-batch gradient vs mean of shard gradients; show that BatchNorm breaks it.
- `loss_reduction='none'` on a 6-token input → 6 losses.
- Tiny `GPT` with `sequence_len=32`: at 100 tokens, output doesn't depend on token 0; at 400 tokens, the rotary assertion fires.
