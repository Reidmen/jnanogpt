from typing import Final
import jax
import jax.numpy as jnp
import jax.experimental.pallas as pl
import numpy as np
import time


BATCH_SIZE = 16
HEAD_DIM = 64 
NUM_Q_HEADS = 32 
NUM_KV_HEADS = 8
SEQ_LEN = 256 
DTYPE = jnp.float32 # jnp.bfloat16

print(f"Benchmark Attention (GQA) {DTYPE=}")
print(f"Parameters:\n{BATCH_SIZE=} {HEAD_DIM=} {NUM_Q_HEADS=} {NUM_KV_HEADS=}")

def flash_attention_kernel(
    q_ref, # (num_groups, BLOCK_M, head_dim) 
    k_ref, # (kv_seq_len, head_dim)
    v_ref, # (kv_seq_len, head_dim)
    o_ref # (num_groups, BLOCK_M)
):
  _, num_groups, _, BLOCK_M, head_dim = q_ref.shape
  _, _, kv_seq_len, _,  = k_ref.shape

  BLOCK_N: Final = 128 # hardware specific
  acc = jnp.zeros((num_groups, BLOCK_M, head_dim), dtype=jnp.float32)
  max_logit = jnp.full((num_groups, BLOCK_M), -jnp.inf, dtype=jnp.float32)
  l_sum = jnp.zeros((num_groups, BLOCK_M), dtype=jnp.float32)
  q = q_ref[...].squeeze(axis=(0, 2))
  q = q * (1.0 / jnp.sqrt(head_dim))

  # Perform computation in BLOCK_N chunks of kv_seq_len
  def body(j, carry):
    acc, max_logit, l_sum = carry
    k_block = jax.lax.dynamic_slice_in_dim(k_ref[...], j, BLOCK_N, axis=2)[...].squeeze(axis=(0, 1))
    v_block = jax.lax.dynamic_slice_in_dim(v_ref[...], j, BLOCK_N, axis=2)[...].squeeze(axis=(0, 1))
    # 1. Compute scores for current block
    scores = jnp.einsum("gmd,nd->gmn", q, k_block, preferred_element_type=jnp.float32)
    # 2. Find new running maximum block
    block_max_logit = jnp.max(scores, axis=-1) 
    new_max_logit = jnp.maximum(max_logit, block_max_logit)
    # 3. Compute probs, scaled for stability
    exp_scores = jnp.exp(scores - new_max_logit[..., None])
    # 4. Rescale running sum and accumulator
    l_sum_rescaled = l_sum * jnp.exp(max_logit - new_max_logit)
    acc_rescaled = acc * (jnp.exp(max_logit - new_max_logit))[..., None]
    # 5. Update the running sum and accumulator
    l_sum = l_sum_rescaled  + jnp.sum(exp_scores, axis=-1)
    acc = acc_rescaled + jnp.einsum("gmn,nd->gmd", exp_scores, v_block, preferred_element_type=jnp.float32)
    return acc, new_max_logit, l_sum

  acc, _, l_sum = jax.lax.fori_loop(0, kv_seq_len, body, (acc, max_logit, l_sum))
  # Normalize, reshape and dump to o_ref
  output = acc / (l_sum[..., None] + 1e-6)
  output = output.reshape(1, num_groups, 1, BLOCK_M, head_dim)
  o_ref[...] = output.astype(o_ref.dtype)


@jax.jit
def pallas_flash_attention(q: jax.Array, k: jax.Array, v: jax.Array, interpret: bool = True) -> jax.Array:
  bs, q_heads, seq_len, head_dim = q.shape
  _, kv_heads, kv_seq_len, _ = k.shape # (bs, kv_heads, kv_seq_len, head_dim)
  assert k.shape[-2] == v.shape[-2] # same seq_len KV
  assert q_heads % kv_heads == 0, "Query heads must be divisible of KV heads"
  num_groups = q_heads // kv_heads
  _q = q.reshape((bs, num_groups, kv_heads, seq_len, head_dim))
  BLOCK_M = min(seq_len, 128)
  grid = (bs, kv_heads, pl.cdiv(seq_len, BLOCK_M)) # query seq blocks
  out_shape = jax.ShapeDtypeStruct(_q.shape, q.dtype)
  # ret shape: (bs, num_groups, kv_heads, seq_len, head_dim)
  # acess block (num_groups, BLOCK_M, head_dim)
  _q_spec = pl.BlockSpec((1, num_groups, 1, BLOCK_M, head_dim), lambda bs, h, m: (bs, 0, h, m * BLOCK_M, 0))
  _kv_spec = pl.BlockSpec((1, 1, kv_seq_len, head_dim), lambda bs, h, m: (bs, h, 0, 0))
  ret = pl.pallas_call(
    flash_attention_kernel,
    grid=grid,
    in_specs=[_q_spec,_kv_spec, _kv_spec],
    out_specs=_q_spec,
  out_shape=out_shape,
  interpret=interpret
  )(_q, k, v)

  return ret.reshape((bs, q_heads, seq_len, head_dim))


@jax.jit
def naive_attention(q: jax.Array, k: jax.Array, v: jax.Array) -> jax.Array:
  # q: (bs, q_heads, seq_len, head_dim)
  bs, q_heads, q_seq_len, head_dim = q.shape
  _, kv_heads, kv_seq_len, _ = k.shape
  assert k.shape[1] == v.shape[1]
  assert q.shape[0] == k.shape[0]
  assert q_heads % kv_heads == 0, "kv_heads must divide q_heads"
  num_groups = q_heads // kv_heads
  _q = q.reshape((bs, num_groups, kv_heads, q_seq_len, head_dim))
  scale = head_dim ** (-0.5)
  scores = jnp.einsum("bghsd,bhtd->bghst", _q, k) * scale
  probs = jax.nn.softmax(scores, axis=-1).astype(DTYPE)
  proj_v = jnp.einsum("bghst,bhtd->bghsd", probs, v)
  # ret: (bs, q_heads, seq_len, head_dim)
  return proj_v.reshape((bs, q_heads, q_seq_len, head_dim))

@jax.jit
def canonical_attention(q: jax.Array, k: jax.Array, v: jax.Array) -> jax.Array:
  _q, _k, _v = jnp.swapaxes(q, 1, 2), jnp.swapaxes(k, 1, 2), jnp.swapaxes(v, 1, 2)
  ret = jax.nn.dot_product_attention(_q, _k, _v).astype(DTYPE)
  return ret.swapaxes(1, 2)

def main():
  key = jax.random.PRNGKey(0)
  key_q, key_k, key_v = jax.random.split(key, num=3)
  q, k, v = (
    jax.random.normal(key_q, (BATCH_SIZE, NUM_Q_HEADS, SEQ_LEN, HEAD_DIM), dtype=DTYPE),
    jax.random.normal(key_k, (BATCH_SIZE, NUM_KV_HEADS, SEQ_LEN, HEAD_DIM), dtype=DTYPE),
    jax.random.normal(key_v, (BATCH_SIZE, NUM_KV_HEADS, SEQ_LEN, HEAD_DIM), dtype=DTYPE),
  )

  naive_results = naive_attention(q, k, v).block_until_ready()
  canonical_results = canonical_attention(q, k, v).block_until_ready()
  flash_results = pallas_flash_attention(q, k, v).block_until_ready()

  print(f"Naive vs Canonical {np.allclose(naive_results, canonical_results, atol=0.5, rtol=1e-1)}")
  for result, name in zip([naive_results, canonical_results, flash_results], ["Naive", "Cannonical", "Pallas-Flash"]):
    print(f"[{name}] Frobenius Norm {jnp.linalg.norm(result, ord=None)}")

if __name__ == "__main__":
  main()