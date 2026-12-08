/*
 * Single source of truth for every number the interactive figures use.
 *
 * GPU figures: NVIDIA product pages, read 2026-12-08.
 *   - bandwidth in GB/s, memory in GB, compute in TFLOPS (BF16 tensor, dense).
 *   - For L4, H100 and H200 NVIDIA prints only "with sparsity" figures;
 *     the dense values below are those halved (derived: true).
 *
 * Model figures: Qwen3 model cards and config.json on Hugging Face.
 *   - totalParams: from the model card (0.6B, 8.2B, 32.8B).
 *   - readParams: parameters read for every generated token =
 *     everything except the input embedding table
 *     (non-embedding parameters + the output layer, vocab x hidden size).
 *   - config: copied from each model's config.json
 *     (layers = num_hidden_layers, hidden = hidden_size, ffn = intermediate_size,
 *      heads = num_attention_heads, kvHeads = num_key_value_heads,
 *      headDim = head_dim, vocab = vocab_size, tied = tie_word_embeddings,
 *      maxLen = max_position_embeddings, which vLLM uses as its default max_model_len).
 *
 * Memory (Lesson 0.3):
 *   - memoryGB is the spec-sheet figure. Memory chips come in binary sizes, so
 *     Lesson 0.3 reads it as GiB (24 GB on the A30 = 24 GiB).
 *   - precisions: bytes per weight. "4-bit" includes the scale and offset that
 *     Qwen's AWQ release stores for every group of 128 weights (4.16 bits).
 *     Quantized releases keep the input and output tables in 16-bit.
 *   - kvBytes: the KV cache is stored in BF16 unless told otherwise.
 *
 * Links between GPUs (Lesson 0.4), speeds in GB/s each way:
 *   - NVIDIA quotes both directions added together (A30 page: NVLink bridge
 *     200 GB/s for up to two GPUs, PCIe Gen4 64 GB/s). Each way is half.
 *   - PCIe Gen4 x16 each way: 16 GT/s x 16 lanes x 128/130 / 8 = 31.5 GB/s.
 *   - The network speed is an example, not a measurement of any provider.
 *   - The fixed delay per exchange is NOT known on paper. The widgets let the
 *     reader pick a guess (in the HTML); Phase 5 measures the real ones.
 */
window.LAB_DATA = {
  gpus: [
    { id: "l4",   name: "L4",        memoryGB: 24,  bandwidthGBs: 300,  bf16TFLOPS: 121,   derived: true  },
    { id: "a30",  name: "A30",       memoryGB: 24,  bandwidthGBs: 933,  bf16TFLOPS: 165,   derived: false },
    { id: "a100", name: "A100 80GB", memoryGB: 80,  bandwidthGBs: 2039, bf16TFLOPS: 312,   derived: false },
    { id: "h100", name: "H100 SXM",  memoryGB: 80,  bandwidthGBs: 3350, bf16TFLOPS: 989.5, derived: true  },
    { id: "h200", name: "H200",      memoryGB: 141, bandwidthGBs: 4800, bf16TFLOPS: 989.5, derived: true  }
  ],
  models: [
    { id: "qwen3-0.6b", name: "Qwen3-0.6B", totalParams: 0.6e9,  readParams: 0.596e9,
      config: { layers: 28, hidden: 1024, ffn: 3072,  heads: 16, kvHeads: 8, headDim: 128, vocab: 151936, tied: true,  maxLen: 40960 } },
    { id: "qwen3-8b",   name: "Qwen3-8B",   totalParams: 8.2e9,  readParams: 7.568e9,
      config: { layers: 36, hidden: 4096, ffn: 12288, heads: 32, kvHeads: 8, headDim: 128, vocab: 151936, tied: false, maxLen: 40960 } },
    { id: "qwen3-32b",  name: "Qwen3-32B",  totalParams: 32.8e9, readParams: 31.984e9,
      config: { layers: 64, hidden: 5120, ffn: 25600, heads: 64, kvHeads: 8, headDim: 128, vocab: 151936, tied: false, maxLen: 40960 } }
  ],
  precisions: [
    { id: "bf16", name: "BF16",  bytes: 2    },
    { id: "fp8",  name: "FP8",   bytes: 1    },
    { id: "int4", name: "4-bit", bytes: 0.52 }
  ],
  links: [
    { id: "nvlink", name: "NVLink bridge (two A30s)", eachWayGBs: 100   },
    { id: "pcie4",  name: "PCIe Gen4 x16",            eachWayGBs: 31.5  },
    { id: "net25",  name: "25 Gbit/s network",        eachWayGBs: 3.125 }
  ],
  bytesPerParam: 2, // BF16
  kvBytes: 2        // KV cache in BF16
};
