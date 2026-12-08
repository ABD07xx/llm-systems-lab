/*
 * Single source of truth for every number the interactive figures use.
 *
 * GPU figures: NVIDIA product pages, read 2026-12-08.
 *   - bandwidth in GB/s, memory in GB, compute in TFLOPS (BF16 tensor, dense).
 *   - For L4, H100 and H200 NVIDIA prints only "with sparsity" figures;
 *     the dense values below are those halved (derived: true).
 *
 * Model figures: Qwen3 model cards and config.json on Hugging Face.
 *   - totalParams: from the model card (8.2B, 32.8B).
 *   - readParams: parameters read for every generated token =
 *     everything except the input embedding table
 *     (non-embedding parameters + the output layer, vocab 151,936 x hidden size).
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
    { id: "qwen3-8b",  name: "Qwen3-8B",  totalParams: 8.2e9,  readParams: 7.568e9  },
    { id: "qwen3-32b", name: "Qwen3-32B", totalParams: 32.8e9, readParams: 31.984e9 }
  ],
  bytesPerParam: 2 // BF16
};
