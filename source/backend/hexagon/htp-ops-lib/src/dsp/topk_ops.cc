#include <AEEStdDef.h>
#include <AEEStdErr.h>
#include <stddef.h>
#include <stdint.h>
#include <hexagon_protos.h>
#include <hexagon_types.h>

#include "dsp/hvx_utils.h"
#include "dsp/vtcm_mgr.h"
#include <stdlib.h>

extern "C" {

static inline uint16_t htp_ops_topk_fp16_max_bits(const __fp16* src, int32_t size) {
  const int vec_len = 128 / (int)sizeof(__fp16);
  const int vec_end = size & -vec_len;
  const __fp16* ptr = src;
  int i = 0;

  __fp16 best_scalar = src[0];
  HVX_Vector best_v = Q6_Vh_vsplat_R(((const uint16_t*)src)[0]);
  for (; i < vec_end; i += vec_len) {
    HVX_Vector v = vmemu((const HVX_Vector*)ptr);
    best_v = Q6_Vhf_vmax_VhfVhf(best_v, v);
    ptr += vec_len;
  }

  best_v = Q6_Vhf_vmax_VhfVhf(best_v, Q6_V_vror_VR(best_v, 64));
  best_v = Q6_Vhf_vmax_VhfVhf(best_v, Q6_V_vror_VR(best_v, 32));
  best_v = Q6_Vhf_vmax_VhfVhf(best_v, Q6_V_vror_VR(best_v, 16));
  best_v = Q6_Vhf_vmax_VhfVhf(best_v, Q6_V_vror_VR(best_v, 8));
  best_v = Q6_Vhf_vmax_VhfVhf(best_v, Q6_V_vror_VR(best_v, 4));
  best_v = Q6_Vhf_vmax_VhfVhf(best_v, Q6_V_vror_VR(best_v, 2));

  __attribute__((aligned(128))) uint16_t tmp[vec_len];
  vmemu((HVX_Vector*)tmp) = best_v;
  uint16_t best_bits = tmp[0];
  best_scalar = *(__fp16*)&best_bits;

  for (; i < size; ++i) {
    const __fp16 value = src[i];
    if (value > best_scalar) {
      best_scalar = value;
      best_bits = ((const uint16_t*)src)[i];
    }
  }
  return best_bits;
}

// Order-preserving fp16 bit key: monotonic uint16 so integer compares rank values correctly,
// treating -0.0 equal to +0.0 (preserving smallest-index tie-breaking) and ranking NaN below -inf.
static inline uint16_t htp_topk_ord(uint16_t b) {
  if ((b & 0x7fffu) > 0x7c00u) {
    return 0u;
  }
  if (b == 0x8000u) {
    return 0x8000u;
  }
  return (b & 0x8000u) ? (uint16_t)~b : (uint16_t)(b | 0x8000u);
}

typedef struct {
  uint16_t bits;  // original fp16 bits
  uint16_t ord;   // sortable key
  int32_t index;
} TopKEntry;

static inline void htp_topk_sift_down_from(TopKEntry* heap, int32_t size, int32_t start) {
  int32_t i = start;
  for (;;) {
    int32_t l = 2 * i + 1;
    if (l >= size) {
      return;
    }
    int32_t smallest = l;
    if (l + 1 < size) {
      const TopKEntry* a = &heap[l];
      const TopKEntry* b = &heap[l + 1];
      if (b->ord < a->ord || (b->ord == a->ord && b->index > a->index)) {
        smallest = l + 1;
      }
    }
    // Stop when child >= parent in (ord asc, index desc) order: on equal values the LARGER index
    // is the eviction candidate and must stay below the root.
    if (heap[smallest].ord > heap[i].ord ||
        (heap[smallest].ord == heap[i].ord && heap[smallest].index <= heap[i].index)) {
      return;
    }
    TopKEntry t = heap[smallest];
    heap[smallest] = heap[i];
    heap[i] = t;
    i = smallest;
  }
}

// General largest-k TopK over the last axis, fp16 values / int32 indices. Output sorted by
// (value desc, index asc), matching the CPU reference up to equal-value tie order.
// Rows are staged into VTCM with 128B vector loads first: scalar reads of rpcmem are pathologically
// slow, VTCM-resident scalars are not.
AEEResult htp_ops_topkv2_fp16(uint8_t* values, uint8_t* indices, uint8_t* input, int32_t rowSize, int32_t rows,
                              int32_t k) {
  if (values == nullptr || indices == nullptr || input == nullptr || rowSize <= 0 || rows <= 0 || k <= 0 ||
      k > rowSize) {
    return AEE_EBADPARM;
  }
  TopKEntry* heap = (TopKEntry*)malloc((size_t)k * sizeof(TopKEntry));
  if (heap == nullptr) {
    return AEE_ENOMEMORY;
  }
  uint8_t* vtcm = (uint8_t*)vtcm_manager_get_vtcm_base();
  // Stage each row through VTCM (scalar reads of rpcmem are pathologically slow). Cap the chunk at
  // the real VTCM capacity and 1MB; chunkEl is 0 when no usable VTCM, in which case `step` falls
  // back to the whole row so the chunk loop still terminates and reads straight from the source.
  size_t vtcmCap = (vtcm != nullptr) ? (size_t)vtcm_manager_get_vtcm_size() : 0;
  if (vtcmCap > (size_t)(1024 * 1024)) {
    vtcmCap = (size_t)(1024 * 1024);
  }
  const size_t chunkEl = vtcmCap / sizeof(__fp16);
  const int32_t step = (chunkEl > 0) ? (int32_t)chunkEl : rowSize;
  const __fp16* src = (const __fp16*)input;
  uint16_t* valueOut = (uint16_t*)values;
  int32_t* indexOut = (int32_t*)indices;
  for (int32_t r = 0; r < rows; ++r) {
    const __fp16* row = src + (size_t)r * rowSize;
    int32_t heapSize = 0;
    for (int32_t base = 0; base < rowSize; base += step) {
      const int32_t n = (rowSize - base < step) ? (rowSize - base) : step;
      const uint16_t* data;
      if (chunkEl > 0) {
        const uint8_t* sp = (const uint8_t*)(row + base);
        uint8_t* dp = vtcm;
        const int32_t nbytes = n * 2;
        int32_t off = 0;
        for (; off + 128 <= nbytes; off += 128) {
          vmemu((HVX_Vector*)(dp + off)) = vmemu((const HVX_Vector*)(sp + off));
        }
        for (; off < nbytes; ++off) {
          dp[off] = sp[off];
        }
        data = (const uint16_t*)vtcm;
      } else {
        data = (const uint16_t*)(row + base);
      }
      for (int32_t i = 0; i < n; ++i) {
        const uint16_t bits = data[i];
        const uint16_t ord = htp_topk_ord(bits);
        const int32_t idx = base + i;
        if (heapSize < k) {
          heap[heapSize].bits = bits;
          heap[heapSize].ord = ord;
          heap[heapSize].index = idx;
          ++heapSize;
          if (heapSize == k) {
            // build the min-heap bottom-up once the first k entries are in
            for (int32_t j = k / 2 - 1; j >= 0; --j) {
              htp_topk_sift_down_from(heap, heapSize, j);
            }
          }
        } else if (ord > heap[0].ord || (ord == heap[0].ord && idx < heap[0].index)) {
          heap[0].bits = bits;
          heap[0].ord = ord;
          heap[0].index = idx;
          htp_topk_sift_down_from(heap, k, 0);
        }
      }
    }
    // Sort the k entries by (value desc, index asc): insertion sort, k is small.
    for (int32_t i = 1; i < heapSize; ++i) {
      TopKEntry cur = heap[i];
      int32_t j = i - 1;
      while (j >= 0 && (heap[j].ord < cur.ord || (heap[j].ord == cur.ord && heap[j].index > cur.index))) {
        heap[j + 1] = heap[j];
        --j;
      }
      heap[j + 1] = cur;
    }
    for (int32_t i = 0; i < heapSize; ++i) {
      valueOut[(size_t)r * k + i] = heap[i].bits;
      indexOut[(size_t)r * k + i] = heap[i].index;
    }
  }
  free(heap);
  return AEE_SUCCESS;
}

AEEResult htp_ops_topkv2_k1_fp16(uint8_t* values, uint8_t* indices, uint8_t* input, int32_t rowSize, int32_t rows) {
  if (values == nullptr || indices == nullptr || input == nullptr || rowSize <= 0 || rows <= 0) {
    return -1;
  }
  const __fp16* src = (const __fp16*)input;
  __fp16* valueOut = (__fp16*)values;
  int32_t* indexOut = (int32_t*)indices;
  for (int r = 0; r < rows; ++r) {
    const __fp16* row = src + (size_t)r * rowSize;
    const uint16_t bestBits = htp_ops_topk_fp16_max_bits(row, rowSize);
    const uint16_t* rowBits = (const uint16_t*)row;
    int32_t bestIndex = 0;
    for (int i = 0; i < rowSize; ++i) {
      if (rowBits[i] == bestBits) {
        bestIndex = i;
        break;
      }
    }
    ((uint16_t*)valueOut)[r] = bestBits;
    indexOut[r] = bestIndex;
  }
  return 0;
}

} // extern "C"
