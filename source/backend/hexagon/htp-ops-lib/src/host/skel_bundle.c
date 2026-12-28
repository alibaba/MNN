#ifndef _GNU_SOURCE
#  define _GNU_SOURCE
#endif

#include "host/skel_bundle.h"

#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#ifdef __linux__
#  include <sys/syscall.h>
#endif
#include <unistd.h>
#if defined(__ANDROID__) && defined(MNN_USE_LOGCAT)
#  include <android/log.h>
#  define BUNDLE_LOG(fmt, ...) __android_log_print(ANDROID_LOG_INFO, "MNNHexagon", fmt, ##__VA_ARGS__)
#else
#  define BUNDLE_LOG(fmt, ...) fprintf(stderr, fmt, ##__VA_ARGS__)
#endif

// Compiled-in multi-arch skel bundle (.rodata via .incbin).
// Strong symbols so ELF static linking (libMNN.a) always pulls in the bundle object.
extern const uint8_t  g_mnn_htp_skel_bundle_data[];
extern const uint64_t g_mnn_htp_skel_bundle_size;

#define MHSK_VERSION          2u
#define MHSK_FLAG_BCJ_HEXAGON 1u
#define MHSK_HEADER_SIZE      32u
#define MHSK_ENTRY_SIZE       32u
#define MHSK_MAX_ENTRIES      64u
#define MHSK_MAX_RAW_BYTES    (32u * 1024u * 1024u)
#define MHSK_MAX_DICT_SIZE    (32u * 1024u * 1024u)

typedef struct {
  uint32_t version;
  uint32_t entry_count;
  uint32_t dict_size;
  uint32_t bundle_crc32;
  uint32_t total_size;
  uint32_t lzma_props;
  uint32_t payload_size;
} MhskHeader;

typedef struct {
  uint32_t arch;
  uint32_t flags;
  uint32_t stream_offset;
  uint32_t raw_size;
  uint32_t raw_crc32;
} MhskEntry;

static pthread_mutex_t g_bundle_mutex        = PTHREAD_MUTEX_INITIALIZER;
static int             g_bundle_crc_verified = 0;

static inline uint32_t read_u32_le(const uint8_t *p) {
  return (uint32_t) p[0] | ((uint32_t) p[1] << 8) | ((uint32_t) p[2] << 16) | ((uint32_t) p[3] << 24);
}

static inline void write_u32_le(uint8_t *p, uint32_t v) {
  p[0] = (uint8_t) (v & 0xffu);
  p[1] = (uint8_t) ((v >> 8) & 0xffu);
  p[2] = (uint8_t) ((v >> 16) & 0xffu);
  p[3] = (uint8_t) ((v >> 24) & 0xffu);
}

// Self-contained IEEE 802.3 CRC32 (matches zlib.crc32 bit-for-bit, zero external libz dependency).
static uint32_t crc32_update(uint32_t crc, const uint8_t *data, size_t len) {
  static const uint32_t kNibbleTable[16] = {
    0x00000000u, 0x1db71064u, 0x3b6e20c8u, 0x26d930acu, 0x76dc4190u, 0x6b6b51f4u, 0x4db26158u, 0x5005713cu,
    0xedb88320u, 0xf00f9344u, 0xd6d6a3e8u, 0xcb61b38cu, 0x9b64c2b0u, 0x86d3d2d4u, 0xa00ae278u, 0xbdbdf21cu,
  };
  crc = ~crc;
  for (size_t i = 0; i < len; ++i) {
    crc ^= data[i];
    crc = (crc >> 4) ^ kNibbleTable[crc & 0x0fu];
    crc = (crc >> 4) ^ kNibbleTable[crc & 0x0fu];
  }
  return ~crc;
}

static int parse_header(const uint8_t *buf, size_t len, MhskHeader *out) {
  if (buf == NULL || len < MHSK_HEADER_SIZE) {
    return -1;
  }
  if (buf[0] != 'M' || buf[1] != 'H' || buf[2] != 'S' || buf[3] != 'K') {
    return -1;
  }
  out->version      = read_u32_le(buf + 4);
  out->entry_count  = read_u32_le(buf + 8);
  out->dict_size    = read_u32_le(buf + 12);
  out->bundle_crc32 = read_u32_le(buf + 16);
  out->total_size   = read_u32_le(buf + 20);
  out->lzma_props   = read_u32_le(buf + 24);
  out->payload_size = read_u32_le(buf + 28);
  if (out->version != MHSK_VERSION || out->entry_count == 0 || out->entry_count > MHSK_MAX_ENTRIES ||
      out->dict_size == 0 || out->dict_size > MHSK_MAX_DICT_SIZE || out->lzma_props >= 225u || out->total_size > len) {
    return -1;
  }
  const uint64_t payload_offset = (uint64_t) MHSK_HEADER_SIZE + (uint64_t) out->entry_count * MHSK_ENTRY_SIZE;
  if (payload_offset + (uint64_t) out->payload_size != out->total_size || out->payload_size < 5u) {
    return -1;
  }
  return 0;
}

static int verify_bundle_crc32_locked(const uint8_t *bundle_data, const MhskHeader *hdr) {
  if (g_bundle_crc_verified) {
    return 0;
  }
  const uint32_t actual = crc32_update(0u, bundle_data + MHSK_HEADER_SIZE, hdr->total_size - MHSK_HEADER_SIZE);
  if (actual != hdr->bundle_crc32) {
    BUNDLE_LOG("[MNN::Hexagon] MHSK bundle CRC32 mismatch: got=0x%08x expected=0x%08x\n", actual, hdr->bundle_crc32);
    return -1;
  }
  g_bundle_crc_verified = 1;
  return 0;
}

static void parse_entry(const uint8_t *p, MhskEntry *e) {
  e->arch          = read_u32_le(p + 0);
  e->flags         = read_u32_le(p + 4);
  e->stream_offset = read_u32_le(p + 8);
  e->raw_size      = read_u32_le(p + 12);
  e->raw_crc32     = read_u32_le(p + 16);
}

static int find_entry(const uint8_t *buf, const MhskHeader *hdr, uint32_t arch, MhskEntry *out) {
  for (uint32_t i = 0; i < hdr->entry_count; ++i) {
    MhskEntry e;
    parse_entry(buf + MHSK_HEADER_SIZE + (size_t) i * MHSK_ENTRY_SIZE, &e);
    if (e.arch == arch) {
      if ((e.flags & ~MHSK_FLAG_BCJ_HEXAGON) != 0 || e.raw_size == 0 ||
          (uint64_t) e.stream_offset + (uint64_t) e.raw_size > MHSK_MAX_RAW_BYTES) {
        return -1;
      }
      *out = e;
      return 0;
    }
  }
  return -1;
}

// ============================================================================
// Self-contained minimal LZMA1 raw stream decoder (stops early at out_size).
// ============================================================================

#define LZMA_NUM_STATES     12u
#define LZMA_NUM_POS_STATES 16u
#define LZMA_PROB_INIT      1024u
#define LZMA_TOP_VALUE      0x01000000u

typedef struct {
  const uint8_t *src;
  size_t         src_len;
  size_t         src_pos;
  uint32_t       range;
  uint32_t       code;
  int            eof_err;
} LzmaRangeDec;

typedef struct {
  uint16_t choice;
  uint16_t choice2;
  uint16_t low[LZMA_NUM_POS_STATES][8];
  uint16_t mid[LZMA_NUM_POS_STATES][8];
  uint16_t high[256];
} LzmaLenDec;

static inline void rc_normalize(LzmaRangeDec *rc) {
  if (rc->range < LZMA_TOP_VALUE) {
    if (rc->src_pos >= rc->src_len) {
      rc->eof_err = 1;
      return;
    }
    rc->range <<= 8;
    rc->code = (rc->code << 8) | rc->src[rc->src_pos++];
  }
}

static inline uint32_t rc_bit(LzmaRangeDec *rc, uint16_t *prob) {
  const uint32_t p     = *prob;
  const uint32_t bound = (rc->range >> 11) * p;
  uint32_t       bit;
  if (rc->code < bound) {
    rc->range = bound;
    *prob     = (uint16_t) (p + ((2048u - p) >> 5));
    bit       = 0;
  } else {
    rc->range -= bound;
    rc->code -= bound;
    *prob = (uint16_t) (p - (p >> 5));
    bit   = 1;
  }
  rc_normalize(rc);
  return bit;
}

static inline uint32_t rc_direct_bits(LzmaRangeDec *rc, uint32_t n) {
  uint32_t res = 0;
  for (uint32_t i = 0; i < n; ++i) {
    rc->range >>= 1;
    rc->code -= rc->range;
    const uint32_t t = 0u - (rc->code >> 31);
    rc->code += rc->range & t;
    res = (res << 1) | (t + 1u);
    rc_normalize(rc);
  }
  return res;
}

static inline uint32_t rc_bittree(LzmaRangeDec *rc, uint16_t *probs, uint32_t num_bits) {
  uint32_t m = 1;
  for (uint32_t i = 0; i < num_bits; ++i) {
    m = (m << 1) | rc_bit(rc, &probs[m]);
  }
  return m - (1u << num_bits);
}

static inline uint32_t rc_rev_bittree(LzmaRangeDec *rc, uint16_t *probs, uint32_t num_bits) {
  uint32_t m   = 1;
  uint32_t sym = 0;
  for (uint32_t i = 0; i < num_bits; ++i) {
    const uint32_t b = rc_bit(rc, &probs[m]);
    m                = (m << 1) | b;
    sym |= (b << i);
  }
  return sym;
}

static void init_probs(uint16_t *p, size_t n) {
  for (size_t i = 0; i < n; ++i) {
    p[i] = LZMA_PROB_INIT;
  }
}

static void len_dec_init(LzmaLenDec *ld) {
  ld->choice  = LZMA_PROB_INIT;
  ld->choice2 = LZMA_PROB_INIT;
  init_probs(&ld->low[0][0], LZMA_NUM_POS_STATES * 8u);
  init_probs(&ld->mid[0][0], LZMA_NUM_POS_STATES * 8u);
  init_probs(ld->high, 256u);
}

static uint32_t len_dec_decode(LzmaLenDec *ld, LzmaRangeDec *rc, uint32_t pos_state) {
  if (!rc_bit(rc, &ld->choice)) {
    return rc_bittree(rc, ld->low[pos_state], 3u);
  }
  if (!rc_bit(rc, &ld->choice2)) {
    return 8u + rc_bittree(rc, ld->mid[pos_state], 3u);
  }
  return 16u + rc_bittree(rc, ld->high, 8u);
}

static int lzma1_decode_prefix(const uint8_t *src, size_t src_len, uint32_t props_byte, uint32_t dict_size,
                               uint8_t *out, size_t out_size) {
  if (src == NULL || out == NULL || src_len < 5u || out_size == 0 || props_byte >= 225u) {
    return -1;
  }
  if (src[0] != 0) {
    return -1;
  }
  const uint32_t lc  = props_byte % 9u;
  const uint32_t rem = props_byte / 9u;
  const uint32_t lp  = rem % 5u;
  const uint32_t pb  = rem / 5u;
  if (lc + lp > 8u || pb > 4u) {
    return -1;
  }

  const size_t num_lit_probs = (size_t) 0x300u << (lc + lp);
  uint16_t    *lit_probs     = (uint16_t *) malloc(num_lit_probs * sizeof(uint16_t));
  if (lit_probs == NULL) {
    return -1;
  }
  init_probs(lit_probs, num_lit_probs);

  uint16_t   is_match[LZMA_NUM_STATES << 4];
  uint16_t   is_rep[LZMA_NUM_STATES];
  uint16_t   is_rep_g0[LZMA_NUM_STATES];
  uint16_t   is_rep_g1[LZMA_NUM_STATES];
  uint16_t   is_rep_g2[LZMA_NUM_STATES];
  uint16_t   is_rep0_long[LZMA_NUM_STATES << 4];
  uint16_t   pos_slot[4][64];
  uint16_t   pos_decoders[115];
  uint16_t   align_probs[16];
  LzmaLenDec match_len_dec;
  LzmaLenDec rep_len_dec;

  init_probs(is_match, sizeof(is_match) / sizeof(is_match[0]));
  init_probs(is_rep, sizeof(is_rep) / sizeof(is_rep[0]));
  init_probs(is_rep_g0, sizeof(is_rep_g0) / sizeof(is_rep_g0[0]));
  init_probs(is_rep_g1, sizeof(is_rep_g1) / sizeof(is_rep_g1[0]));
  init_probs(is_rep_g2, sizeof(is_rep_g2) / sizeof(is_rep_g2[0]));
  init_probs(is_rep0_long, sizeof(is_rep0_long) / sizeof(is_rep0_long[0]));
  init_probs(&pos_slot[0][0], 4u * 64u);
  init_probs(pos_decoders, sizeof(pos_decoders) / sizeof(pos_decoders[0]));
  init_probs(align_probs, sizeof(align_probs) / sizeof(align_probs[0]));
  len_dec_init(&match_len_dec);
  len_dec_init(&rep_len_dec);

  LzmaRangeDec rc;
  rc.src     = src;
  rc.src_len = src_len;
  rc.src_pos = 5u;
  rc.range   = 0xFFFFFFFFu;
  rc.code    = ((uint32_t) src[1] << 24) | ((uint32_t) src[2] << 16) | ((uint32_t) src[3] << 8) | (uint32_t) src[4];
  rc.eof_err = 0;

  const uint32_t pb_mask = (1u << pb) - 1u;
  const uint32_t lp_mask = (1u << lp) - 1u;
  uint32_t       state   = 0;
  uint32_t       rep0    = 0;
  uint32_t       rep1    = 0;
  uint32_t       rep2    = 0;
  uint32_t       rep3    = 0;
  size_t         out_pos = 0;

  while (out_pos < out_size) {
    if (rc.eof_err) {
      free(lit_probs);
      return -1;
    }
    const uint32_t pos_state = (uint32_t) out_pos & pb_mask;
    if (!rc_bit(&rc, &is_match[(state << 4) + pos_state])) {
      const uint32_t prev_byte = out_pos == 0 ? 0u : (uint32_t) out[out_pos - 1];
      const uint32_t lit_state = (((uint32_t) out_pos & lp_mask) << lc) + (prev_byte >> (8u - lc));
      uint16_t      *probs     = &lit_probs[(size_t) lit_state * 0x300u];
      uint32_t       sym       = 1u;
      if (state >= 7u) {
        if ((size_t) rep0 + 1u > out_pos) {
          free(lit_probs);
          return -1;
        }
        uint32_t match_byte = out[out_pos - ((size_t) rep0 + 1u)];
        do {
          const uint32_t match_bit = (match_byte >> 7) & 1u;
          match_byte <<= 1;
          const uint32_t bit = rc_bit(&rc, &probs[((1u + match_bit) << 8) + sym]);
          sym                = (sym << 1) | bit;
          if (match_bit != bit) {
            break;
          }
        } while (sym < 0x100u);
      }
      while (sym < 0x100u) {
        sym = (sym << 1) | rc_bit(&rc, &probs[sym]);
      }
      out[out_pos++] = (uint8_t) sym;
      state          = state < 4u ? 0u : (state < 10u ? state - 3u : state - 6u);
      continue;
    }

    uint32_t len = 0;
    if (rc_bit(&rc, &is_rep[state])) {
      if (!rc_bit(&rc, &is_rep_g0[state])) {
        if (!rc_bit(&rc, &is_rep0_long[(state << 4) + pos_state])) {
          if ((size_t) rep0 + 1u > out_pos) {
            free(lit_probs);
            return -1;
          }
          out[out_pos] = out[out_pos - ((size_t) rep0 + 1u)];
          ++out_pos;
          state = state < 7u ? 9u : 11u;
          continue;
        }
      } else {
        uint32_t dist;
        if (!rc_bit(&rc, &is_rep_g1[state])) {
          dist = rep1;
        } else {
          if (!rc_bit(&rc, &is_rep_g2[state])) {
            dist = rep2;
          } else {
            dist = rep3;
            rep3 = rep2;
          }
          rep2 = rep1;
        }
        rep1 = rep0;
        rep0 = dist;
      }
      len   = len_dec_decode(&rep_len_dec, &rc, pos_state);
      state = state < 7u ? 8u : 11u;
    } else {
      rep3        = rep2;
      rep2        = rep1;
      rep1        = rep0;
      len         = len_dec_decode(&match_len_dec, &rc, pos_state);
      state       = state < 7u ? 7u : 10u;
      uint32_t ps = rc_bittree(&rc, pos_slot[len < 4u ? len : 3u], 6u);
      if (ps < 4u) {
        rep0 = ps;
      } else {
        const uint32_t num_direct = (ps >> 1) - 1u;
        uint32_t       dist       = (2u | (ps & 1u)) << num_direct;
        if (ps < 14u) {
          dist += rc_rev_bittree(&rc, &pos_decoders[dist - ps], num_direct);
        } else {
          dist += rc_direct_bits(&rc, num_direct - 4u) << 4;
          dist += rc_rev_bittree(&rc, align_probs, 4u);
        }
        rep0 = dist;
      }
      if (rep0 == 0xFFFFFFFFu) {
        break;
      }
    }

    const size_t dist1 = (size_t) rep0 + 1u;
    if (dist1 > out_pos || dist1 > (size_t) dict_size) {
      free(lit_probs);
      return -1;
    }
    uint32_t copy_len = len + 2u;
    if ((size_t) copy_len > out_size - out_pos) {
      copy_len = (uint32_t) (out_size - out_pos);
    }
    for (uint32_t i = 0; i < copy_len; ++i) {
      out[out_pos] = out[out_pos - dist1];
      ++out_pos;
    }
  }

  free(lit_probs);
  return (out_pos == out_size && !rc.eof_err) ? 0 : -1;
}

static void bcj_hexagon_decode(uint8_t *buf, size_t len) {
  const size_t n_words = len / 4u;
  uint32_t     pkt_idx = 0;
  for (size_t idx = 0; idx < n_words; ++idx) {
    uint8_t *p = buf + idx * 4u;
    uint32_t w = read_u32_le(p);
    if ((w >> 25) == 0x2du && (w & 1u) == 0u) {
      uint32_t imm = (((w >> 16) & 0x1ffu) << 13) | ((w >> 1) & 0x1fffu);
      imm          = (imm - pkt_idx) & 0x3fffffu;
      w            = (w & 0xfe00c001u) | (((imm >> 13) & 0x1ffu) << 16) | ((imm & 0x1fffu) << 1);
      write_u32_le(p, w);
    } else if (idx > 0 && (w >> 16) == 0x6a49u && ((w >> 13) & 1u) == 0u && ((w >> 5) & 3u) == 0u) {
      uint32_t       prev    = read_u32_le(p - 4u);
      const uint32_t prev_pp = (prev >> 14) & 3u;
      if ((prev >> 28) == 0u && (prev_pp == 1u || prev_pp == 2u)) {
        const uint32_t hi26  = (((prev >> 16) & 0xfffu) << 14) | (prev & 0x3fffu);
        const uint32_t lo6   = (w >> 7) & 0x3fu;
        uint32_t       imm32 = ((hi26 << 6) | lo6) - (pkt_idx * 4u);
        const uint32_t hi_n  = imm32 >> 6;
        const uint32_t lo_n  = imm32 & 0x3fu;
        prev                 = (prev & 0xf000c000u) | (((hi_n >> 14) & 0xfffu) << 16) | (hi_n & 0x3fffu);
        w                    = (w & 0xffffe07fu) | (lo_n << 7);
        write_u32_le(p - 4u, prev);
        write_u32_le(p, w);
      }
    }
    const uint32_t pp = (w >> 14) & 3u;
    if (pp == 3u || pp == 0u) {
      pkt_idx = (uint32_t) (idx + 1u);
    }
  }
}

static uint8_t *decode_arch_elf(const uint8_t *bundle, const MhskHeader *hdr, const MhskEntry *target) {
  const size_t payload_offset = MHSK_HEADER_SIZE + (size_t) hdr->entry_count * MHSK_ENTRY_SIZE;
  const size_t needed_len     = (size_t) target->stream_offset + (size_t) target->raw_size;
  if (needed_len == 0 || needed_len > MHSK_MAX_RAW_BYTES) {
    return NULL;
  }
  uint8_t *stream_buf = (uint8_t *) malloc(needed_len);
  if (stream_buf == NULL) {
    return NULL;
  }
  if (lzma1_decode_prefix(bundle + payload_offset, hdr->payload_size, hdr->lzma_props, hdr->dict_size, stream_buf,
                          needed_len) != 0) {
    free(stream_buf);
    return NULL;
  }
  uint8_t *elf_ptr = stream_buf + target->stream_offset;
  if ((target->flags & MHSK_FLAG_BCJ_HEXAGON) != 0u) {
    bcj_hexagon_decode(elf_ptr, target->raw_size);
  }
  const uint32_t got_crc = crc32_update(0u, elf_ptr, target->raw_size);
  if (got_crc != target->raw_crc32) {
    BUNDLE_LOG("[MNN::Hexagon] skel bundle CRC mismatch for V%02X: got=0x%08x expected=0x%08x\n", target->arch, got_crc,
               target->raw_crc32);
    free(stream_buf);
    return NULL;
  }
  if (target->stream_offset == 0) {
    return stream_buf;
  }
  uint8_t *out = (uint8_t *) malloc(target->raw_size);
  if (out == NULL) {
    free(stream_buf);
    return NULL;
  }
  memcpy(out, elf_ptr, target->raw_size);
  free(stream_buf);
  return out;
}

#if defined(__linux__) && defined(__NR_memfd_create)
static int path_list_contains(const char *path_list, const char *needle) {
  if (path_list == NULL || path_list[0] == '\0' || needle == NULL) {
    return 0;
  }
  const size_t nlen = strlen(needle);
  const char  *p    = path_list;
  while (*p != '\0') {
    // Qualcomm FastRPC (apps_std_fopen_with_env) splits ADSP_LIBRARY_PATH / DSP_LIBRARY_PATH on ';' only.
    while (*p == ';') {
      ++p;
    }
    if (*p == '\0') {
      break;
    }
    const char *start = p;
    while (*p != '\0' && *p != ';') {
      ++p;
    }
    size_t len = (size_t) (p - start);
    while (len > 1 && start[len - 1] == '/') {
      --len;
    }
    if (len == nlen && memcmp(start, needle, nlen) == 0) {
      return 1;
    }
  }
  return 0;
}

static int adsp_path_has_proc_self_fd(void) {
  return path_list_contains(getenv("ADSP_LIBRARY_PATH"), "/proc/self/fd") ||
         path_list_contains(getenv("DSP_LIBRARY_PATH"), "/proc/self/fd");
}
#endif

static int find_writable_dir_in_list(const char *path_list, char *out, size_t out_sz) {
  if (path_list == NULL || path_list[0] == '\0') {
    return -1;
  }
  const char *p = path_list;
  while (*p != '\0') {
    // Qualcomm FastRPC (apps_std_fopen_with_env) splits ADSP_LIBRARY_PATH / DSP_LIBRARY_PATH on ';' only.
    while (*p == ';') {
      ++p;
    }
    if (*p == '\0') {
      break;
    }
    const char *start = p;
    while (*p != '\0' && *p != ';') {
      ++p;
    }
    size_t len = (size_t) (p - start);
    while (len > 1 && start[len - 1] == '/') {
      --len;
    }
    if (len == 0 || len >= PATH_MAX) {
      continue;
    }
    char cand[PATH_MAX];
    memcpy(cand, start, len);
    cand[len] = '\0';
    // Skip virtual procfs paths such as /proc/self/fd.
    if (strcmp(cand, "/proc") == 0 || strncmp(cand, "/proc/", 6) == 0) {
      continue;
    }
    struct stat st;
    if (stat(cand, &st) == 0 && S_ISDIR(st.st_mode) && access(cand, W_OK | X_OK) == 0) {
      if (len + 1 <= out_sz) {
        memcpy(out, cand, len + 1);
        return 0;
      }
    }
  }
  return -1;
}

static int pick_configured_writable_adsp_dir(char *out, size_t out_sz) {
  if (find_writable_dir_in_list(getenv("ADSP_LIBRARY_PATH"), out, out_sz) == 0) {
    return 0;
  }
  if (find_writable_dir_in_list(getenv("DSP_LIBRARY_PATH"), out, out_sz) == 0) {
    return 0;
  }
  return -1;
}

static int verify_regular_file_crc32(const char *path, size_t expected_size, uint32_t expected_crc32) {
  int flags = O_RDONLY | O_CLOEXEC;
#ifdef O_NOFOLLOW
  flags |= O_NOFOLLOW;
#endif
  int fd = open(path, flags);
  if (fd < 0) {
    return -1;
  }
  struct stat st;
  if (fstat(fd, &st) != 0 || !S_ISREG(st.st_mode) || (uint64_t) st.st_size != expected_size) {
    close(fd);
    return -1;
  }
  uint8_t  buf[4096];
  uint32_t crc   = 0u;
  size_t   total = 0;
  for (;;) {
    const ssize_t n = read(fd, buf, sizeof(buf));
    if (n < 0) {
      if (errno == EINTR) {
        continue;
      }
      close(fd);
      return -1;
    }
    if (n == 0) {
      break;
    }
    crc = crc32_update(crc, buf, (size_t) n);
    total += (size_t) n;
    if (total > expected_size) {
      close(fd);
      return -1;
    }
  }
  close(fd);
  if (total != expected_size || crc != expected_crc32) {
    return -1;
  }
  return 0;
}

static int atomic_write_file(const char *final_path, const uint8_t *data, size_t len) {
  char tmp_path[PATH_MAX];
  int  fd    = -1;
  int  flags = O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC;
#ifdef O_NOFOLLOW
  flags |= O_NOFOLLOW;
#endif
  for (unsigned attempt = 0; attempt < 16; ++attempt) {
    int n = snprintf(tmp_path, sizeof(tmp_path), "%s.tmp.%ld.%lu.%u", final_path, (long) getpid(),
                     (unsigned long) pthread_self(), attempt);
    if (n <= 0 || (size_t) n >= sizeof(tmp_path)) {
      return -1;
    }
    fd = open(tmp_path, flags, 0600);
    if (fd >= 0) {
      break;
    }
    if (errno != EEXIST) {
      return -1;
    }
  }
  if (fd < 0) {
    return -1;
  }

  size_t off = 0;
  while (off < len) {
    const ssize_t w = write(fd, data + off, len - off);
    if (w < 0) {
      if (errno == EINTR) {
        continue;
      }
      close(fd);
      unlink(tmp_path);
      return -1;
    }
    if (w == 0) {
      close(fd);
      unlink(tmp_path);
      return -1;
    }
    off += (size_t) w;
  }
  const int ok = (fchmod(fd, 0600) == 0 && fsync(fd) == 0);
  if (close(fd) != 0 || !ok) {
    unlink(tmp_path);
    return -1;
  }
  if (rename(tmp_path, final_path) != 0) {
    unlink(tmp_path);
    return -1;
  }
  return 0;
}

int htp_skel_bundle_prepare_memfd(uint32_t arch) {
#if defined(__linux__) && defined(__NR_memfd_create)
  if (arch == 0 || !adsp_path_has_proc_self_fd()) {
    return -1;
  }
  pthread_mutex_lock(&g_bundle_mutex);

  if (g_mnn_htp_skel_bundle_size < MHSK_HEADER_SIZE) {
    pthread_mutex_unlock(&g_bundle_mutex);
    return -1;
  }
  const uint8_t *bundle_data = g_mnn_htp_skel_bundle_data;
  const size_t   bundle_len  = (size_t) g_mnn_htp_skel_bundle_size;

  MhskHeader hdr;
  if (parse_header(bundle_data, bundle_len, &hdr) != 0 || verify_bundle_crc32_locked(bundle_data, &hdr) != 0) {
    BUNDLE_LOG("[MNN::Hexagon] invalid MHSK skel bundle header\n");
    pthread_mutex_unlock(&g_bundle_mutex);
    return -1;
  }

  MhskEntry target;
  if (find_entry(bundle_data, &hdr, arch, &target) != 0) {
    pthread_mutex_unlock(&g_bundle_mutex);
    return -1;
  }

  uint8_t *elf = decode_arch_elf(bundle_data, &hdr, &target);
  if (elf == NULL) {
    BUNDLE_LOG("[MNN::Hexagon] failed to decode V%02X from skel bundle\n", arch);
    pthread_mutex_unlock(&g_bundle_mutex);
    return -1;
  }

  char name[64];
  snprintf(name, sizeof(name), "libMNN_htpops_skelV%02X.so", arch);
  // MFD_CLOEXEC == 1u; avoid <linux/memfd.h> header dependency on older NDK API levels.
  int mfd = (int) syscall(__NR_memfd_create, name, 1u);
  if (mfd < 0) {
    free(elf);
    pthread_mutex_unlock(&g_bundle_mutex);
    return -1;
  }

  size_t off = 0;
  while (off < (size_t) target.raw_size) {
    ssize_t w = write(mfd, elf + off, (size_t) target.raw_size - off);
    if (w < 0) {
      if (errno == EINTR) {
        continue;
      }
      close(mfd);
      free(elf);
      pthread_mutex_unlock(&g_bundle_mutex);
      return -1;
    }
    if (w == 0) {
      close(mfd);
      free(elf);
      pthread_mutex_unlock(&g_bundle_mutex);
      return -1;
    }
    off += (size_t) w;
  }
  free(elf);

  if (lseek(mfd, 0, SEEK_SET) != 0) {
    close(mfd);
    pthread_mutex_unlock(&g_bundle_mutex);
    return -1;
  }

  BUNDLE_LOG("[MNN::Hexagon] skel bundle decoded V%02X (%u B) into memfd=%d\n", arch, target.raw_size, mfd);
  pthread_mutex_unlock(&g_bundle_mutex);
  return mfd;
#else
  (void) arch;
  return -1;
#endif
}

int htp_skel_bundle_prepare_ex(uint32_t arch, const char *skel_name, int force_extract) {
  if (arch == 0 || skel_name == NULL || skel_name[0] == '\0' || strchr(skel_name, '/') != NULL ||
      strstr(skel_name, "..") != NULL) {
    return 0;
  }
  pthread_mutex_lock(&g_bundle_mutex);

  if (g_mnn_htp_skel_bundle_size < MHSK_HEADER_SIZE) {
    pthread_mutex_unlock(&g_bundle_mutex);
    return 0;
  }
  const uint8_t *bundle_data = g_mnn_htp_skel_bundle_data;
  const size_t   bundle_len  = (size_t) g_mnn_htp_skel_bundle_size;

  MhskHeader hdr;
  if (parse_header(bundle_data, bundle_len, &hdr) != 0 || verify_bundle_crc32_locked(bundle_data, &hdr) != 0) {
    BUNDLE_LOG("[MNN::Hexagon] invalid MHSK skel bundle header\n");
    pthread_mutex_unlock(&g_bundle_mutex);
    return -1;
  }

  MhskEntry target;
  if (find_entry(bundle_data, &hdr, arch, &target) != 0) {
    BUNDLE_LOG("[MNN::Hexagon] skel bundle has no entry for V%02X\n", arch);
    pthread_mutex_unlock(&g_bundle_mutex);
    return 0;
  }

  char target_dir[PATH_MAX];
  if (pick_configured_writable_adsp_dir(target_dir, sizeof(target_dir)) != 0) {
    BUNDLE_LOG(
      "[MNN::Hexagon] ADSP_LIBRARY_PATH/DSP_LIBRARY_PATH has neither /proc/self/fd nor a writable directory; "
      "configure ADSP_LIBRARY_PATH before initializing Hexagon\n");
    pthread_mutex_unlock(&g_bundle_mutex);
    return 0;
  }

  char final_path[PATH_MAX];
  int  fn = snprintf(final_path, sizeof(final_path), "%s/%s", target_dir, skel_name);
  if (fn <= 0 || (size_t) fn >= sizeof(final_path)) {
    pthread_mutex_unlock(&g_bundle_mutex);
    return -1;
  }

  // Fast path: already extracted atomically and CRC32-verified for this exact bundle entry.
  if (!force_extract && verify_regular_file_crc32(final_path, target.raw_size, target.raw_crc32) == 0) {
    BUNDLE_LOG("[MNN::Hexagon] skel bundle cache hit: %s\n", final_path);
    pthread_mutex_unlock(&g_bundle_mutex);
    return 1;
  }

  uint8_t *elf = decode_arch_elf(bundle_data, &hdr, &target);
  if (elf == NULL) {
    BUNDLE_LOG("[MNN::Hexagon] failed to decode V%02X from skel bundle\n", arch);
    pthread_mutex_unlock(&g_bundle_mutex);
    return -1;
  }

  if (atomic_write_file(final_path, elf, target.raw_size) != 0) {
    BUNDLE_LOG("[MNN::Hexagon] failed to write extracted skel: %s (errno=%d)\n", final_path, errno);
    free(elf);
    pthread_mutex_unlock(&g_bundle_mutex);
    return -1;
  }
  free(elf);

  BUNDLE_LOG("[MNN::Hexagon] skel bundle extracted V%02X (%u B) -> %s\n", arch, target.raw_size, final_path);
  pthread_mutex_unlock(&g_bundle_mutex);
  return 2;
}

int htp_skel_bundle_prepare(uint32_t arch, const char *skel_name) {
  return htp_skel_bundle_prepare_ex(arch, skel_name, 0);
}
