#include "dsp/mmap_mgr.h"
#include <HAP_mem.h>
#include "AEEStdDef.h"
#include "remote.h"
#include "hexagon_protos.h"
#include "hexagon_types.h"
#include "htp_ops.h"
#include "AEEStdErr.h"
#include "qurt_memory.h"
#include "HAP_farf.h"
#include "HAP_perf.h"

#include "dsp/ops.h"
#include "dsp/worker_pool.h"

namespace {

struct DwConvTaskState {
  __fp16 *dst;
  const __fp16 *src;
  const __fp16 *weight;
  const __fp16 *bias;
  int batch, ih, iw, oh, ow, c4;
  int kernelY, kernelX, strideY, strideX, padY, padX, dilateY, dilateX, relu, relu6;
  int k3s1;  // use the column-blocked sliding-window kernel; unit space is (b, cb, ox-block)
  int k7s1;  // use the column-blocked L1-window kernel; same unit space as k3s1
  int bx;    // column-block width when k3s1 or k7s1
  worker_synctoken_t sync_ctx;
};

struct DwConvTask {
  DwConvTaskState *state;
  int unit_start;
  int unit_end;
};

void dwconv_worker(void *dptr, int worker_index) {
  (void)worker_index;
  DwConvTask *task = (DwConvTask *)dptr;
  DwConvTaskState *s = task->state;
  if (s->k3s1) {
    hvx_conv_depthwise2d_fp16_k3s1_unit_range(s->dst, s->src, s->weight, s->bias, s->batch, s->ih, s->iw, s->oh,
                                              s->ow, s->c4, s->padY, s->padX, s->relu, s->relu6, s->bx,
                                              task->unit_start, task->unit_end);
  } else if (s->k7s1) {
    hvx_conv_depthwise2d_fp16_k7s1_unit_range(s->dst, s->src, s->weight, s->bias, s->batch, s->ih, s->iw, s->oh,
                                              s->ow, s->c4, s->padY, s->padX, s->relu, s->relu6, s->bx,
                                              task->unit_start, task->unit_end);
  } else {
    hvx_conv_depthwise2d_fp16_unit_range(s->dst, s->src, s->weight, s->bias, s->batch, s->ih, s->iw, s->oh, s->ow,
                                         s->c4, s->kernelY, s->kernelX, s->strideY, s->strideX, s->padY, s->padX,
                                         s->dilateY, s->dilateX, s->relu, s->relu6, task->unit_start, task->unit_end);
  }
  worker_pool_synctoken_jobdone(&s->sync_ctx);
}

}  // namespace

extern "C" {


AEEResult htp_ops_conv_depthwise2d_fp16(uint8_t* output, uint8_t* input, uint8_t* weight, uint8_t* bias, int32_t batch, int32_t ih, int32_t iw, int32_t oh,
                                       int32_t ow, int32_t c4, int32_t kernelY, int32_t kernelX, int32_t strideY,
                                       int32_t strideX, int32_t padY, int32_t padX, int32_t dilateY, int32_t dilateX,
                                       int32_t relu, int32_t relu6) {
  __fp16 *outPtr = (__fp16 *) output;
  const __fp16 *inPtr = (const __fp16 *) input;
  const __fp16 *wPtr = (const __fp16 *) weight;
  const __fp16 *bPtr = (const __fp16 *) bias;

  const bool k3s1 = kernelY == 3 && kernelX == 3 && strideY == 1 && strideX == 1 && dilateY == 1 && dilateX == 1;
  const bool k7s1 = kernelY == 7 && kernelX == 7 && strideY == 1 && strideX == 1 && dilateY == 1 && dilateX == 1;
  int bx = ow > 0 ? ow : 1;
  int totalUnits = batch * c4 * oh;
  if (k3s1 || k7s1) {
    // Column-block width: enough blocks to feed ~2 waves of workers, capped so the staged window
    // stays well inside L1 -- 3 x (bx+2) x 128B for k3s1, 7 x (bx+6) x 128B for k7s1.
    const int bxMax = k7s1 ? 8 : 32;
    const int perBC = batch * c4 > 0 ? batch * c4 : 1;
    int target = (2 * (int)g_max_num_workers + perBC - 1) / perBC;
    if (target < 1) target = 1;
    bx = (ow + target - 1) / target;
    if (bx > bxMax) bx = bxMax;
    if (bx < 8 && ow >= 8) bx = 8;
    if (bx > ow) bx = ow;
    if (bx < 1) bx = 1;
    totalUnits = batch * c4 * ((ow + bx - 1) / bx);
  }
  // Parallelize only when the vector work dwarfs the per-job dispatch cost (~25us).
  const int64_t work = (int64_t)batch * c4 * oh * ow * kernelY * kernelX;
  const bool canParallel = totalUnits >= 2 && g_max_num_workers > 1 && work >= 8192;
  if (!canParallel) {
    if (batch <= 0 || ih <= 0 || iw <= 0 || oh <= 0 || ow <= 0 || c4 <= 0) {
      return -1;
    }
    if (k3s1) {
      hvx_conv_depthwise2d_fp16_k3s1_unit_range(outPtr, inPtr, wPtr, bPtr, batch, ih, iw, oh, ow, c4, padY, padX,
                                                relu, relu6, bx, 0, totalUnits);
      return 0;
    }
    if (k7s1) {
      hvx_conv_depthwise2d_fp16_k7s1_unit_range(outPtr, inPtr, wPtr, bPtr, batch, ih, iw, oh, ow, c4, padY, padX,
                                                relu, relu6, bx, 0, totalUnits);
      return 0;
    }
    return hvx_conv_depthwise2d_fp16(outPtr, inPtr, wPtr, bPtr, batch, ih, iw, oh, ow, c4, kernelY, kernelX, strideY,
                                     strideX, padY, padX, dilateY, dilateX, relu, relu6);
  }

  DwConvTaskState state = {};
  state.k3s1 = k3s1 ? 1 : 0;
  state.k7s1 = k7s1 ? 1 : 0;
  state.bx = bx;
  state.dst = outPtr;
  state.src = inPtr;
  state.weight = wPtr;
  state.bias = bPtr;
  state.batch = batch;
  state.ih = ih;
  state.iw = iw;
  state.oh = oh;
  state.ow = ow;
  state.c4 = c4;
  state.kernelY = kernelY;
  state.kernelX = kernelX;
  state.strideY = strideY;
  state.strideX = strideX;
  state.padY = padY;
  state.padX = padX;
  state.dilateY = dilateY;
  state.dilateX = dilateX;
  state.relu = relu;
  state.relu6 = relu6;

  int taskCount = (int)g_max_num_workers;
  if (taskCount > totalUnits) {
    taskCount = totalUnits;
  }
  DwConvTask *tasks = WORKER_POOL_STACK_ALLOC(DwConvTask, taskCount);
  worker_pool_job_t job;
  job.fptr = dwconv_worker;
  worker_pool_synctoken_init(&state.sync_ctx, taskCount);
  for (int i = 0; i < taskCount; ++i) {
    tasks[i].state = &state;
    tasks[i].unit_start = (int)((int64_t)i * totalUnits / taskCount);
    tasks[i].unit_end = (int)((int64_t)(i + 1) * totalUnits / taskCount);
    job.dptr = tasks + i;
    worker_pool_submit(NULL, job);
  }
  worker_pool_synctoken_wait(&state.sync_ctx);
  return 0;
}

}  // extern "C"
