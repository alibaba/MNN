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

struct Pool2dTaskState {
  __fp16 *dst;
  const __fp16 *src;
  int batch, ih, iw, oh, ow, c4;
  int kernelY, kernelX, strideY, strideX, padY, padX, padType, countType, poolType;
  worker_synctoken_t sync_ctx;
};

struct Pool2dTask {
  Pool2dTaskState *state;
  int unit_start;
  int unit_end;
};

void pool2d_worker(void *dptr, int worker_index) {
  (void)worker_index;
  Pool2dTask *task = (Pool2dTask *)dptr;
  Pool2dTaskState *s = task->state;
  hvx_pool2d_fp16_unit_range(s->dst, s->src, s->batch, s->ih, s->iw, s->oh, s->ow, s->c4, s->kernelY, s->kernelX,
                             s->strideY, s->strideX, s->padY, s->padX, s->padType, s->countType, s->poolType,
                             task->unit_start, task->unit_end);
  worker_pool_synctoken_jobdone(&s->sync_ctx);
}

}  // namespace

extern "C" {


AEEResult htp_ops_pool2d_fp16(uint8_t* output, uint8_t* input,
                              int32_t batch, int32_t ih, int32_t iw, int32_t oh, int32_t ow,
                              int32_t c4, int32_t kernelY, int32_t kernelX, int32_t strideY, int32_t strideX,
                              int32_t padY, int32_t padX, int32_t padType, int32_t countType, int32_t poolType) {
  __fp16 *outPtr = (__fp16 *) output;
  const __fp16 *inPtr = (const __fp16 *) input;

  // Mirror hvx_pool2d_fp16's validation: the parallel path below bypasses it, and canParallel does not
  // imply ih/iw > 0, so a non-positive input extent would silently produce zeros instead of an error.
  if (batch <= 0 || ih <= 0 || iw <= 0 || oh <= 0 || ow <= 0 || c4 <= 0) {
    return -1;
  }
  const int totalUnits = batch * c4 * oh;
  // Parallelize only when the vector-load work dwarfs the per-job dispatch cost (~25us).
  const bool canParallel = totalUnits >= 2 && g_max_num_workers > 1 &&
                           (int64_t)totalUnits * ow * kernelY * kernelX >= 8192;
  if (!canParallel) {
    return hvx_pool2d_fp16(outPtr, inPtr, batch, ih, iw, oh, ow, c4, kernelY, kernelX, strideY, strideX, padY, padX,
                           padType, countType, poolType);
  }

  Pool2dTaskState state = {};
  state.dst = outPtr;
  state.src = inPtr;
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
  state.padType = padType;
  state.countType = countType;
  state.poolType = poolType;

  int taskCount = (int)g_max_num_workers;
  if (taskCount > totalUnits) {
    taskCount = totalUnits;
  }
  Pool2dTask *tasks = WORKER_POOL_STACK_ALLOC(Pool2dTask, taskCount);
  worker_pool_job_t job;
  job.fptr = pool2d_worker;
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
