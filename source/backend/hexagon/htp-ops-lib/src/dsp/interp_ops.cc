// Nearest-neighbour resize (OpType_Interp resizeType 1) for pack64 fp16 tensors.
// Coordinate mapping mirrors CPUResizeNearestneighborC4: s = clamp(floor(o * scale + offset), 0, in-1).

#include "dsp/hvx_utils.h"
#include <AEEStdDef.h>
#include <AEEStdErr.h>
#include <HAP_farf.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#include "dsp/worker_pool.h"

extern "C" {

typedef struct {
    uint8_t* dst;
    const uint8_t* src;
    const int32_t* xPos;  // outW entries
    const int32_t* yPos;  // outH entries
    int cPack;
    int inH, inW, outH, outW;
    size_t srcBatchBytes, dstBatchBytes, srcPlaneBytes, dstPlaneBytes;
    int u_begin, u_end;  // unit u = ((b * cPack) + p) * outH + oy
    worker_synctoken_t* sync;
} InterpTask;

static inline void htp_ops_interp_unit_range(const InterpTask* task) {
    for (int u = task->u_begin; u < task->u_end; ++u) {
        const int oy = u % task->outH;
        const int bp = u / task->outH;
        const int b = bp / task->cPack;
        const int p = bp - b * task->cPack;
        const uint8_t* srcRow = task->src + (size_t)b * task->srcBatchBytes + (size_t)p * task->srcPlaneBytes +
                                (size_t)task->yPos[oy] * task->inW * 128;
        uint8_t* dstRow =
            task->dst + (size_t)b * task->dstBatchBytes + (size_t)p * task->dstPlaneBytes + (size_t)oy * task->outW * 128;
        const uint8_t* prevSrc = nullptr;
        HVX_Vector v = Q6_V_vzero();
        for (int ox = 0; ox < task->outW; ++ox) {
            const uint8_t* s = srcRow + (size_t)task->xPos[ox] * 128;
            if (s != prevSrc) {
                v = vmem((const HVX_Vector*)s);
                prevSrc = s;
            }
            vmem((HVX_Vector*)(dstRow + (size_t)ox * 128)) = v;
        }
    }
}

static void htp_ops_interp_worker(void* data, int worker_index) {
    (void)worker_index;
    InterpTask* task = (InterpTask*)data;
    htp_ops_interp_unit_range(task);
    worker_pool_synctoken_jobdone(task->sync);
}

AEEResult htp_ops_interp_nearest_fp16(uint8_t* dst, const uint8_t* src, int32_t batch, int32_t cPack, int32_t inH,
                                      int32_t inW, int32_t outH, int32_t outW, float hScale, float hOffset,
                                      float wScale, float wOffset) {
    if (dst == NULL || src == NULL || batch <= 0 || cPack <= 0 || inH <= 0 || inW <= 0 || outH <= 0 || outW <= 0) {
        return AEE_EBADPARM;
    }
    int32_t* xPos = (int32_t*)malloc(((size_t)outW + (size_t)outH) * sizeof(int32_t));
    if (xPos == NULL) {
        return AEE_ENOMEMORY;
    }
    int32_t* yPos = xPos + outW;
    // Truncation matches the CPU kernel's floor+clamp: negatives clamp to 0 either way.
    for (int x = 0; x < outW; ++x) {
        int sx = (int)((float)x * wScale + wOffset);
        xPos[x] = sx < 0 ? 0 : (sx > inW - 1 ? inW - 1 : sx);
    }
    for (int y = 0; y < outH; ++y) {
        int sy = (int)((float)y * hScale + hOffset);
        yPos[y] = sy < 0 ? 0 : (sy > inH - 1 ? inH - 1 : sy);
    }

    InterpTask base = {};
    base.dst = dst;
    base.src = src;
    base.xPos = xPos;
    base.yPos = yPos;
    base.cPack = cPack;
    base.inH = inH;
    base.inW = inW;
    base.outH = outH;
    base.outW = outW;
    base.srcPlaneBytes = (size_t)inH * inW * 128;
    base.dstPlaneBytes = (size_t)outH * outW * 128;
    base.srcBatchBytes = base.srcPlaneBytes * cPack;
    base.dstBatchBytes = base.dstPlaneBytes * cPack;

    const int totalUnits = batch * cPack * outH;
    const size_t workBytes = (size_t)totalUnits * outW * 128;
    int task_count = 1;
    if (workBytes >= 65536 && totalUnits >= 2 * g_max_num_workers && g_max_num_workers > 1) {
        task_count = (int)g_max_num_workers;
        if (task_count > totalUnits) {
            task_count = totalUnits;
        }
    }
    if (task_count <= 1) {
        worker_synctoken_t unused_sync;
        base.u_begin = 0;
        base.u_end = totalUnits;
        base.sync = &unused_sync;
        htp_ops_interp_unit_range(&base);
        free(xPos);
        return AEE_SUCCESS;
    }

    InterpTask* tasks = WORKER_POOL_STACK_ALLOC(InterpTask, task_count);
    worker_synctoken_t sync;
    worker_pool_job_t job;
    job.fptr = htp_ops_interp_worker;
    worker_pool_synctoken_init(&sync, task_count);
    for (int i = 0; i < task_count; ++i) {
        tasks[i] = base;
        tasks[i].u_begin = (int)((int64_t)i * totalUnits / task_count);
        tasks[i].u_end = (int)((int64_t)(i + 1) * totalUnits / task_count);
        tasks[i].sync = &sync;
        job.dptr = tasks + i;
        worker_pool_submit(NULL, job);
    }
    worker_pool_synctoken_wait(&sync);
    free(xPos);
    return AEE_SUCCESS;
}

}  // extern "C"
