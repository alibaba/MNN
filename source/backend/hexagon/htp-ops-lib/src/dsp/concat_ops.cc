// Direct pack64 channel-concat: each 128B output line (64 fp16 lanes of one pixel) is assembled
// from at most two source lines with a single valign, no NCHW staging round trip. The host bakes
// one entry per destination pack group; see HexagonRaster's concat detection for the contract.

#include "dsp/hvx_utils.h"
#include <AEEStdDef.h>
#include <AEEStdErr.h>
#include <stdint.h>
#include <string.h>

#include "dsp/worker_pool.h"

extern "C" {

typedef struct {
    int32_t srcA;            // index into srcs, -1 when unused
    int32_t srcAPlaneBytes;  // src group offset within one batch plane
    int32_t srcABatchBytes;
    int32_t srcALaneBytes;  // byte shift of the wanted lanes inside the source line
    int32_t srcB;
    int32_t srcBPlaneBytes;
    int32_t srcBBatchBytes;
    int32_t srcBLaneBytes;
    int32_t alignBytes;  // bytes of this group line contributed by source A (merge split point)
} ConcatGroupEntry;

typedef struct {
    uint8_t* dst;
    uint8_t** srcs;
    const ConcatGroupEntry* groups;
    int groupCount;
    int HW;
    int batch;
    int64_t dstBatchBytes;   // cPackDst * HW * 128: full batch plane stride in bytes
    int lastGroupValidBytes; // valid bytes in the final group (0 or 128 = all lanes valid)
    int u_begin, u_end;      // unit u = (b * groupCount + g) * HW + m
    worker_synctoken_t* sync;
} ConcatTask;

static inline void htp_ops_concat_unit_range(const ConcatTask* task) {
    const HVX_Vector vZero = Q6_V_vzero();
    for (int u = task->u_begin; u < task->u_end; ++u) {
        const int m = u % task->HW;
        const int bg = u / task->HW;
        const int b = bg / task->groupCount;
        const int g = bg - b * task->groupCount;
        const ConcatGroupEntry* e = &task->groups[g];
        uint8_t* dstLine = task->dst + (size_t)b * task->dstBatchBytes +
                           ((size_t)g * task->HW + m) * 128;
        if (e->srcA < 0) {
            vmem((HVX_Vector*)dstLine) = vZero;
            continue;
        }
        // vA: the source line shifted down so region A's wanted lanes start at byte 0.
        HVX_Vector vA = vmem((const HVX_Vector*)(task->srcs[e->srcA] + (size_t)b * e->srcABatchBytes +
                                                 e->srcAPlaneBytes + (size_t)m * 128));
        if (e->srcALaneBytes) {
            vA = Q6_V_valign_VVR(vZero, vA, e->srcALaneBytes);
        }
        HVX_Vector out = vA;
        if (e->srcB >= 0) {
            HVX_Vector vB = vmem((const HVX_Vector*)(task->srcs[e->srcB] + (size_t)b * e->srcBBatchBytes +
                                                     e->srcBPlaneBytes + (size_t)m * 128));
            if (e->srcBLaneBytes) {
                vB = Q6_V_valign_VVR(vZero, vB, e->srcBLaneBytes);
            }
            // Shift B up to its lane offset (aBytes) and merge: low aBytes from A, rest from B.
            const int rot = (128 - e->alignBytes) & 127;
            vB = Q6_V_valign_VVR(vB, vZero, rot);
            out = Q6_V_vmux_QVV(Q6_Q_vsetq_R(e->alignBytes), vA, vB);
        }
        // Zero pack64 padding lanes in the final group so sliced channels or upstream Inf/NaN
        // never leak into padding lanes read unmasked by downstream packed kernels.
        if (g == task->groupCount - 1 && task->lastGroupValidBytes > 0 && task->lastGroupValidBytes < 128) {
            out = Q6_V_vmux_QVV(Q6_Q_vsetq_R(task->lastGroupValidBytes), out, vZero);
        }
        vmem((HVX_Vector*)dstLine) = out;
    }
}

static void htp_ops_concat_worker(void* data, int worker_index) {
    (void)worker_index;
    ConcatTask* task = (ConcatTask*)data;
    htp_ops_concat_unit_range(task);
    worker_pool_synctoken_jobdone(task->sync);
}

// params: header {groupCount, HW, batch, dstPlaneBytes/128 (cPackDst*HW)} followed by
// groupCount ConcatGroupEntry structs (9 int32s each), plus an optional trailing int32 giving
// valid byte count in the final group (0 or 128 = full group).
AEEResult htp_ops_concat_c64(uint8_t* dst, uint8_t** srcs, int srcCount, const int32_t* params, int paramCount) {
    (void)srcCount;
    if (params == NULL || paramCount < 4) {
        return AEE_EBADPARM;
    }
    const int groupCount = params[0];
    const int HW = params[1];
    const int batch = params[2];
    const int cPackDstHW = params[3];  // cPackDst * HW (dst plane in 128B lines)
    if (dst == NULL || srcs == NULL || groupCount <= 0 || HW <= 0 || batch <= 0 ||
        paramCount < 4 + groupCount * 9) {
        return AEE_EBADPARM;
    }
    const ConcatGroupEntry* groups = (const ConcatGroupEntry*)(params + 4);
    const int tailIdx = 4 + groupCount * 9;
    const int lastGroupValidBytes = (paramCount > tailIdx) ? params[tailIdx] : 0;

    ConcatTask base = {};
    base.dst = dst;
    base.srcs = srcs;
    base.groups = groups;
    base.groupCount = groupCount;
    base.HW = HW;
    base.batch = batch;
    base.dstBatchBytes = (int64_t)cPackDstHW * 128;  // covers one full batch plane
    base.lastGroupValidBytes = lastGroupValidBytes;

    const int totalUnits = batch * groupCount * HW;
    const size_t workBytes = (size_t)totalUnits * 128;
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
        htp_ops_concat_unit_range(&base);
        return AEE_SUCCESS;
    }
    ConcatTask* tasks = WORKER_POOL_STACK_ALLOC(ConcatTask, task_count);
    worker_synctoken_t sync;
    worker_pool_job_t job;
    job.fptr = htp_ops_concat_worker;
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
    return AEE_SUCCESS;
}

}  // extern "C"
