#include "dsp/hmx_mgr.h"

#include <HAP_compute_res.h>
#include <HAP_farf.h>
#include <qurt.h>

#include "dsp/vtcm_mgr.h"

#if defined(__HEXAGON_ARCH__) && (__HEXAGON_ARCH__ >= 81)
#define MNN_HMX_LOCK_EXCLUSIVE 1
#else
#define MNN_HMX_LOCK_EXCLUSIVE 0
#endif

static qurt_mutex_t  hmx_mgr_mutex   = QURT_MUTEX_INIT;
static qurt_mutex_t  hmx_exec_mutex  = QURT_MUTEX_INIT;
static qurt_thread_t hmx_exec_owner  = 0;
static int           hmx_exec_ctx_id = 0;
static int           hmx_exec_depth  = 0;

void hmx_manager_setup() {
  // NOTE(hzx): HMX should be already powered up in power_setup()
}

void hmx_manager_reset() {
  qurt_mutex_lock(&hmx_exec_mutex);
  hmx_exec_owner  = 0;
  hmx_exec_ctx_id = 0;
  hmx_exec_depth  = 0;
  qurt_mutex_unlock(&hmx_exec_mutex);
}

void hmx_manager_enable_execution() {
  int hmx_mgr_ctx_id = vtcm_manager_get_ctx_id();
  if (!hmx_mgr_ctx_id) {
    return;
  }

  const qurt_thread_t self = qurt_thread_get_id();
  qurt_mutex_lock(&hmx_exec_mutex);
  if (hmx_exec_depth > 0 && hmx_exec_owner == self && hmx_exec_ctx_id == hmx_mgr_ctx_id) {
    ++hmx_exec_depth;
    qurt_mutex_unlock(&hmx_exec_mutex);
    return;
  }
  qurt_mutex_unlock(&hmx_exec_mutex);

#if MNN_HMX_LOCK_EXCLUSIVE
  int err = HAP_compute_res_hmx_lock(hmx_mgr_ctx_id);
  if (err) {
    FARF(ALWAYS, "HAP_compute_res_hmx_lock failed with return code 0x%x", err);
    return;
  }
#else
  int err = HAP_compute_res_hmx_lock2(hmx_mgr_ctx_id, HAP_COMPUTE_RES_HMX_SHARED);
  if (err) {
    FARF(ALWAYS, "HAP_compute_res_hmx_lock2 failed with return code 0x%x", err);
    return;
  }
#endif

  qurt_mutex_lock(&hmx_exec_mutex);
  if (hmx_exec_depth == 0) {
    hmx_exec_owner  = self;
    hmx_exec_ctx_id = hmx_mgr_ctx_id;
    hmx_exec_depth  = 1;
  }
  qurt_mutex_unlock(&hmx_exec_mutex);
}

void hmx_manager_disable_execution() {
  int hmx_mgr_ctx_id = vtcm_manager_get_ctx_id();
  if (!hmx_mgr_ctx_id) {
    return;
  }

  const qurt_thread_t self = qurt_thread_get_id();
  qurt_mutex_lock(&hmx_exec_mutex);
  if (hmx_exec_depth > 0 && hmx_exec_owner == self && hmx_exec_ctx_id == hmx_mgr_ctx_id) {
    --hmx_exec_depth;
    if (hmx_exec_depth > 0) {
      qurt_mutex_unlock(&hmx_exec_mutex);
      return;
    }
    hmx_exec_owner  = 0;
    hmx_exec_ctx_id = 0;
  }
  qurt_mutex_unlock(&hmx_exec_mutex);

#if MNN_HMX_LOCK_EXCLUSIVE
  HAP_compute_res_hmx_unlock(hmx_mgr_ctx_id);
#else
  HAP_compute_res_hmx_unlock2(hmx_mgr_ctx_id, HAP_COMPUTE_RES_HMX_SHARED);
#endif
}

void hmx_unit_acquire() {
  qurt_mutex_lock(&hmx_mgr_mutex);
}

void hmx_unit_release() {
  qurt_mutex_unlock(&hmx_mgr_mutex);
}
