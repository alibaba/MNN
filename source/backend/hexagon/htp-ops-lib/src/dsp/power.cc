#include "dsp/power.h"

#include <HAP_farf.h>
#include <HAP_power.h>
#include <qurt_mutex.h>

#include "dsp/mmap_mgr.h"
#include "dsp/vtcm_mgr.h"
#if defined(__has_include)
#if __has_include(<HAP_dcvs.h>)
#include <HAP_dcvs.h>
#define MNN_HAVE_HAP_DCVS_H 1
#endif
#endif

#include <string.h>

static int          power_ctx;
static volatile int power_ref_count  = 0;
static volatile int power_exec_count = 0;
static qurt_mutex_t power_mutex;
static int          power_mutex_init = 0;

static void ensure_power_mutex() {
  int state = __atomic_load_n(&power_mutex_init, __ATOMIC_ACQUIRE);
  if (state == 2) {
    return;
  }
  if (__sync_bool_compare_and_swap(&power_mutex_init, 0, 1)) {
    qurt_mutex_init(&power_mutex);
    __atomic_store_n(&power_mutex_init, 2, __ATOMIC_RELEASE);
    return;
  }
  while (__atomic_load_n(&power_mutex_init, __ATOMIC_ACQUIRE) != 2) {
    asm volatile("pause(#8)" ::: "memory");
  }
}

// TODO(hzx): maybe we should set params according to SoC model
void power_setup() {
  int err;

  HAP_power_request_t req;

  memset(&req, 0, sizeof(req));
  req.type = HAP_power_set_apptype;
  req.apptype = HAP_POWER_COMPUTE_CLIENT_CLASS;

  err = HAP_power_set(&power_ctx, &req);
  if (err != AEE_SUCCESS) {
    FARF(ALWAYS, "HAP_power_set app type failed with return code 0x%x", err);
  }

  memset(&req, 0, sizeof(req));
  req.type = HAP_power_set_DCVS_v3;

  req.dcvs_v3.set_dcvs_enable = TRUE;
  req.dcvs_v3.dcvs_enable = FALSE;

  req.dcvs_v3.set_sleep_disable = TRUE;
  req.dcvs_v3.sleep_disable = TRUE;

  req.dcvs_v3.set_core_params           = TRUE;
  req.dcvs_v3.core_params.min_corner    = HAP_DCVS_VCORNER_MAX;
  req.dcvs_v3.core_params.max_corner    = HAP_DCVS_VCORNER_MAX;
  req.dcvs_v3.core_params.target_corner = HAP_DCVS_VCORNER_MAX;

  req.dcvs_v3.set_bus_params           = TRUE;
  req.dcvs_v3.bus_params.min_corner    = HAP_DCVS_VCORNER_MAX;
  req.dcvs_v3.bus_params.max_corner    = HAP_DCVS_VCORNER_MAX;
  req.dcvs_v3.bus_params.target_corner = HAP_DCVS_VCORNER_MAX;

#if (__HEXAGON_ARCH__ >= 79) && defined(MNN_HAVE_HAP_DCVS_H)
  HAP_set_dcvs_v3_protected_bus_corners(&req, 1);
#endif

  err = HAP_power_set(&power_ctx, &req);
  if (err != AEE_SUCCESS) {
    FARF(ALWAYS, "HAP_power_set DCVS v3 failed with return code 0x%x", err);
  }

  memset(&req, 0, sizeof(req));
  req.type = HAP_power_set_HVX;
  req.hvx.power_up = TRUE;

  err = HAP_power_set(&power_ctx, &req);
  if (err != AEE_SUCCESS) {
    FARF(ALWAYS, "HAP_power_set HVX failed with return code 0x%x", err);
  }

  memset(&req, 0, sizeof(req));
#if defined(__HVX_ARCH__) && (__HVX_ARCH__ >= 75)
  req.type = HAP_power_set_HMX_v2;
  req.hmx_v2.set_power     = TRUE;
  req.hmx_v2.power_up      = TRUE;
  req.hmx_v2.set_clock     = TRUE;
  req.hmx_v2.target_corner = HAP_DCVS_EXP_VCORNER_MAX;
  req.hmx_v2.min_corner    = HAP_DCVS_EXP_VCORNER_MAX;
  req.hmx_v2.max_corner    = HAP_DCVS_EXP_VCORNER_MAX;
  req.hmx_v2.perf_mode     = HAP_CLK_PERF_HIGH;
#else
  req.type         = HAP_power_set_HMX;
  req.hmx.power_up = TRUE;
#endif

  err = HAP_power_set(&power_ctx, &req);
  if (err != AEE_SUCCESS) {
    FARF(ALWAYS, "HAP_power_set HMX failed with return code 0x%x", err);
  }
}

void power_reset() {
  mmap_manager_release_all();
  if (__atomic_load_n(&power_exec_count, __ATOMIC_SEQ_CST) == 0) {
    vtcm_manager_release();
  }

  HAP_power_request_t req;

  memset(&req, 0, sizeof(req));
#if defined(__HVX_ARCH__) && (__HVX_ARCH__ >= 75)
  req.type = HAP_power_set_HMX_v2;
  req.hmx_v2.set_power = TRUE;
  req.hmx_v2.power_up = FALSE;
#else
  req.type         = HAP_power_set_HMX;
  req.hmx.power_up = FALSE;
#endif
  HAP_power_set(&power_ctx, &req);

  HAP_power_set_dcvs_v3_init(&req);
  HAP_power_set(&power_ctx, &req);
}

void power_acquire() {
  ensure_power_mutex();
  qurt_mutex_lock(&power_mutex);
  const int prev = __atomic_fetch_add(&power_ref_count, 1, __ATOMIC_ACQ_REL);
  if (prev == 0) {
    power_setup();
  }
  qurt_mutex_unlock(&power_mutex);
}

void power_release() {
  ensure_power_mutex();
  qurt_mutex_lock(&power_mutex);
  const int cur = __atomic_load_n(&power_ref_count, __ATOMIC_ACQUIRE);
  if (cur <= 0) {
    qurt_mutex_unlock(&power_mutex);
    return;
  }
  const int next = __atomic_sub_fetch(&power_ref_count, 1, __ATOMIC_ACQ_REL);
  if (next == 0) {
    power_reset();
  }
  qurt_mutex_unlock(&power_mutex);
}

void power_release_all() {
  ensure_power_mutex();
  qurt_mutex_lock(&power_mutex);
  const int state = __atomic_exchange_n(&power_ref_count, 0, __ATOMIC_ACQ_REL);
  if (state > 0) {
    power_reset();
  }
  qurt_mutex_unlock(&power_mutex);
}

int power_is_acquired() {
  return __atomic_load_n(&power_ref_count, __ATOMIC_SEQ_CST) > 0 ? 1 : 0;
}

void power_exec_enter() {
  ensure_power_mutex();
  qurt_mutex_lock(&power_mutex);
  __atomic_add_fetch(&power_exec_count, 1, __ATOMIC_SEQ_CST);
  qurt_mutex_unlock(&power_mutex);
}

void power_exec_exit() {
  ensure_power_mutex();
  qurt_mutex_lock(&power_mutex);
  __atomic_sub_fetch(&power_exec_count, 1, __ATOMIC_SEQ_CST);
  qurt_mutex_unlock(&power_mutex);
}

void power_exec_exit_release_vtcm(int need_release) {
  ensure_power_mutex();
  qurt_mutex_lock(&power_mutex);
  const int rem = __atomic_sub_fetch(&power_exec_count, 1, __ATOMIC_SEQ_CST);
  if (rem == 0 && vtcm_manager_is_acquired() &&
      (need_release || __atomic_load_n(&power_ref_count, __ATOMIC_SEQ_CST) <= 0)) {
    vtcm_manager_release();
  }
  qurt_mutex_unlock(&power_mutex);
}

int power_exec_active() {
  return __atomic_load_n(&power_exec_count, __ATOMIC_SEQ_CST);
}
