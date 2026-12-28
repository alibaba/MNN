#pragma once

#ifdef __cplusplus
extern "C" {
#endif

void power_setup();
void power_reset();
void power_acquire();
void power_release();
void power_release_all();
int  power_is_acquired();
void power_exec_enter();
void power_exec_exit();
void power_exec_exit_release_vtcm(int need_release);
int  power_exec_active();

#ifdef __cplusplus
}
#endif
