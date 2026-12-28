#pragma once

#ifdef __cplusplus
extern "C" {
#endif

int mnn_htp_open_dsp_session(int domain_id, int unsigned_pd_enabled);
void mnn_htp_close_dsp_session(void);
int mnn_htp_init_backend(void);

int mnn_htp_rpc_power_acquire(void);
int mnn_htp_rpc_power_release(void);
int mnn_htp_rpc_getInfo(int fd, int offset);
int mnn_htp_rpc_getInfoProfile(int fd, int offset);
int mnn_htp_rpc_execute_command_group(int groupFd, int groupOffset, int count, int syncGroupFd, int syncGroupOffset,
                                      int syncGroupSize);
int mnn_htp_rpc_execute_command_group_profile(int groupFd, int groupOffset, int count, int syncGroupFd,
                                              int syncGroupOffset, int syncGroupSize, int profileFd, int profileOffset,
                                              int profileSize);

#ifdef __cplusplus
}
#endif
