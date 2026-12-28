#pragma once

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// Decode `arch` from the embedded .rodata MHSK skel bundle into an anonymous in-memory fd
// (memfd_create, zero bytes written to disk) when ADSP_LIBRARY_PATH or DSP_LIBRARY_PATH
// already includes "/proc/self/fd". Never calls setenv(). Caller MUST close(fd) after
// remote_handle64_open(). Returns -1 if "/proc/self/fd" is not configured, no embedded bundle
// / arch not found, or memfd_create is unsupported.
int htp_skel_bundle_prepare_memfd(uint32_t arch);

// Disk-cache fallback: if the embedded multi-arch MHSK skel bundle in .rodata contains `arch`,
// extracts & CRC32-verifies `<writable_dir>/<skel_name>` into the first writable directory
// already listed in ADSP_LIBRARY_PATH or DSP_LIBRARY_PATH. Never calls setenv().
// Returns:
//   2  : freshly extracted (CRC32-verified, fsync'd) into a configured ADSP_LIBRARY_PATH dir
//   1  : cache hit (CRC32-verified) in a configured ADSP_LIBRARY_PATH dir
//   0  : no embedded bundle, arch not in bundle, or no writable dir configured
//  -1  : bundle present with matching arch and writable dir, but extraction failed
int htp_skel_bundle_prepare(uint32_t arch, const char *skel_name);
int htp_skel_bundle_prepare_ex(uint32_t arch, const char *skel_name, int force_extract);

#ifdef __cplusplus
}
#endif
