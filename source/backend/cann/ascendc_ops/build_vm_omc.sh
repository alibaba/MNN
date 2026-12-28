#!/usr/bin/env bash
# Offline multi-SoC build script for MNN CANN Dual-Phase AscendC VM kernels (Prefill + Decode + MoE).
# Compiles one or multiple Huawei Kirin NPU targets into embedded C++ headers bundled directly into
# a single `libMNN_CANN.so` via `CANNSocOmcRegistry.hpp`.
#
# Usage:
#   # Build default kirin9030:
#   CANN_HOME=/path/to/cann-9.2.0 bash build_vm_omc.sh [all|prefill|decode|moe]
#
#   # Build all installed Kirin platforms (e.g. kirin9030, kirinx90, kirin9020) into one .so bundle:
#   CANN_HOME=/path/to/cann-9.2.0 CANN_PLATFORMS=auto bash build_vm_omc.sh all
#
#   # Optional zlib compression (~68% smaller .rodata when embedding 3-4 SoC generations into one .so):
#   CANN_HOME=/path/to/cann-9.2.0 CANN_PLATFORMS="kirin9030,kirinx90,kirin9020" CANN_COMPRESS_OMC=1 bash build_vm_omc.sh all

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OMC_DIR="$(cd "${SCRIPT_DIR}/../omc" && pwd)"
CANN_HOME="${CANN_HOME:?Please set CANN_HOME to your Huawei CANN toolkit root (e.g. /opt/ascend/cann-9.2.0)}"
PLATFORMS_SPEC="${CANN_PLATFORMS:-${CANN_PLATFORM:-kirin9030}}"
COMPRESS_OMC="${CANN_COMPRESS_OMC:-0}"
MODE="${1:-all}"
BUILD_WORK="${BUILD_WORK:-/tmp/mnn_cann_vm_build}"

BANK_BYTES=150994944 # 144 MiB per bank (< 200 MB single NN_Tensor limit)
CMD_ELEMS=8192       # header[16] + up to 511 x 16-int32 commands

mkdir -p "${BUILD_WORK}/omc" "${BUILD_WORK}/shim_inc/inner_interface" "${BUILD_WORK}/tmp"
export TMPDIR="${BUILD_WORK}/tmp"
cat > "${BUILD_WORK}/shim_inc/inner_interface/inner_kernel_operator_intf.h" <<'SHIM'
#pragma once
#include "interface/kernel_operator_intf.h"
SHIM

# Create an isolated writable CANN SDK overlay inside ${BUILD_WORK} so custom op builds, wrapper
# scripts that call `realpath $0` / `../..` (e.g. set_ascendc_env.sh and tools_omg/omg), and header
# installations never modify, chmod, or delete files inside the shared ${CANN_HOME} installation.
WORK_CANN_HOME="${BUILD_WORK}/cann_sdk_overlay"
python3 - "${CANN_HOME}" "${WORK_CANN_HOME}" <<'PY'
import os, pathlib, shutil, stat, sys

src_root = pathlib.Path(sys.argv[1]).resolve()
dst_root = pathlib.Path(sys.argv[2])
if dst_root.exists():
    shutil.rmtree(dst_root)
dst_root.mkdir(parents=True, exist_ok=True)

for item in src_root.iterdir():
    if item.name != "omg":
        os.symlink(item, dst_root / item.name)

src_omg = src_root / "omg"
dst_omg = dst_root / "omg"
if not src_omg.is_dir():
    raise RuntimeError(f"Missing omg directory under CANN_HOME: {src_omg}")

# Materialize directories and files explicitly instead of shutil.copytree(..., ignore_dangling_symlinks=True),
# because Python < 3.12 shutil.copytree checks os.path.exists(os.readlink(src)) against CWD and drops valid
# relative symlinks such as libregister.so -> libai_register.so.
def materialize_tree(src_dir: pathlib.Path, dst_dir: pathlib.Path) -> None:
    dst_dir.mkdir(parents=True, exist_ok=True)
    src_mode = stat.S_IMODE(os.stat(src_dir).st_mode)
    os.chmod(dst_dir, src_mode | stat.S_IRWXU)
    for entry in os.scandir(src_dir):
        src_p = pathlib.Path(entry.path)
        dst_p = dst_dir / entry.name
        if entry.is_symlink():
            if not os.path.exists(src_p):
                continue
            is_dir = os.path.isdir(src_p)
        else:
            is_dir = entry.is_dir(follow_symlinks=False)
        if is_dir:
            materialize_tree(src_p, dst_p)
        else:
            shutil.copy2(src_p, dst_p, follow_symlinks=True)
            os.chmod(dst_p, stat.S_IMODE(os.lstat(dst_p).st_mode) | stat.S_IRUSR | stat.S_IWUSR)

materialize_tree(src_omg, dst_omg)

dst_omg_real = os.path.realpath(str(dst_omg))
for root_d, dirs_d, files_d in os.walk(dst_omg, followlinks=False):
    for entry_name in dirs_d + files_d:
        full_p = os.path.join(root_d, entry_name)
        if os.path.islink(full_p) or not os.path.realpath(full_p).startswith(dst_omg_real + os.sep):
            raise RuntimeError(f"Unsafe path escaped SDK overlay: {full_p}")

plat_dst_root = dst_omg / "tools" / "platform"
if plat_dst_root.is_dir():
    for plat in plat_dst_root.iterdir():
        if plat.is_dir() and plat.name.startswith("kirin"):
            (plat / "ops" / "impl" / "custom").mkdir(parents=True, exist_ok=True)
PY

set +eu
source "${WORK_CANN_HOME}/omg/tools/tools_ascendc/set_ascendc_env.sh" >/dev/null 2>&1
set -eu
export PATH="${WORK_CANN_HOME}/tools/bisheng_compiler/bin:${WORK_CANN_HOME}/omg/tools/tools_omg:${PATH}"
export ASCEND_HOME_PATH="${WORK_CANN_HOME}"
export CPLUS_INCLUDE_PATH="${BUILD_WORK}/shim_inc:${CPLUS_INCLUDE_PATH:-}"

if [ "${PLATFORMS_SPEC}" = "auto" ]; then
    DETECTED=()
    for pdir in "${WORK_CANN_HOME}/omg/tools/platform"/kirin*; do
        if [ -d "${pdir}" ]; then
            DETECTED+=("$(basename "${pdir}")")
        fi
    done
    if [ "${#DETECTED[@]}" -eq 0 ]; then
        echo "ERROR: No kirin* platform plugins found under ${CANN_HOME}/omg/tools/platform"
        exit 1
    fi
    PLATFORMS=("${DETECTED[@]}")
else
    PLATFORMS_NORM="${PLATFORMS_SPEC// /,}"
    IFS=',' read -r -a RAW_PLATFORMS <<< "${PLATFORMS_NORM}"
    PLATFORMS=()
    for rp in "${RAW_PLATFORMS[@]}"; do
        if [ -n "${rp}" ]; then
            PLATFORMS+=("${rp}")
        fi
    done
fi

echo "Target Kirin NPU platforms for single-library OMC bundling: ${PLATFORMS[*]} (compress=${COMPRESS_OMC})"

ONNX_PATH="${BUILD_WORK}/cann_llm_vm.onnx"
BANK_H=$((BANK_BYTES / 16384))
python3 - "${ONNX_PATH}" "${BANK_H}" "${CMD_ELEMS}" <<'PY'
import sys, onnx
from onnx import helper, TensorProto

out_path, bank_h, cmd_elems = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
bank_names = ["act_arena", "kv_arena"] + [f"w_bank{i}" for i in range(8)]
inputs = [helper.make_tensor_value_info(n, TensorProto.INT8, [1, 1, bank_h, 16384]) for n in bank_names]
inputs.append(helper.make_tensor_value_info("cmd_buf", TensorProto.INT32, [1, 1, 1, cmd_elems]))
outputs = [helper.make_tensor_value_info("status", TensorProto.FLOAT16, [1, 1, 1, 16])]
node = helper.make_node("CannLlmVm", bank_names + ["cmd_buf"], ["status"], name="CannLlmVm_0")
graph = helper.make_graph([node], "CannLlmVmGraph", inputs, outputs)
model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 11)])
onnx.save(model, out_path)
PY

prepare_proj_for_platform() {
    local plat="$1"
    local proj="${BUILD_WORK}/CannLlmVmProj_${plat}"
    if [ ! -d "${proj}" ]; then
        "${WORK_CANN_HOME}/omg/tools/tools_ascendc/package/msopgen" gen \
            -i "${SCRIPT_DIR}/cann_llm_vm.json" \
            -c "ai_core-${plat}" -lan cpp -f ONNX -out "${proj}" || true
        chmod -R u+w "${proj}"
        "${WORK_CANN_HOME}/omg/tools/tools_ascendc/package/msopgen" gen \
            -i "${SCRIPT_DIR}/cann_llm_vm.json" \
            -c "ai_core-${plat}" -lan cpp -f ONNX -out "${proj}" -m 1
        chmod -R u+w "${proj}"

        python3 - "${WORK_CANN_HOME}" "${proj}" <<'PY'
import pathlib, re, sys

cann_home = pathlib.Path(sys.argv[1])
proj = pathlib.Path(sys.argv[2])

cfg_p = proj / "cmake" / "config.cmake"
if cfg_p.exists():
    cfg_p.write_text(cfg_p.read_text().replace("/usr/local/Ascend/latest", str(cann_home)))

arch_dir = None
for cand in (cann_home / "x86_64-linux", cann_home / "aarch64-linux"):
    if (cand / "include" / "register" / "tilingdata_base.h").exists():
        arch_dir = cand
        break

if arch_dir is not None and not (cann_home / "omg" / "ddk" / "ai_ddk_lib" / "include").exists():
    func_p = proj / "cmake" / "func.cmake"
    if func_p.exists():
        ftxt = func_p.read_text()
        ftxt = ftxt.replace("${DDK_PATH}/ddk/ai_ddk_lib/include", f"{arch_dir}/include")
        ftxt = ftxt.replace("${DDK_PATH}/ddk/tikcpp", f"{arch_dir}/tikcpp")
        func_p.write_text(ftxt)

    reg_src = arch_dir / "include" / "register" / "tilingdata_base.h"
    reg_dst = proj / "op_host" / "register" / "tilingdata_base.h"
    reg_dst.parent.mkdir(parents=True, exist_ok=True)
    rtxt = reg_src.read_text()
    rtxt = re.sub(
        r"static\s+StructSizeInfoBase\s*&\s*GetInstance\(\)\s*\{\s*static\s+StructSizeInfoBase\s+instance;\s*return\s+instance;\s*\}",
        "static StructSizeInfoBase &GetInstance();",
        rtxt,
    )
    rtxt = rtxt.replace(
        "std::map<const char *, size_t, CharPtrCmp> structSizeInfo;",
        "std::map<std::string, size_t> structSizeInfo;",
    )
    reg_dst.write_text(rtxt)

    cm_p = proj / "CMakeLists.txt"
    if cm_p.exists():
        inc_line = f'include_directories(BEFORE "{proj}/op_host")\n'
        ctxt = cm_p.read_text()
        if inc_line not in ctxt:
            cm_p.write_text(inc_line + ctxt)
PY

        cp -f "${SCRIPT_DIR}/op_host/cann_llm_vm_tiling.h" "${proj}/op_host/cann_llm_vm_tiling.h"
        sed "s/\"kirin9030\"/\"${plat}\"/g" "${SCRIPT_DIR}/op_host/cann_llm_vm.cpp" > "${proj}/op_host/cann_llm_vm.cpp"
    fi
}

compile_vm() {
    local plat="$1"
    local kernel_src="$2"
    local out_name="$3"
    local hpp_path="$4"
    local arr_name="$5"
    local sz_name="$6"
    local raw_sz_name="$7"
    local comp_flag_name="$8"
    local is_primary_9030="$9"

    local proj="${BUILD_WORK}/CannLlmVmProj_${plat}"
    local build_log="${BUILD_WORK}/omc/build_${out_name}_${plat}.log"
    local custom_impl_dir="${WORK_CANN_HOME}/omg/tools/platform/${plat}/ops/impl/custom"
    mkdir -p "${custom_impl_dir}"
    local work_real custom_real
    work_real="$(python3 -c 'import os, sys; print(os.path.realpath(sys.argv[1]))' "${WORK_CANN_HOME}")"
    custom_real="$(python3 -c 'import os, sys; print(os.path.realpath(sys.argv[1]))' "${custom_impl_dir}")"
    case "${custom_real}/" in
        "${work_real}/"*) ;;
        *)
            echo "ERROR: Refusing to modify custom op directory outside isolated overlay: ${custom_real}" >&2
            exit 1
            ;;
    esac
    echo "=== Building ${out_name} (${plat}) ==="
    cp -f "${SCRIPT_DIR}/op_kernel/"*.h "${proj}/op_kernel/" 2>/dev/null || true
    cp -f "${kernel_src}" "${proj}/op_kernel/cann_llm_vm.cpp"
    for hdr in "${SCRIPT_DIR}/op_kernel/"*.h; do
        [ -e "${hdr}" ] && rm -f "${custom_impl_dir}/$(basename "${hdr}")" 2>/dev/null || true
    done
    rm -f "${custom_impl_dir}/cann_llm_vm.cpp" "${build_log}" 2>/dev/null || true
    (cd "${proj}" && bash build.sh) > "${build_log}" 2>&1
    if ! grep -q "Build and install success" "${build_log}"; then
        cat "${build_log}" >&2
        echo "ERROR: AscendC host/kernel build failed for ${out_name} (${plat})" >&2
        exit 1
    fi

    local omc_base="${BUILD_WORK}/omc/${out_name}_${plat}"
    local log_path="${BUILD_WORK}/omc/omg_${out_name}_${plat}.log"
    local cache_dir="${BUILD_WORK}/atc_cache/${out_name}_${plat}"
    rm -rf "${omc_base}.omc" "${log_path}" "${cache_dir}"
    mkdir -p "${cache_dir}"

    if ! ASCEND_CACHE_PATH="${cache_dir}" timeout -k 3 60 "${WORK_CANN_HOME}/omg/tools/tools_omg/omg" --framework=5 \
        --model="${ONNX_PATH}" \
        --output="${omc_base}" \
        --input_shape="act_arena:1,1,${BANK_H},16384;kv_arena:1,1,${BANK_H},16384;w_bank0:1,1,${BANK_H},16384;w_bank1:1,1,${BANK_H},16384;w_bank2:1,1,${BANK_H},16384;w_bank3:1,1,${BANK_H},16384;w_bank4:1,1,${BANK_H},16384;w_bank5:1,1,${BANK_H},16384;w_bank6:1,1,${BANK_H},16384;w_bank7:1,1,${BANK_H},16384;cmd_buf:1,1,1,${CMD_ELEMS}" \
        --target=omc \
        --platform="${plat}" > "${log_path}" 2>&1 || [ ! -s "${omc_base}.omc" ]; then
        cat "${log_path}" >&2
        echo "ERROR: omg compilation failed for ${out_name} (${plat})" >&2
        exit 1
    fi

    grep -E "kernelSize|CheckISALimit|OMG generate" "${log_path}" || true

    python3 - "${omc_base}.omc" "${log_path}" "${hpp_path}" "${arr_name}" "${sz_name}" \
        "${raw_sz_name}" "${comp_flag_name}" "${COMPRESS_OMC}" "${is_primary_9030}" "${out_name}" \
        "${kernel_src}" "${SCRIPT_DIR}/op_kernel/cann_vm_common.h" "${plat}" <<'PY'
import hashlib, os, re, sys, zlib

(omc_path, log_path, hpp_path, arr_name, sz_name,
 raw_sz_name, comp_flag_name, compress_flag, _is_primary, out_name,
 kernel_src_path, common_hdr_path, plat_name) = sys.argv[1:14]
use_zlib = (compress_flag == "1")

log_txt = open(log_path).read()
m = re.search(r"kernelSize\s*=\s*(\d+)", log_txt)
ksz = -1
if m:
    ksz = int(m.group(1))
    # Decode VM executes all active opcodes once per token (~0.4 ms), so keep it strictly <= 64 KiB I-cache.
    # Prefill and MoE VMs spend hundreds of microseconds inside single-op inner loops (< 12 KiB each), bounded <= 96 KiB (< 128 KiB ISA limit).
    max_ksz = 65536 if out_name == "cann_decode_vm" else 98304
    if ksz > max_ksz:
        raise SystemExit(f"ERROR: {omc_path} kernelSize={ksz} exceeds {max_ksz} B limit!")
    print(f"Verified AI Core kernelSize: {ksz} B <= {max_ksz} B")

kernel_sha256 = hashlib.sha256(open(kernel_src_path, "rb").read()).hexdigest()
common_sha256 = hashlib.sha256(open(common_hdr_path, "rb").read()).hexdigest()
kernel_rel = f"op_kernel/{os.path.basename(kernel_src_path)}"
common_rel = f"op_kernel/{os.path.basename(common_hdr_path)}"

raw_data = open(omc_path, "rb").read()
raw_len = len(raw_data)
data = zlib.compress(raw_data, 9) if use_zlib else raw_data

align_bytes = 16 if use_zlib else 64
ksz_note = f"{ksz} B" if ksz >= 0 else "n/a"
lines = [
    "#pragma once",
    "// clang-format off",
    "// Generated by source/backend/cann/ascendc_ops/build_vm_omc.sh — DO NOT EDIT MANUALLY.",
    f"// Target platform : {plat_name} ({out_name}, kernelSize={ksz_note}, rawOmc={raw_len} B, zlib={str(use_zlib).lower()})",
    f"// Kernel source   : {kernel_rel}",
    f"// Kernel sha256   : {kernel_sha256}",
    f"// Common header   : {common_rel}",
    f"// Common sha256   : {common_sha256}",
    "// clang-format on",
    "#include <cstddef>",
    "#include <cstdint>",
    "",
    "namespace MNN {",
    "namespace CANN {",
    "// clang-format off",
    f"alignas({align_bytes}) static const uint8_t {arr_name}[] = {{",
]
for i in range(0, len(data), 16):
    chunk = data[i:i + 16]
    lines.append("    " + ", ".join(f"0x{b:02x}" for b in chunk) + ",")
lines += [
    "};",
    "// clang-format on",
    f"static constexpr size_t {sz_name} = sizeof({arr_name});",
    f"static constexpr size_t {raw_sz_name} = {raw_len}ULL;",
    f"static constexpr bool {comp_flag_name} = {'true' if use_zlib else 'false'};",
    "} // namespace CANN",
    "} // namespace MNN",
    "",
]
with open(hpp_path, "w") as f:
    f.write("\n".join(lines))
print(f"Updated {hpp_path} (stored={len(data)} B, raw={raw_len} B, zlib={use_zlib})")
PY
}

for PLAT_RAW in "${PLATFORMS[@]}"; do
    PLAT="$(echo "${PLAT_RAW}" | tr '[:upper:]' '[:lower:]' | xargs)"
    [ -z "${PLAT}" ] && continue
    prepare_proj_for_platform "${PLAT}"

    if [ "${PLAT}" = "kirin9030" ]; then
        SUFFIX=""
        IS_PRIMARY="1"
    else
        SUFFIX="_${PLAT}"
        IS_PRIMARY="0"
    fi

    if [ "${MODE}" = "all" ] || [ "${MODE}" = "both" ] || [ "${MODE}" = "prefill" ] || [ "${MODE}" = "llm" ]; then
        compile_vm "${PLAT}" "${SCRIPT_DIR}/op_kernel/cann_prefill_vm.cpp" "cann_prefill_vm" \
            "${OMC_DIR}/CANNPrefillVmOmcData${SUFFIX}.hpp" \
            "kCannPrefillVmOmcData${SUFFIX}" "kCannPrefillVmOmcSize${SUFFIX}" \
            "kCannPrefillVmOmcRawSize${SUFFIX}" "kCannPrefillVmOmcCompressed${SUFFIX}" "${IS_PRIMARY}"
    fi
    if [ "${MODE}" = "all" ] || [ "${MODE}" = "both" ] || [ "${MODE}" = "decode" ]; then
        compile_vm "${PLAT}" "${SCRIPT_DIR}/op_kernel/cann_decode_vm.cpp" "cann_decode_vm" \
            "${OMC_DIR}/CANNDecodeVmOmcData${SUFFIX}.hpp" \
            "kCannDecodeVmOmcData${SUFFIX}" "kCannDecodeVmOmcSize${SUFFIX}" \
            "kCannDecodeVmOmcRawSize${SUFFIX}" "kCannDecodeVmOmcCompressed${SUFFIX}" "${IS_PRIMARY}"
    fi
    if [ "${MODE}" = "all" ] || [ "${MODE}" = "both" ] || [ "${MODE}" = "moe" ]; then
        compile_vm "${PLAT}" "${SCRIPT_DIR}/op_kernel/cann_moe_vm.cpp" "cann_moe_vm" \
            "${OMC_DIR}/CANNMoeVmOmcData${SUFFIX}.hpp" \
            "kCannMoeVmOmcData${SUFFIX}" "kCannMoeVmOmcSize${SUFFIX}" \
            "kCannMoeVmOmcRawSize${SUFFIX}" "kCannMoeVmOmcCompressed${SUFFIX}" "${IS_PRIMARY}"
    fi
done
