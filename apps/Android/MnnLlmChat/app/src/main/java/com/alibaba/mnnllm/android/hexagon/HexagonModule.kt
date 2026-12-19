// Copyright (c) 2024 Alibaba Group Holding Limited All rights reserved.

package com.alibaba.mnnllm.android.hexagon

import android.content.Context
import android.os.Build
import android.system.Os
import android.util.Log
import com.alibaba.mnnllm.android.BuildConfig
import java.io.File

/**
 * Runtime setup for the MNN Hexagon (HTP/cDSP) backend.
 *
 * The Hexagon backend is a regular MNN backend (forward type "hexagon"), so it is selected
 * per-model through the same backend_type path as cpu/opencl. It is mutually exclusive with the
 * QNN model path: QNN models are handled separately in ChatRouter and never reach here.
 *
 * libMNN.so dlopen()s the FastRPC stub (libMNN_htpops.so) by soname, and FastRPC in turn loads the
 * DSP skeleton (libMNN_htpops_skelV*.so). Both are packaged into the app native library dir, so we
 * only need to point ADSP_LIBRARY_PATH / LD_LIBRARY_PATH at it before a DSP session is opened.
 */
/**
 * Pure parsing/host checks for the Hexagon backend's SoC gating, kept out of the Android-dependent
 * parts so it can be unit tested without a device or a packaged native library.
 */
internal object HexagonSocPolicy {

    /** SOC_MODEL -> Hexagon arch. The HTP backend needs FP16 HMX, i.e. Hexagon v73+ (8 Gen2+). */
    private val sSupportedSoc = hashMapOf<String, String>().apply {
        put("SM8850", "V81")
        put("SM8750", "V79")
        put("SM8650", "V75")
        put("SM8550", "V73")
    }

    /** Hexagon arch for a SOC_MODEL, or null when the chip has no supported HTP target. */
    fun archFor(soc: String?): String? = soc?.let { sSupportedSoc[it] }

    /**
     * Parses the HEXAGON_ALLOWED_SOCS build property. An empty result means "no extra restriction",
     * which is the normal release behaviour.
     */
    fun parseAllowedSocs(raw: String): Set<String> =
        raw.split(",").map { it.trim() }.filter { it.isNotEmpty() }.toSet()

    /**
     * Whether a build with the given whitelist may offer Hexagon on [soc]. An empty whitelist allows
     * every supported chip; a non-empty one restricts the backend to exactly those chips.
     */
    fun isAllowedByBuild(soc: String, allowed: Set<String>): Boolean =
        allowed.isEmpty() || soc in allowed
}

object HexagonModule {
    private const val TAG = "HexagonModule"
    private const val STUB_LIB = "libMNN_htpops.so"

    // FastRPC loads the DSP skeleton by arch-specific soname: libMNN_htpops_skel<ARCH>.so, falling
    // back to the unversioned libMNN_htpops_skel.so. Both live next to the stub in the native lib dir.
    private const val SKEL_LIB_PREFIX = "libMNN_htpops_skel"
    private const val SKEL_LIB_SUFFIX = ".so"

    @Volatile
    private var prepared = false

    // SOC_MODEL -> Hexagon arch. The HTP backend needs FP16 HMX, i.e. Hexagon v73+ (8 Gen2+).
    private val sAllowedSocs: Set<String> = HexagonSocPolicy.parseAllowedSocs(BuildConfig.HEXAGON_ALLOWED_SOCS)

    private fun isAllowedByBuild(soc: String): Boolean =
        HexagonSocPolicy.isAllowedByBuild(soc, sAllowedSocs)

    /** Hexagon arch for the current SoC, or null when this build/device cannot use Hexagon. */
    private fun currentArch(): String? {
        val soc = getSocModel() ?: return null
        if (!isAllowedByBuild(soc)) {
            return null
        }
        return HexagonSocPolicy.archFor(soc)
    }

    private fun getSocModel(): String? {
        return if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.S) {
            Build.SOC_MODEL
        } else {
            null
        }
    }

    private fun nativeLibDir(context: Context): String = context.applicationInfo.nativeLibraryDir

    /**
     * Whether the Hexagon backend can be offered on this device: a supported SoC, the FastRPC stub
     * packaged into the APK, and the DSP skeleton matching that SoC's Hexagon arch. Checking the
     * skel too matters for multi-arch distribution: a universal package may ship the stub but not
     * every arch's skel, and offering "hexagon" without the matching skel would fail at dlopen time.
     */
    fun deviceSupported(context: Context): Boolean {
        val soc = getSocModel() ?: return false
        val arch = currentArch()
        if (arch == null) {
            Log.i(TAG, "SoC $soc not eligible for Hexagon in this build ($sAllowedSocs), disabled")
            return false
        }
        val libDir = nativeLibDir(context)
        val stub = File(libDir, STUB_LIB)
        if (!stub.exists()) {
            Log.w(TAG, "SoC $soc supported but $STUB_LIB not packaged, Hexagon disabled")
            return false
        }
        val skelName = skelLibName(arch)
        if (!File(libDir, skelName).exists()) {
            Log.w(TAG, "SoC $soc ($arch) supported but $skelName not packaged, Hexagon disabled")
            return false
        }
        return true
    }

    /** FastRPC skel soname for a Hexagon arch, e.g. "V73" -> "libMNN_htpops_skelV73.so". */
    private fun skelLibName(arch: String): String = "$SKEL_LIB_PREFIX$arch$SKEL_LIB_SUFFIX"

    /**
     * Point FastRPC at the packaged stub/skel. Safe to call more than once; only takes effect the
     * first time. Must run before the model that uses the hexagon backend is loaded.
     */
    fun prepare(context: Context): Boolean {
        if (prepared) {
            return true
        }
        val path = nativeLibDir(context)
        return try {
            Os.setenv("ADSP_LIBRARY_PATH", path, true)
            Os.setenv("LD_LIBRARY_PATH", path, true)
            prepared = true
            Log.i(TAG, "Hexagon lib path ready: $path (soc=${getSocModel()})")
            true
        } catch (e: Throwable) {
            Log.e(TAG, "Hexagon prepare setenv failed", e)
            false
        }
    }
}
