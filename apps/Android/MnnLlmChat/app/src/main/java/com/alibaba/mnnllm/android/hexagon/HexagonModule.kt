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
// Pure SoC/build gating helpers for Hexagon HTP (kept host-testable).
internal object HexagonSocPolicy {
    private val sSupportedSoc = mapOf("SM8850" to "V81", "SM8750" to "V79", "SM8650" to "V75", "SM8550" to "V73")
    fun archFor(soc: String?): String? = soc?.let(sSupportedSoc::get)
    fun parseAllowedSocs(raw: String): Set<String> = raw.split(",").map { it.trim() }.filter { it.isNotEmpty() }.toSet()
    fun isAllowedByBuild(soc: String, allowed: Set<String>): Boolean = allowed.isEmpty() || soc in allowed
}

object HexagonModule {
    private const val TAG = "HexagonModule"
    private const val STUB_LIB = "libMNN_htpops.so"
    private const val SKEL_LIB_PREFIX = "libMNN_htpops_skel"
    private const val SKEL_LIB_SUFFIX = ".so"

    @Volatile
    private var prepared = false

    // SOC_MODEL -> Hexagon arch. The HTP backend needs FP16 HMX, i.e. Hexagon v73+ (8 Gen2+).
    private val sAllowedSocs: Set<String> = HexagonSocPolicy.parseAllowedSocs(BuildConfig.HEXAGON_ALLOWED_SOCS)
    private fun currentArch(): String? = getSocModel()?.takeIf { HexagonSocPolicy.isAllowedByBuild(it, sAllowedSocs) }?.let(HexagonSocPolicy::archFor)

    private fun getSocModel(): String? {
        return if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.S) {
            Build.SOC_MODEL
        } else {
            null
        }
    }

    private fun nativeLibDir(context: Context): String = context.applicationInfo.nativeLibraryDir

    /** Checks SoC eligibility plus packaged FastRPC stub and arch-specific DSP skeleton. */
    fun deviceSupported(context: Context): Boolean {
        val soc = getSocModel() ?: return false
        val arch = currentArch() ?: return false.also { Log.i(TAG, "SoC $soc not eligible for Hexagon in this build ($sAllowedSocs), disabled") }
        val libDir = nativeLibDir(context)
        val skelName = "$SKEL_LIB_PREFIX$arch$SKEL_LIB_SUFFIX"
        if (!File(libDir, STUB_LIB).exists() || !File(libDir, skelName).exists()) {
            Log.w(TAG, "SoC $soc ($arch) missing $STUB_LIB or $skelName, Hexagon disabled")
            return false
        }
        return true
    }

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
