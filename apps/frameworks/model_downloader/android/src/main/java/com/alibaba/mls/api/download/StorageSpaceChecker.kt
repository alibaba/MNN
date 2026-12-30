package com.alibaba.mls.api.download

import android.content.Context
import android.os.*
import android.os.storage.StorageManager
import android.text.format.Formatter
import android.util.Log
import java.io.File

// Checks free space before starting a download so devices don't fail mid-way with partial files.
object StorageSpaceChecker {
    private const val TAG = "StorageSpaceChecker"
    const val SAFETY_MARGIN_BYTES = 200L * 1024 * 1024

    fun shortfall(availableBytes: Long, remainingBytes: Long): Long =
        (remainingBytes.coerceAtLeast(0) + SAFETY_MARGIN_BYTES - availableBytes).coerceAtLeast(0)

    fun check(context: Context?, dir: File, remainingBytes: Long): String? {
        if (context == null || remainingBytes <= 0) return null
        val available = availableBytes(context, dir) ?: return null
        if (shortfall(available, remainingBytes) == 0L) return null
        val required = remainingBytes + SAFETY_MARGIN_BYTES
        Log.w(TAG, "Insufficient storage: required=$required available=$available dir=$dir")
        return context.getString(R.string.download_insufficient_storage,
            Formatter.formatShortFileSize(context, required), Formatter.formatShortFileSize(context, available))
    }

    fun availableBytes(context: Context, dir: File): Long? {
        var target: File? = dir.absoluteFile
        while (target != null && !target.exists()) target = target.parentFile
        val path = target ?: return null
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.O) {
            try {
                context.getSystemService(StorageManager::class.java)?.let { sm ->
                    return sm.getAllocatableBytes(sm.getUuidForPath(path))
                }
            } catch (e: Exception) { Log.w(TAG, "getAllocatableBytes failed for $path", e) }
        }
        return try { StatFs(path.absolutePath).availableBytes }
        catch (e: Exception) { Log.w(TAG, "StatFs failed for $path", e); null }
    }
}
