// Created by ruoyi.sjd on 2025/2/10.
// Copyright (c) 2024 Alibaba Group Holding Limited All rights reserved.
package com.alibaba.mnnllm.android.utils

import android.content.ClipData
import android.content.ClipboardManager
import android.content.Context
import android.util.Log

object ClipboardUtils {
    private const val TAG = "ClipboardUtils"
    private const val MAX_CLIPBOARD_CHARS = 128 * 1024

    fun copyToClipboard(context: Context, text: String?) {
        val clipboard = context.getSystemService(Context.CLIPBOARD_SERVICE) as? ClipboardManager ?: return
        val safeText = text?.take(MAX_CLIPBOARD_CHARS) ?: return
        val clip = ClipData.newPlainText("label", safeText)
        try {
            clipboard.setPrimaryClip(clip)
        } catch (e: RuntimeException) {
            Log.w(TAG, "Failed to set clipboard", e)
        }
    }
}


