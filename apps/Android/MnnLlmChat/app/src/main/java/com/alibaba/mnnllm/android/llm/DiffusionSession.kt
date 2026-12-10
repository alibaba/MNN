// Created by ruoyi.sjd on 2025/5/7.
// Copyright (c) 2024 Alibaba Group Holding Limited All rights reserved.

package com.alibaba.mnnllm.android.llm

import com.alibaba.mnnllm.android.chat.model.ChatDataItem
import com.alibaba.mnnllm.android.llm.ChatService.Companion.provide

class DiffusionSession(
    private val modelId: String,
    override var sessionId: String,
    private val configPath: String,
    private var savedHistory: List<ChatDataItem>? = null
) : ChatSession {
    override var supportOmni: Boolean = false
    override val debugInfo: String = ""
    private val lifecycle = SessionLifecycle(this)

    override fun load() = lifecycle.load(
        onInit = { initNative(configPath, DiffusionLoadConfigResolver.buildExtraConfigJson(modelId, configPath)) },
        releaseNative = ::releaseNative
    )

    override fun generate(
        prompt: String,
        params: Map<String, Any>,
        progressListener: GenerateProgressListener
    ): HashMap<String, Any> {
        val output = params["output"] as? String
            ?: return hashMapOf<String, Any>("error" to true, "message" to "Missing output path")
        val iterNum = (params["iterNum"] as? Number)?.toInt() ?: 20
        val randomSeed = (params["randomSeed"] as? Number)?.toInt() ?: 42
        return lifecycle.withOperation(::releaseNative) { ptr ->
            val result = submitDiffusionNative(ptr, prompt, output, iterNum, randomSeed, progressListener)
                ?: hashMapOf<String, Any>("error" to true, "message" to "Native diffusion returned null", "session_invalid" to true)
            if (result["session_invalid"] == true || result["error"] == true) lifecycle.markReleaseRequested()
            result
        }
    }

    override fun reset(): String = lifecycle.synchronizedIdle {
        sessionId = System.currentTimeMillis().toString()
        provide().updateSessionId(this)
        sessionId
    }

    override fun release() = lifecycle.release(::releaseNative)

    override fun setKeepHistory(keepHistory: Boolean) {}
    override fun setEnableAudioOutput(enable: Boolean) {}
    override fun getHistory(): List<ChatDataItem>? = savedHistory
    override fun setHistory(history: List<ChatDataItem>?) { savedHistory = history }
    override fun updateThinking(thinking: Boolean) {}

    private external fun submitDiffusionNative(
        instanceId: Long, input: String, outputPath: String, iterNum: Int, randomSeed: Int,
        progressListener: GenerateProgressListener
    ): HashMap<String, Any>?
    private external fun initNative(configPath: String, extraConfig: String): Long
    private external fun resetNative(instanceId: Long)
    private external fun releaseNative(instanceId: Long)

    companion object {
        const val TAG: String = "DiffusionSession"
        init { System.loadLibrary("mnnllmapp") }
    }
}
