package com.alibaba.mnnllm.android.llm

import android.util.Log
import com.alibaba.mnnllm.android.chat.model.ChatDataItem
import com.alibaba.mnnllm.android.llm.ChatService.Companion.provide
import com.alibaba.mnnllm.android.modelsettings.ModelConfig
import com.google.gson.Gson
import kotlinx.coroutines.CancellationException

class SanaSession(
    private val modelId: String,
    override var sessionId: String,
    private val configPath: String,
    private var savedHistory: List<ChatDataItem>? = null
) : ChatSession {
    override var supportOmni: Boolean = false
    override val debugInfo: String = ""
    private val lifecycle = SessionLifecycle(this)

    override fun load() = lifecycle.load(
        onInit = {
            val config = try {
                ModelConfig.loadConfig(modelId)
            } catch (e: CancellationException) {
                throw e
            } catch (e: Exception) {
                Log.w(TAG, "Failed to load ModelConfig for $modelId, using defaults: ${e.message}")
                null
            }
            val configMap = hashMapOf<String, Any>(
                "diffusion_memory_mode" to (config?.diffusionMemoryMode ?: "0"),
                "backend_type" to (config?.backendType ?: "opencl"),
                "image_width" to (config?.imageWidth ?: 512),
                "image_height" to (config?.imageHeight ?: 512),
                "grid_size" to (config?.gridSize ?: 1)
            )
            initNative(configPath, Gson().toJson(configMap))
        },
        releaseNative = ::releaseNative
    )

    override fun generate(
        prompt: String,
        params: Map<String, Any>,
        progressListener: GenerateProgressListener
    ): HashMap<String, Any> {
        val output = params["output"] as? String
            ?: return hashMapOf<String, Any>("error" to true, "message" to "Missing output path")
        val imageInput = params["imageInput"] as? String ?: ""
        val steps = (params["iterNum"] as? Number)?.toInt() ?: 20
        val seed = (params["randomSeed"] as? Number)?.toInt() ?: 42
        val useCfg = params["useCfg"] as? Boolean ?: true
        val cfgScale = (params["cfgScale"] as? Number)?.toFloat() ?: 4.5f
        return lifecycle.withOperation(::releaseNative) { ptr ->
            val result = generateNative(ptr, prompt, imageInput, output, steps, seed, useCfg, cfgScale, progressListener)
                ?: hashMapOf<String, Any>("error" to true, "message" to "Native generation returned null", "session_invalid" to true)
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

    private external fun initNative(resourcePath: String, configJson: String): Long
    private external fun releaseNative(instanceId: Long)
    private external fun generateNative(
        instanceId: Long, prompt: String, imagePath: String, outputPath: String,
        steps: Int, seed: Int, useCfg: Boolean, cfgScale: Float, progressListener: GenerateProgressListener
    ): HashMap<String, Any>?

    companion object {
        const val TAG = "SanaSession"
        init { System.loadLibrary("mnnllmapp") }
    }
}
