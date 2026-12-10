// Created by ruoyi.sjd on 2025/5/7.
// Copyright (c) 2024 Alibaba Group Holding Limited All rights reserved.

package com.alibaba.mnnllm.android.llm;

import android.util.Log
import com.alibaba.mnnllm.android.llm.ChatService.Companion.provide
import com.alibaba.mnnllm.android.chat.model.ChatDataItem
import com.alibaba.mnnllm.android.modelsettings.ModelConfig
import com.alibaba.mnnllm.android.model.ModelTypeUtils
import com.alibaba.mnnllm.android.modelsettings.ModelConfig.Companion.getExtraConfigFile
import com.google.gson.Gson
import java.io.File
import kotlin.concurrent.Volatile
import android.util.Pair
import com.alibaba.mnnllm.android.utils.MmapUtils
import android.content.Context
import android.app.ActivityManager
import com.alibaba.mnnllm.android.modelsettings.Jinja
import com.alibaba.mnnllm.android.modelsettings.JinjaContext
import com.alibaba.mnnllm.android.modelsettings.ModelConfig.Companion.loadConfig
import com.alibaba.mnnllm.android.utils.FileSplitter
import com.alibaba.mnnllm.android.MnnLlmApplication
import com.alibaba.mnnllm.android.hexagon.HexagonModule
import com.alibaba.mnnllm.android.qnn.QnnModule
import kotlinx.coroutines.CancellationException
import org.json.JSONObject
class LlmSession (
    private val modelId: String,
    sessionId: String,
    private val configPath: String,
    var savedHistory: List<ChatDataItem>?,
    var backendType: String? = null,
    private val useCustomConfig: Boolean = true
): ChatSession, ContextAwareSession {
    @Volatile private var currentSessionId: String = sessionId
    override val sessionId: String get() = currentSessionId
    override var supportOmni: Boolean = false
    internal val lifecycle = SessionLifecycle(this)
    private inline fun <T> withNative(fallback: T, block: (Long) -> T): T = lifecycle.withNativeRead(fallback, block)
    private fun <T> withSessionOperation(block: (Long) -> T): T = lifecycle.withOperation(::releaseNative, block)
    private fun consumeResult(result: HashMap<String, Any>) = result.also { if (it["session_invalid"] == true) lifecycle.markReleaseRequested() }
    @Volatile override var contextSummary: String? = null
    @Volatile override var contextAnchorId: Long = -1L
    private var keepHistory = false
    @Volatile private var runtimeMaxNewTokens: Int? = null
    @Volatile private var runtimeAudioEnabled = false

    private var isQnn = false

    override fun getHistory(): List<ChatDataItem>?{
        return savedHistory
    }

    override fun setHistory(history: List<ChatDataItem>?) {
    }

    // Drops history before the restored summary's anchor row; missing anchor discards the stale summary.
    private fun historyForNative(): List<String>? {
        var current = savedHistory
        if (!contextSummary.isNullOrEmpty() && !current.isNullOrEmpty()) {
            val anchor = current.indexOfFirst { it.dbId == contextAnchorId }
            if (anchor >= 0) current = current.subList(anchor, current.size) else contextSummary = null
        }
        return current?.takeIf { it.isNotEmpty() }?.let(NativeHistory::alternate)
    }

    fun rebind(newSessionId: String, history: List<ChatDataItem>?) {
        withSessionOperation { ptr ->
            currentSessionId = newSessionId; savedHistory = history
            replaceHistoryNative(ptr, historyForNative(), contextSummary ?: "")
        }
        provide().updateSessionId(this)
    }

    override fun load() {
        Log.d(TAG, "MNN_DEBUG load begin modelId: $modelId backend: $backendType")
        lifecycle.load(onInit = {
            isQnn = ModelTypeUtils.isQnnModel(modelId)
            checkAndMergeSplitFiles()
            val llmConfig = (if (useCustomConfig) ModelConfig.loadMergedConfig(configPath, getExtraConfigFile(modelId))
            else ModelConfig.loadDefaultConfig(configPath)) ?: error("Failed to load model config: $configPath")
            val cacheDir = if (llmConfig.useMmap == true) MmapUtils.getMmapDir(modelId).also { File(it).mkdirs() } else ""
            val configMap = hashMapOf<String, Any>("is_r1" to ModelTypeUtils.isR1Model(modelId), "mmap_dir" to cacheDir, "keep_history" to keepHistory)
            contextSummary?.takeIf { it.isNotEmpty() }?.let { configMap["context_summary"] = it }
            if (backendType != null) llmConfig.backendType = backendType
            if (llmConfig.backendType.equals("hexagon", ignoreCase = true)) {
                val appContext = MnnLlmApplication.getAppContextOrNull()
                if (appContext != null && (!HexagonModule.deviceSupported(appContext) || !HexagonModule.prepare(appContext))) {
                    Log.w(TAG, "Hexagon backend unavailable for modelId=$modelId; falling back to cpu")
                    llmConfig.backendType = "cpu"
                }
            }
            if (isQnn) llmConfig.visualModel = "visual_qnn_${QnnModule.modelMiddleName()}.mnn"
            initNative(configPath, historyForNative(), Gson().toJson(llmConfig), Gson().toJson(configMap))
        }, releaseNative = ::releaseNative)
    }

    fun isModelLoaded(): Boolean = lifecycle.isLoaded
    
    /**
     * Check and merge split files for the current model
     */
    private fun checkAndMergeSplitFiles() {
        try {
            val configFile = File(configPath)
            val modelDir = configFile.parentFile
            
            if (modelDir != null && modelDir.exists()) {
                Log.d(TAG, "Checking for split files in model directory: ${modelDir.absolutePath}")
                
                if (FileSplitter.needsMerging(modelDir)) {
                    Log.d(TAG, "Found split files that need merging in ${modelDir.absolutePath}")
                    val success = FileSplitter.mergeAllSplitFiles(modelDir)
                    if (success) {
                        Log.d(TAG, "Successfully merged split files for model: $modelId")
                    } else {
                        Log.w(TAG, "Failed to merge some split files for model: $modelId")
                    }
                } else {
                    Log.d(TAG, "No split files found for model: $modelId")
                }
            } else {
                Log.w(TAG, "Model directory not found: ${modelDir?.absolutePath}")
            }
        } catch (e: CancellationException) {
            throw e
        } catch (e: Exception) {
            Log.e(TAG, "Error checking/merging split files for model: $modelId", e)
        }
    }

    fun getConfig(): ModelConfig? {
        return ModelConfig.loadMergedConfig(configPath, getExtraConfigFile(modelId))
    }

    private fun generateNewSessionId(): String {
        currentSessionId = System.currentTimeMillis().toString()
        return currentSessionId
    }

    override fun generate(prompt: String,
                          params: Map<String, Any>,
                          progressListener: GenerateProgressListener): HashMap<String, Any> {
        Log.d(TAG, "start generate prompt: $prompt")
        return withSessionOperation { ptr ->
            if (mockLatex) {
                submitMockLatexHistory(progressListener)
            } else {
                consumeResult(submitNative(ptr, prompt, keepHistory, progressListener))
            }
        }
    }

    override fun reset(): String = withSessionOperation { ptr ->
        resetNative(ptr)
        generateNewSessionId().also { provide().updateSessionId(this) }
    }

    override fun release() = lifecycle.release(::releaseNative)

    private external fun initNative(
            configPath: String?,
            history: List<String>?,
            mergedConfigStr: String?,
            configJsonStr: String?
    ): Long

    private external fun submitNative(
            instanceId: Long,
            input: String,
            keepHistory: Boolean,
            listener: GenerateProgressListener
    ): HashMap<String, Any>

    private external fun resetNative(instanceId: Long)

    private external fun replaceHistoryNative(instanceId: Long, history: List<String>?, contextSummary: String)

    private external fun getDebugInfoNative(instanceId: Long): String

    private external fun releaseNative(instanceId: Long)

    private external fun setWavformCallbackNative(
            instanceId: Long,
            listener: AudioDataListener?
    ): Boolean

    override fun setKeepHistory(keepHistory: Boolean) {
        this.keepHistory = keepHistory
    }

    override fun setEnableAudioOutput(enable: Boolean) {
        withNative(Unit) {
            updateEnableAudioOutputNative(it, enable)
            runtimeAudioEnabled = enable
        }
    }

    override val debugInfo
        get() = withNative("") { getDebugInfoNative(it) } + "\n"


    fun setAudioDataListener(listener: AudioDataListener?) {
        withNative(false) { setWavformCallbackNative(it, listener) }
    }

    fun updateMaxNewTokens(maxNewTokens: Int) {
        withNative(Unit) {
            updateMaxNewTokensNative(it, maxNewTokens)
            runtimeMaxNewTokens = maxNewTokens.coerceAtLeast(1)
        }
    }

    fun updateSystemPrompt(systemPrompt: String) {
        withNative(Unit) { updateSystemPromptNative(it, systemPrompt) }
    }

    override fun updateThinking(thinking: Boolean) {
        val loadedConfig = loadConfig(modelId)
        loadedConfig?.let {
            loadedConfig.jinja = Jinja(context = JinjaContext(enableThinking = thinking))
            ModelConfig.saveConfig(getExtraConfigFile(modelId), loadedConfig)
            updateConfig(Gson().toJson(loadedConfig))
        }
    }

    // Native queues config changes while a generation runs, so this never blocks the
    // calling (often UI) thread.
    fun updateConfig(configJson: String) {
        Log.d(TAG, "updateConfig: $configJson")
        withNative(Unit) { updateConfigNative(it, configJson) }
    }

    data class AgentConfigSnapshot(val maxNewTokens: Int, val audioEnabled: Boolean, val jinja: String?, val expectsThinking: Boolean)

    fun captureAgentConfig(): AgentConfigSnapshot {
        check(isModelLoaded()) { "Agent model is not available" }
        val config = JSONObject(dumpConfig()); val jinja = config.optJSONObject("jinja")
        val thinking = jinja?.optJSONObject("context")?.opt("enable_thinking") as? Boolean
        return AgentConfigSnapshot(runtimeMaxNewTokens ?: config.optInt("max_new_tokens", 2048).coerceAtLeast(1), runtimeAudioEnabled, if (thinking != null) jinja.toString() else null, thinking == true)
    }

    fun configureAgentPass(snapshot: AgentConfigSnapshot, outputTokenLimit: Int, allowThinking: Boolean) {
        updateMaxNewTokens(outputTokenLimit); setEnableAudioOutput(false)
        snapshot.jinja?.let {
            val jinja = JSONObject(it)
            (jinja.optJSONObject("context") ?: JSONObject().also { c -> jinja.put("context", c) }).put("enable_thinking", allowThinking)
            updateConfig(JSONObject().put("jinja", jinja).toString())
        }
    }

    fun restoreAgentConfig(snapshot: AgentConfigSnapshot) {
        updateMaxNewTokens(snapshot.maxNewTokens)
        snapshot.jinja?.let { updateConfig(JSONObject().put("jinja", JSONObject(it)).toString()) }
        setEnableAudioOutput(snapshot.audioEnabled)
    }

    override fun checkContext(prompt: String): ContextCheck = withSessionOperation { ptr ->
        prepareContextNative(ptr, prompt)?.takeIf { it.size >= 4 }?.let { ContextCheck(it[0], it[1], it[2], ContextAction.fromCode(it[3])) } ?: ContextCheck.NONE
    }

    override fun compressContext(): ContextCompression = withSessionOperation { ptr ->
        val r = consumeResult(compressContextNative(ptr))
        ContextCompression(r["success"] == true, r["summary"] as? String ?: "", (r["kept_user_turns"] as? Number)?.toInt() ?: 0)
    }

    override fun countContextTokens(): Int = withSessionOperation { countContextTokensNative(it) }
    override fun contextLimits(): ContextLimits = withSessionOperation { ptr ->
        contextLimitsNative(ptr)?.takeIf { it.size >= 2 }?.let { ContextLimits(it[0], it[1]) } ?: ContextLimits(0, 0)
    }
    override fun cancelContextWork() { withNative(Unit) { cancelContextWorkNative(it) } }

    private external fun updateEnableAudioOutputNative(llmPtr: Long, enable: Boolean)


    private external fun updateMaxNewTokensNative(llmPtr: Long, maxNewTokens: Int)

    private external fun updateSystemPromptNative(llmPtr: Long, systemPrompt: String)

    private external fun updateAssistantPromptNative(llmPtr: Long, assistantPrompt: String)

    private external fun updateConfigNative(llmPtr: Long, configJson: String)

    private external fun prepareContextNative(llmPtr: Long, prompt: String): IntArray?
    private external fun compressContextNative(llmPtr: Long): HashMap<String, Any>
    private external fun countContextTokensNative(llmPtr: Long): Int
    private external fun contextLimitsNative(llmPtr: Long): IntArray?
    private external fun cancelContextWorkNative(llmPtr: Long)


    companion object {
        const val TAG: String = "LlmSession"
        var mockLatex: Boolean = false
        var mockLatexContent: String? = null

        init {
            System.loadLibrary("mnnllmapp")
        }
    }



    //New: public method supporting complete history messages
    fun submitFullHistory(
        history: List<Pair<String, String>>,
        progressListener: GenerateProgressListener
    ): HashMap<String, Any> {
        return withSessionOperation { ptr ->
            if (mockLatex) {
                submitMockLatexHistory(progressListener)
            } else {
                val androidHistory = history.map { android.util.Pair(it.first, it.second) }
                consumeResult(submitFullHistoryNative(ptr, androidHistory, progressListener))
            }
        }
    }

    private fun submitMockLatexHistory(progressListener: GenerateProgressListener): HashMap<String, Any> {
        val mockText = mockLatexContent ?: "Here is a math formula:\n\n\$E=mc^2$\n\nAnd a block formula:\n\n\$\$a^2 + b^2 = c^2\$\$\n\nEnd of mock."
        var index = 0
        while (index < mockText.length) {
            Thread.sleep(50)
            val end = Math.min(index + 3, mockText.length)
            if (progressListener.onProgress(mockText.substring(index, end))) break
            index = end
        }
        progressListener.onProgress(null)
        val map = HashMap<String, Any>()
        map["success"] = true
        map["prompt_len"] = 10L
        map["decode_len"] = mockText.length.toLong()
        map["prefill_time"] = 100000L
        map["decode_time"] = 2000000L
        return map
    }
    private external fun submitFullHistoryNative(
        nativePtr: Long,
        history: List<android.util.Pair<String, String>>,
        progressListener: GenerateProgressListener
    ): HashMap<String, Any>

    fun modelId(): String {
        //Create temporary variable to avoid modifying original modelId
        return modelId

    }

    fun getSystemPrompt(): String? {
        return withNative(null) { getSystemPromptNative(it) }
    }

    private external fun getSystemPromptNative(llmPtr: Long): String?

    private external fun dumpConfigNative(llmPtr: Long): String

    fun dumpConfig(): String {
        return withNative("{}") { dumpConfigNative(it) }
    }

    // Helper function to get current memory usage in MB
    private fun getCurrentMemoryUsageMB(context: Context): Long {
        val runtime = Runtime.getRuntime()
        val usedMemoryBytes = runtime.totalMemory() - runtime.freeMemory()
        return usedMemoryBytes / (1024 * 1024) // Convert to MB
    }
    
    // Helper function to get total memory info
    private fun getMemoryInfo(context: Context): Pair<Long, Long> {
        val activityManager = context.getSystemService(Context.ACTIVITY_SERVICE) as ActivityManager
        val memoryInfo = ActivityManager.MemoryInfo()
        activityManager.getMemoryInfo(memoryInfo)
        
        val runtime = Runtime.getRuntime()
        val usedMemoryMB = (runtime.totalMemory() - runtime.freeMemory()) / (1024 * 1024)
        val availMemoryMB = memoryInfo.availMem / (1024 * 1024)
        
        return Pair(usedMemoryMB, availMemoryMB)
    }

    // Official benchmark functionality following llm_bench.cpp approach
    fun runBenchmark(
        context: Context,
        commandParams: com.alibaba.mnnllm.android.benchmark.CommandParameters,
        testInstance: com.alibaba.mnnllm.android.benchmark.TestInstance,
        callback: com.alibaba.mnnllm.android.benchmark.BenchmarkCallback
    ): com.alibaba.mnnllm.android.benchmark.BenchmarkResult {
        return try {
            withSessionOperation { ptr ->
                runBenchmarkNative(
                    ptr, commandParams.backend, commandParams.threads, commandParams.useMmap, commandParams.power,
                    commandParams.precision, commandParams.memory, commandParams.dynamicOption, commandParams.nPrompt,
                    commandParams.nGenerate, commandParams.nRepeat, commandParams.kvCache == "true", testInstance, callback
                )
            }
        } catch (e: CancellationException) { throw e } catch (e: Exception) {
            com.alibaba.mnnllm.android.benchmark.BenchmarkResult(
                testInstance = testInstance,
                success = false,
                errorMessage = "benchmark failed: ${e.message}"
            )
        }
    }

    // C++ implementation following llm_bench.cpp approach
    private external fun runBenchmarkNative(
        nativePtr: Long,
        backend: Int,
        threads: Int,
        useMmap: Boolean,
        power: Int,
        precision: Int,
        memory: Int,
        dynamicOption: Int,
        nPrompt: Int,
        nGenerate: Int,
        nRepeat: Int,
        kvCache: Boolean,
        testInstance: com.alibaba.mnnllm.android.benchmark.TestInstance,
        callback: com.alibaba.mnnllm.android.benchmark.BenchmarkCallback
    ): com.alibaba.mnnllm.android.benchmark.BenchmarkResult

}