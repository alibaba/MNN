package com.alibaba.mnnllm.android.model

import android.util.Log
import org.json.JSONObject
import java.io.File
import java.util.concurrent.ConcurrentHashMap

// Input capabilities declared in llm_config.json (null means absent, falling back to heuristics).
data class ModelCapabilities(val isVisual: Boolean?, val isAudio: Boolean?) {
    companion object { val UNKNOWN = ModelCapabilities(null, null) }
}

object ModelCapabilityReader {
    private const val TAG = "ModelCapabilityReader"
    private const val LLM_CONFIG = "llm_config.json"
    private data class CacheKey(val path: String, val lastModified: Long, val length: Long)
    private val cache = ConcurrentHashMap<CacheKey, ModelCapabilities>()

    fun read(modelDir: File): ModelCapabilities {
        val config = File(modelDir, LLM_CONFIG)
        if (!config.isFile) return ModelCapabilities.UNKNOWN
        val key = CacheKey(config.absolutePath, config.lastModified(), config.length())
        cache[key]?.let { return it }
        val parsed = try {
            val json = JSONObject(config.readText())
            ModelCapabilities(booleanOrNull(json, "is_visual"), booleanOrNull(json, "is_audio"))
        } catch (e: Exception) { Log.w(TAG, "Failed to read ${config.absolutePath}", e); ModelCapabilities.UNKNOWN }
        cache.keys.removeAll { it.path == key.path }
        cache[key] = parsed
        return parsed
    }

    fun readForConfigPath(configPath: String?): ModelCapabilities {
        if (configPath.isNullOrEmpty()) return ModelCapabilities.UNKNOWN
        val dir = File(configPath).let { if (it.isDirectory) it else it.parentFile } ?: return ModelCapabilities.UNKNOWN
        return read(dir)
    }

    fun modalityTags(modelDir: File): List<String> = read(modelDir).let { c ->
        buildList { if (c.isVisual == true) add("Vision"); if (c.isAudio == true) add("Audio") }
    }

    private fun booleanOrNull(json: JSONObject, key: String): Boolean? =
        if (!json.has(key) || json.isNull(key)) null else json.opt(key) as? Boolean
}
