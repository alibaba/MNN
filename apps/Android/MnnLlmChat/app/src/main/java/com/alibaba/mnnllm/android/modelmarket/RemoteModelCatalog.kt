// Copyright (c) 2024 Alibaba Group Holding Limited All rights reserved.
package com.alibaba.mnnllm.android.modelmarket

import android.util.Log
import com.alibaba.mls.api.source.ModelSources
import com.google.gson.Gson
import com.google.gson.annotations.SerializedName
import kotlinx.coroutines.*
import kotlinx.coroutines.sync.*
import okhttp3.*
import java.util.concurrent.ConcurrentHashMap

// Discovers the market catalog from ModelScope/HuggingFace APIs and enriches with optional CDN labels.
object RemoteModelCatalog {
    private const val TAG = "RemoteModelCatalog"; private const val MAX_FILE_SIZE = 16L * 1024 * 1024 * 1024
    private const val MS_LIST_URL = "https://modelscope.cn/openapi/v1/models"
    private const val MS_FILES_URL = "https://modelscope.cn/api/v1/models/%s/repo/files?Root=&Revision=master"
    private const val MS_OWNER = "MNN"; private const val MS_PAGE_SIZE = 50; private const val MS_MAX_PAGES = 40; private const val MS_FILE_CONCURRENCY = 8
    private val gson = Gson()

    data class SnapshotEntry(val lastModified: String?, val files: Set<String>)
    private val fileSnapshot = ConcurrentHashMap<String, SnapshotEntry>()

    fun restoreSnapshot(entries: Map<String, SnapshotEntry>) { fileSnapshot.clear(); fileSnapshot.putAll(entries) }
    fun snapshot(): Map<String, SnapshotEntry> = HashMap(fileSnapshot)

    suspend fun fetchCatalog(
        client: OkHttpClient, labels: List<ModelMarketItem>?,
        onPartial: (suspend (List<ModelMarketItem>) -> Unit)? = null
    ): List<ModelMarketItem>? = withContext(Dispatchers.IO) {
        try {
            val t0 = System.currentTimeMillis()
            val (ms, hf) = coroutineScope { async { listModelScope(client) }.await() to async { listHuggingFace(client) }.await() }
            if (ms.isEmpty() && hf.isEmpty()) return@withContext null
            val labelsByName = labels?.associateBy { it.modelName }.orEmpty()
            val msByName = ms.associateBy { it.name }; val hfByName = hf.associateBy { it.name }
            val filesByName = HashMap<String, Set<String>>(); val needMsFiles = ArrayList<String>()

            for (name in (msByName.keys + hfByName.keys)) {
                val hfFiles = hfByName[name]?.fileNames()
                if (!hfFiles.isNullOrEmpty()) { filesByName[name] = hfFiles; rememberSnapshot(name, hfByName[name]?.lastModified, hfFiles); continue }
                val msRepo = msByName[name] ?: continue; val cached = fileSnapshot[name]
                if (cached != null && cached.files.isNotEmpty() && msRepo.lastModified != null && msRepo.lastModified == cached.lastModified)
                    filesByName[name] = cached.files
                else needMsFiles.add(name)
            }
            if (onPartial != null && filesByName.isNotEmpty()) onPartial(merge(ms, hf, filesByName, labelsByName))
            if (needMsFiles.isNotEmpty()) {
                val sem = Semaphore(MS_FILE_CONCURRENCY)
                coroutineScope {
                    needMsFiles.map { name ->
                        async { sem.withPermit {
                            val repo = msByName[name] ?: return@withPermit null
                            fetchModelScopeFiles(client, repo.id)?.let { files -> rememberSnapshot(name, repo.lastModified, files); name to files }
                        } }
                    }.awaitAll().filterNotNull().forEach { (n, f) -> filesByName[n] = f }
                }
            }
            merge(ms, hf, filesByName, labelsByName).also {
                Log.i(TAG, "fetchCatalog: ${System.currentTimeMillis() - t0}ms files=${filesByName.size} merged=${it.size}")
            }
        } catch (e: CancellationException) { throw e }
        catch (e: Exception) { Log.e(TAG, "fetchCatalog failed", e); null }
    }

    private fun rememberSnapshot(name: String, lastModified: String?, files: Set<String>) {
        if (files.isNotEmpty()) fileSnapshot[name] = SnapshotEntry(lastModified, files)
    }

    internal fun merge(msRepos: List<MsRepo>, hfRepos: List<HfRepo>, filesByName: Map<String, Set<String>>, labelsByName: Map<String, ModelMarketItem>): List<ModelMarketItem> {
        val msByName = msRepos.associateBy { it.name }; val hfByName = hfRepos.associateBy { it.name }
        return (msByName.keys + hfByName.keys).toSortedSet().mapNotNull { name ->
            if (name.isEmpty() || name == "." || name == "..") return@mapNotNull null
            val ms = msByName[name]; val hf = hfByName[name]
            val fileSize = ms?.fileSize ?: labelsByName[name]?.fileSize ?: 0L
            val eligible = isEligible(name, fileSize, truthy(ms?.gated) || truthy(hf?.gated), truthy(ms?.isPrivate) || truthy(hf?.isPrivate))
            if (!eligible || !supportsFormat(name, filesByName[name].orEmpty())) return@mapNotNull null
            toItem(name, ms, hf, labelsByName[name])
        }
    }

    internal fun isEligible(name: String, fileSize: Long, gated: Boolean, isPrivate: Boolean) =
        !gated && !isPrivate && fileSize in 0..MAX_FILE_SIZE && !name.lowercase().endsWith("-npu")

    internal fun supportsFormat(name: String, files: Set<String>): Boolean {
        if (files.isEmpty()) return false
        val lower = name.lowercase()
        return when {
            "sana" in lower -> listOf("llm", "connector.mnn", "vae_encoder.mnn", "transformer.mnn").all(files::contains)
            "stable-diffusion" in lower -> listOf("text_encoder.mnn", "unet.mnn", "vae_decoder.mnn").all(files::contains)
            else -> "config.json" in files && "llm.mnn" in files
        }
    }

    internal fun toItem(name: String, ms: MsRepo?, hf: HfRepo?, label: ModelMarketItem?): ModelMarketItem {
        val sources = LinkedHashMap<String, String>().apply {
            label?.sources?.let(::putAll)
            ms?.let { put(ModelSources.sourceModelScope, it.id) }
            hf?.let { put(ModelSources.sourceHuffingFace, it.id) }
        }
        return ModelMarketItem(
            modelName = name,
            vendor = label?.vendor?.takeIf { it.isNotBlank() } ?: inferVendor(name),
            sizeB = (label?.sizeB ?: 0.0).takeIf { it > 0.0 } ?: ((ms?.params ?: 0L) / 1e9),
            tags = (label?.tags.orEmpty() + apiTags(ms, hf)).distinct(),
            categories = label?.categories?.takeIf { it.isNotEmpty() } ?: (ms?.tasks?.takeIf { it.isNotEmpty() } ?: listOfNotNull(hf?.pipelineTag)),
            sources = sources, minAppVersion = label?.minAppVersion, description = label?.description,
            fileSize = (ms?.fileSize ?: 0L).takeIf { it > 0L } ?: (label?.fileSize ?: 0L),
            extraTags = label?.extraTags ?: emptyList()
        )
    }

    // Longest prefix wins so specific families (e.g. InternVL) match before shorter ones.
    private val VENDOR_PREFIXES = listOf(
        "Baichuan" to "Baichuan", "DeepSeek" to "DeepSeek", "ERNIE" to "ERNIE", "FastVLM" to "FastVLM",
        "Fun-Audio" to "FunAudio", "GUI-Owl" to "Qwen", "Hunyuan" to "Hunyuan", "InternVL" to "InternLM",
        "InternLM" to "InternLM", "LFM" to "LFM", "Lingshu" to "Lingshu", "Llama" to "Llama",
        "Meta-Llama" to "Llama", "MiMo" to "MiMo", "MiniCPM" to "MiniCPM", "MiniMind" to "Nanbeige",
        "MNN-Pocket" to "MNN", "MobileLLM" to "MobileLLM", "Nanbeige" to "Nanbeige", "Phi" to "Phi",
        "Qwen" to "Qwen", "QwQ" to "Qwen", "Smol" to "Smol", "THUDM" to "THUDM", "TinyLlama" to "TinyLlama",
        "VibeThinker" to "VibeThinker", "YuFeng" to "YuFeng", "Gemma" to "Gemma", "GPT" to "GPT",
        "stable-diffusion" to "stability.ai", "MNN-Sana" to "stability.ai"
    ).sortedByDescending { it.first.length }

    internal fun inferVendor(name: String) = VENDOR_PREFIXES.firstOrNull { (p, _) -> name.startsWith(p, ignoreCase = true) }?.second ?: "Other"

    private fun apiTags(ms: MsRepo?, hf: HfRepo?) = buildList {
        ms?.tasks?.let(::addAll)
        ms?.tags?.forEach { add(it); if (it.startsWith("custom_tag:")) add(it.removePrefix("custom_tag:")) }
        hf?.pipelineTag?.let(::add); hf?.tags?.let(::addAll)
    }.distinct()

    private fun truthy(v: Any?) = when (v) { is Boolean -> v; is String -> v.equals("true", true) || v.equals("auto", true); else -> false }

    private suspend fun listModelScope(client: OkHttpClient): List<MsRepo> = withContext(Dispatchers.IO) {
        fun pageUrl(p: Int) = "$MS_LIST_URL?owner=$MS_OWNER&page_size=$MS_PAGE_SIZE&page_number=$p"
        fun parsePage(p: Int, body: String?) = body?.let {
            try { gson.fromJson(it, MsPage::class.java)?.data?.takeIf { d -> d.pageNumber == p } }
            catch (e: Exception) { Log.w(TAG, "ModelScope page $p parse failed: ${e.message}"); null }
        }
        val first = parsePage(1, httpGet(client, pageUrl(1))) ?: return@withContext emptyList()
        val out = ArrayList<MsRepo>(first.models)
        val lastPage = minOf(MS_MAX_PAGES, ((first.totalCount + MS_PAGE_SIZE - 1) / MS_PAGE_SIZE).coerceAtLeast(1))
        if (lastPage > 1) {
            val sem = Semaphore(MS_FILE_CONCURRENCY)
            coroutineScope {
                (2..lastPage).map { p -> async { sem.withPermit { p to parsePage(p, httpGet(client, pageUrl(p)))?.models } } }
                    .awaitAll().sortedBy { it.first }.forEach { (_, m) -> if (m != null) out.addAll(m) }
            }
        }
        out
    }

    private suspend fun listHuggingFace(client: OkHttpClient): List<HfRepo> = withContext(Dispatchers.IO) {
        for (base in listOf("https://huggingface.co", "https://hf-mirror.com")) {
            val body = httpGet(client, "$base/api/models?author=taobao-mnn&limit=1000&full=true") ?: continue
            try {
                val repos = gson.fromJson(body, Array<HfRepo>::class.java)?.toList().orEmpty()
                if (repos.isNotEmpty()) return@withContext repos
            } catch (e: Exception) { Log.w(TAG, "HuggingFace list parse failed ($base): ${e.message}") }
        }
        emptyList()
    }

    private suspend fun fetchModelScopeFiles(client: OkHttpClient, repoId: String): Set<String>? = withContext(Dispatchers.IO) {
        val body = httpGet(client, String.format(MS_FILES_URL, repoId)) ?: return@withContext null
        try { gson.fromJson(body, MsFiles::class.java)?.data?.files?.map { it.name }?.toSet() }
        catch (e: Exception) { Log.w(TAG, "ModelScope files parse failed for $repoId: ${e.message}"); null }
    }

    private fun httpGet(client: OkHttpClient, url: String): String? = try {
        val req = Request.Builder().url(url).addHeader("Cache-Control", "no-cache, no-store, must-revalidate").build()
        client.newCall(req).execute().use { if (it.isSuccessful) it.body?.string() else null }
    } catch (e: Exception) { Log.w(TAG, "GET $url failed: ${e.message}"); null }

    internal data class MsRepo(
        val id: String, @SerializedName("last_modified") val lastModified: String? = null,
        @SerializedName("file_size") val fileSize: Long = 0L, val params: Long = 0L,
        val tasks: List<String>? = null, val tags: List<String>? = null,
        val gated: Any? = null, @SerializedName("private") val isPrivate: Any? = null
    ) { val name: String get() = id.substringAfterLast('/') }

    internal data class HfRepo(
        val id: String, @SerializedName("lastModified") val lastModified: String? = null,
        @SerializedName("pipeline_tag") val pipelineTag: String? = null, val tags: List<String>? = null,
        val gated: Any? = null, @SerializedName("private") val isPrivate: Any? = null,
        val siblings: List<HfSibling>? = null
    ) {
        val name: String get() = id.substringAfterLast('/')
        fun fileNames(): Set<String> = siblings?.map { it.rfilename }?.toSet().orEmpty()
    }

    internal data class HfSibling(@SerializedName("rfilename") val rfilename: String)
    private data class MsPageData(val models: List<MsRepo> = emptyList(), @SerializedName("total_count") val totalCount: Int = 0, @SerializedName("page_number") val pageNumber: Int = 0)
    private data class MsPage(val data: MsPageData? = null)
    private data class MsFileEntry(@SerializedName("Name") val name: String)
    private data class MsFilesData(@SerializedName("Files") val files: List<MsFileEntry>? = null)
    private data class MsFiles(@SerializedName("Data") val data: MsFilesData? = null)
}
