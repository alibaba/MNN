package com.alibaba.mnnllm.android.modelmarket

import com.alibaba.mls.api.source.ModelSources
import com.google.gson.Gson
import org.junit.Assert.*
import org.junit.Test

class RemoteModelCatalogTest {
    private val llm = setOf("config.json", "llm.mnn", "llm.mnn.weight", "tokenizer.txt")
    private val sana = setOf("llm", "connector.mnn", "transformer.mnn", "vae_encoder.mnn", "vae_decoder.mnn")
    private val sd = setOf("text_encoder.mnn", "unet.mnn", "vae_decoder.mnn")
    private fun ms(name: String, fileSize: Long = 500_000_000L, params: Long = 1_500_000_000L, gated: Any? = false) = RemoteModelCatalog.MsRepo("MNN/$name", fileSize = fileSize, params = params, gated = gated)
    private fun hf(name: String, gated: Any? = false) = RemoteModelCatalog.HfRepo("taobao-mnn/$name", gated = gated)

    @Test
    fun formatEligibilityMergeAndMetadataEnrichment() {
        assertTrue(RemoteModelCatalog.supportsFormat("Qwen2.5-0.5B-Instruct-MNN", llm))
        assertFalse(RemoteModelCatalog.supportsFormat("MNN-Pocket-0.3B", setOf("config.json", "model.safetensors")) || RemoteModelCatalog.supportsFormat("empty", emptySet()))
        assertTrue(RemoteModelCatalog.supportsFormat("MNN-Sana-Edit-V2", sana)); assertFalse(RemoteModelCatalog.supportsFormat("MNN-Sana-Edit-V2-FAILTEST", setOf("config.json", "llm.mnn")))
        assertTrue(RemoteModelCatalog.supportsFormat("stable-diffusion-v1-5-mnn-opencl", sd)); assertFalse(RemoteModelCatalog.supportsFormat("stable-diffusion-v1-5-mnn", setOf("config.json", "llm.mnn")))
        assertTrue(RemoteModelCatalog.isEligible("good-MNN", 1_000, false, false))
        assertFalse(RemoteModelCatalog.isEligible("gated-MNN", 1_000, true, false) || RemoteModelCatalog.isEligible("priv-MNN", 1_000, false, true) ||
            RemoteModelCatalog.isEligible("huge-MNN", 17L shl 30, false, false) || RemoteModelCatalog.isEligible("Some-NPU", 1_000, false, false))

        val files = mapOf("A-MNN" to llm, "B-MNN" to llm, "C-MNN" to llm)
        assertEquals(listOf("A-MNN", "B-MNN", "C-MNN"), RemoteModelCatalog.merge(listOf(ms("B-MNN"), ms("A-MNN")), listOf(hf("C-MNN"), hf("A-MNN")), files, emptyMap()).map { it.modelName })
        val both = RemoteModelCatalog.merge(listOf(ms("Qwen2.5-0.5B-Instruct-MNN")), listOf(hf("Qwen2.5-0.5B-Instruct-MNN")), mapOf("Qwen2.5-0.5B-Instruct-MNN" to llm), emptyMap()).single()
        assertEquals("Qwen", both.vendor); assertEquals("MNN/Qwen2.5-0.5B-Instruct-MNN", both.sources[ModelSources.sourceModelScope]); assertEquals("taobao-mnn/Qwen2.5-0.5B-Instruct-MNN", both.sources[ModelSources.sourceHuffingFace])
        assertEquals(listOf("good-MNN"), RemoteModelCatalog.merge(listOf(ms("safetensors-only"), ms("gated-MNN", gated = true), ms("good-MNN")), listOf(hf("safetensors-only"), hf("good-MNN")),
            mapOf("safetensors-only" to setOf("config.json", "model.safetensors"), "gated-MNN" to llm, "good-MNN" to llm), emptyMap()).map { it.modelName })
        val hfOnly = RemoteModelCatalog.merge(emptyList(), listOf(hf("B-MNN"), hf("A-MNN")), files, emptyMap())
        assertEquals(listOf("A-MNN", "B-MNN"), hfOnly.map { it.modelName }); assertEquals(mapOf(ModelSources.sourceHuffingFace to "taobao-mnn/A-MNN"), hfOnly[0].sources)
        val nested = RemoteModelCatalog.merge(listOf(RemoteModelCatalog.MsRepo("MNN/deep/nested-MNN")), emptyList(), mapOf("nested-MNN" to llm), emptyMap()).single()
        assertEquals("nested-MNN", nested.modelName); assertEquals("MNN/deep/nested-MNN", nested.sources[ModelSources.sourceModelScope])

        val label = ModelMarketItem("gemma-4-E2B-it-MNN", "Gemma", 2.0, listOf("Vision", "Audio"), listOf("chat", "gemma"), mapOf("Modelers" to "some/modelers-path"), "0.8.3", "curated desc", 3_739_999_029L)
        val item = RemoteModelCatalog.merge(listOf(ms("gemma-4-E2B-it-MNN", 3_700_000_000L, 4_000_000_000L)), listOf(hf("gemma-4-E2B-it-MNN")), mapOf("gemma-4-E2B-it-MNN" to llm), mapOf("gemma-4-E2B-it-MNN" to label)).single()
        assertEquals("Gemma", item.vendor); assertEquals(listOf("Vision", "Audio"), item.tags); assertEquals(listOf("chat", "gemma"), item.categories)
        assertEquals("0.8.3", item.minAppVersion); assertEquals("curated desc", item.description); assertEquals(2.0, item.sizeB, 0.001)
        assertEquals(3_700_000_000L, item.fileSize); assertEquals("some/modelers-path", item.sources["Modelers"]); assertEquals("MNN/gemma-4-E2B-it-MNN", item.sources[ModelSources.sourceModelScope])

        val noLabel = RemoteModelCatalog.toItem("LFM3-1.7B-MNN", RemoteModelCatalog.MsRepo("MNN/LFM3-1.7B-MNN", fileSize = 1_200_000_000L, params = 1_700_000_000L), null, null)
        assertEquals(1.7, noLabel.sizeB, 0.01); assertEquals("LFM", noLabel.vendor); assertNull(noLabel.minAppVersion)
        val blank = ModelMarketItem("X-MNN", "", 1.0, emptyList(), emptyList(), emptyMap())
        assertEquals("Other", RemoteModelCatalog.toItem("X-MNN", RemoteModelCatalog.MsRepo("MNN/X-MNN", fileSize = 1_000L), null, blank).vendor)
        assertEquals("MNN", RemoteModelCatalog.toItem("MNN-Pocket-0.3B-QAT-MNN", ms("MNN-Pocket-0.3B-QAT-MNN"), null, blank).vendor)
        val pocket = RemoteModelCatalog.toItem("MNN-Pocket-0.3B", RemoteModelCatalog.MsRepo("MNN/MNN-Pocket-0.3B", tasks = listOf("text-generation"), tags = listOf("license:apache-2.0", "custom_tag:mnn-pocket", "custom_tag:int4", "library:safetensors")), null, null)
        assertEquals("MNN", pocket.vendor); assertTrue(pocket.tags.containsAll(listOf("text-generation", "mnn-pocket", "int4"))); assertEquals(listOf("Chat"), pocket.structuredTags.map { it.key })
        val hfVis = RemoteModelCatalog.toItem("New-MNN", ms("New-MNN").copy(tags = listOf("custom_tag:int4", "library:mnn")), hf("New-MNN").copy(pipelineTag = "image-text-to-text", tags = listOf("en", "hqq", "image-text-to-text", "license:apache-2.0")), null)
        assertEquals(listOf("Vision"), hfVis.structuredTags.map { it.key }); assertEquals(1, hfVis.tags.count { it == "image-text-to-text" })
        val curated = ModelMarketItem("Known-MNN", "Known", 1.0, listOf("Think", "Vision", "Safety"), listOf("chat"), emptyMap(), extraTags = listOf("ThinkingSwitch"))
        val comb = RemoteModelCatalog.toItem(curated.modelName, ms(curated.modelName).copy(tasks = listOf("text-generation"), tags = listOf("custom_tag:int4")), hf(curated.modelName).copy(pipelineTag = "image-text-to-text", tags = listOf("mnn", "en")), curated)
        assertEquals(listOf("Think", "Vision", "Safety", "Chat"), comb.structuredTags.map { it.key }); assertEquals(curated.tags, comb.tags.take(curated.tags.size)); assertEquals(curated.extraTags, comb.extraTags)
        assertEquals(emptyList<Tag>(), RemoteModelCatalog.toItem("MNN-Pocket-Vision-Think-MNN", ms("MNN-Pocket-Vision-Think-MNN").copy(tags = listOf("custom_tag:mnn-pocket", "custom_tag:int4")), hf("MNN-Pocket-Vision-Think-MNN").copy(tags = listOf("mnn", "en", "hqq", "custom metadata")), null).structuredTags)
    }

    @Test
    fun inferVendorAndDtoParsing() {
        listOf("MNN-Pocket-0.3B-MNN" to "MNN", "MNN-Pocket-0.3B-DFlash" to "MNN", "mnn-pocket-1b-qat" to "MNN",
            "MNN-Unknown-MNN" to "Other", "PocketBook-not-ours-MNN" to "Other", "Qwen3-MNN-Pocket-MNN" to "Qwen", "QwQ-32B-MNN" to "Qwen",
            "DeepSeek-R1-7B-Qwen-MNN" to "DeepSeek", "LFM2-1.2B-MNN" to "LFM", "stable-diffusion-v1-5-mnn-opencl" to "stability.ai",
            "MNN-Sana-Edit-V2" to "stability.ai", "InternVL2_5-1B-MNN" to "InternLM", "Unknown-Family-MNN" to "Other"
        ).forEach { (n, e) -> assertEquals(n, e, RemoteModelCatalog.inferVendor(n)) }
        val msRepo = Gson().fromJson("""{"id":"MNN/X-MNN","last_modified":"2026-11-10T06:47:01Z","file_size":739624210,"params":361551232,"tasks":["text-generation"],"gated":false,"private":false}""", RemoteModelCatalog.MsRepo::class.java)
        assertEquals("X-MNN", msRepo.name); assertEquals(739624210L, msRepo.fileSize); assertFalse(msRepo.gated as Boolean)
        val hfRepo = Gson().fromJson("""{"id":"taobao-mnn/Y-MNN","gated":"auto","private":false,"siblings":[{"rfilename":"config.json"},{"rfilename":"llm.mnn"}]}""", RemoteModelCatalog.HfRepo::class.java)
        assertEquals("Y-MNN", hfRepo.name); assertEquals(setOf("config.json", "llm.mnn"), hfRepo.fileNames()); assertEquals("auto", hfRepo.gated)
    }

    @Test
    fun pocketModelsPinByPrefixAndPreserveCatalogOrder() {
        fun item(name: String) = ModelMarketItem(name, "", 0.0, emptyList(), emptyList(), mapOf("ModelScope" to "MNN/$name"))
        listOf("MNN-Pocket-0.3B-MNN", "MNN-Pocket-0.3B-DFlash", "mnn-pocket-1b-MNN").forEach { assertTrue(ModelMarketViewModel.isPinnedModel(item(it))) }
        listOf("Qwen2.5-0.5B-Instruct-MNN", "PocketBook-not-ours-MNN", "DeepSeek-R1-1.5B-Qwen-MNN").forEach { assertFalse(ModelMarketViewModel.isPinnedModel(item(it))) }
        val catalog = listOf("DeepSeek-R1-1.5B-Qwen-MNN", "MNN-Pocket-0.3B-MNN", "ERNIE-4.5-0.3B-PT-MNN", "MNN-Pocket-0.3B-DFlash", "Qwen2.5-0.5B-Instruct-MNN").map(::item)
        assertEquals(
            listOf("MNN-Pocket-0.3B-MNN", "MNN-Pocket-0.3B-DFlash", "DeepSeek-R1-1.5B-Qwen-MNN", "ERNIE-4.5-0.3B-PT-MNN", "Qwen2.5-0.5B-Instruct-MNN"),
            catalog.sortedBy { if (ModelMarketViewModel.isPinnedModel(it)) 0 else 1 }.map { it.modelName }
        )
    }
}
