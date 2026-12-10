package com.alibaba.mnnllm.android.modelmarket

import org.junit.Assert.*
import org.junit.Test

class ModelMarketPinningTest {
    private fun item(name: String) = ModelMarketItem(name, "", 0.0, emptyList(), emptyList(), mapOf("ModelScope" to "MNN/$name"))

    @Test
    fun pocketModelsPinByPrefixAndPreserveCatalogOrder() {
        listOf("MNN-Pocket-0.3B-MNN", "MNN-Pocket-0.3B-DFlash", "mnn-pocket-1b-MNN").forEach { assertTrue(ModelMarketViewModel.isPinnedModel(item(it))) }
        listOf("Qwen2.5-0.5B-Instruct-MNN", "PocketBook-not-ours-MNN", "DeepSeek-R1-1.5B-Qwen-MNN").forEach { assertFalse(ModelMarketViewModel.isPinnedModel(item(it))) }
        val catalog = listOf("DeepSeek-R1-1.5B-Qwen-MNN", "MNN-Pocket-0.3B-MNN", "ERNIE-4.5-0.3B-PT-MNN", "MNN-Pocket-0.3B-DFlash", "Qwen2.5-0.5B-Instruct-MNN").map(::item)
        assertEquals(
            listOf("MNN-Pocket-0.3B-MNN", "MNN-Pocket-0.3B-DFlash", "DeepSeek-R1-1.5B-Qwen-MNN", "ERNIE-4.5-0.3B-PT-MNN", "Qwen2.5-0.5B-Instruct-MNN"),
            catalog.sortedBy { if (ModelMarketViewModel.isPinnedModel(it)) 0 else 1 }.map { it.modelName }
        )
    }
}
