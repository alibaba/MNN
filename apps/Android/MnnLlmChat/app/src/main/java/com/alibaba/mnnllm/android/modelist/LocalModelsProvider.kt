package com.alibaba.mnnllm.android.modelist

import android.content.Context
import android.util.Log
import com.alibaba.mls.api.ApplicationProvider
import com.alibaba.mls.api.ModelItem
import com.alibaba.mnnllm.android.model.ModelCapabilityReader
import java.io.File

// Scans on-device model roots: external drop-in, SAF-imported (.mnnlocalmodels), and adb tmp dir.
object LocalModelsProvider {
    private const val TAG = "LocalModelsProvider"
    const val ADB_MODELS_DIR = "/data/local/tmp/mnn_models/"
    const val IMPORTED_DIR_NAME = ".mnnlocalmodels"
    const val DROP_IN_DIR_NAME = "models"
    private const val ENTRY_CONFIG = "config.json"

    fun importedModelsDir(context: Context): File = File(context.filesDir, IMPORTED_DIR_NAME)
    fun dropInModelsDir(context: Context): File? = context.getExternalFilesDir(DROP_IN_DIR_NAME)

    /**
     * you can add ModelItem.fromLocalModel("Qwen-Omni-7B", "/data/local/tmp/omni_test/model")
     * to load local models
     */
    fun getLocalModels(): MutableList<ModelItem> {
        val ctx = runCatching { ApplicationProvider.get() }.getOrNull()
        val roots = buildList {
            if (ctx != null) { dropInModelsDir(ctx)?.let(::add); add(importedModelsDir(ctx)) }
            else Log.w(TAG, "No application context, scanning $ADB_MODELS_DIR only")
            add(File(ADB_MODELS_DIR))
        }
        val result = mutableListOf<ModelItem>()
        roots.forEach { root -> runCatching { result.addAll(modelsIn(root)) }.onFailure { Log.e(TAG, "Failed to scan ${root.absolutePath}", it) } }
        return result
    }

    fun modelsIn(root: File): List<ModelItem> {
        if (!root.isDirectory) return emptyList()
        val dirs = buildList {
            if (File(root, ENTRY_CONFIG).isFile) add(root)
            root.listFiles()?.forEach { if (it.isDirectory && File(it, ENTRY_CONFIG).isFile) add(it) }
        }
        return dirs.map { dir ->
            ModelItem.fromLocalModel("local/${dir.absolutePath}", dir.absolutePath).apply { tags = ModelCapabilityReader.modalityTags(dir) }
        }
    }
}
