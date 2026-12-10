package com.alibaba.mnnllm.android.modelist

import org.junit.*
import org.junit.Assert.*
import org.junit.runner.RunWith
import org.robolectric.RobolectricTestRunner
import org.robolectric.annotation.Config
import java.io.File
import java.nio.file.Files

@RunWith(RobolectricTestRunner::class)
@Config(sdk = [34], manifest = Config.NONE)
class LocalModelsProviderTest {
    private lateinit var root: File
    @Before fun setUp() { root = Files.createTempDirectory("local_models").toFile() }
    @After fun tearDown() { root.deleteRecursively() }

    private fun writeModelDir(parent: File, name: String, visual: Boolean = false) = File(parent, name).apply {
        mkdirs(); File(this, "config.json").writeText("{}"); File(this, "llm.mnn").writeText("weights")
        if (visual) File(this, "llm_config.json").writeText("""{"is_visual": true}""")
    }

    @Test
    fun discoversValidSubfoldersAndRootAndCapabilities() {
        val dir = writeModelDir(root, "stable-diffusion-v1-5-mnn-opencl")
        File(root, "just-files").apply { mkdirs(); File(this, "llm.mnn").writeText("weights") }
        val items = LocalModelsProvider.modelsIn(root)
        assertEquals(1, items.size); assertEquals(dir.absolutePath, items[0].localPath)
        assertEquals("local/${dir.absolutePath}", items[0].modelId); assertTrue(items[0].isLocal)

        File(root, "config.json").writeText("{}")
        val both = LocalModelsProvider.modelsIn(root)
        assertEquals(2, both.size); assertTrue(both.map { it.localPath }.containsAll(listOf(root.absolutePath, dir.absolutePath)))

        assertTrue(LocalModelsProvider.modelsIn(File(root, "absent")).isEmpty())
        assertTrue(LocalModelsProvider.modelsIn(File(root, "config.json")).isEmpty())

        val capRoot = Files.createTempDirectory("cap").toFile()
        try {
            writeModelDir(capRoot, "omni-model", visual = true)
            assertEquals(listOf("Vision"), LocalModelsProvider.modelsIn(capRoot)[0].tags)
        } finally { capRoot.deleteRecursively() }
    }

    @Test
    fun importerRejectsPathTraversalNames() {
        listOf(null, "", "  ", ".", "..", "../escape", "a/b", "a\\b", "bad\u0000name").forEach {
            assertFalse("must reject $it", LocalModelImporter.isSafeName(it))
        }
        listOf("Qwen2.5-0.5B", "model_v1.2").forEach { assertTrue(LocalModelImporter.isSafeName(it)) }
    }
}
