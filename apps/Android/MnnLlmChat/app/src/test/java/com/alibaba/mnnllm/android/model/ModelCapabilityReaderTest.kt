package com.alibaba.mnnllm.android.model

import org.junit.*
import org.junit.Assert.*
import org.junit.runner.RunWith
import org.robolectric.RobolectricTestRunner
import java.io.File
import java.nio.file.Files

@RunWith(RobolectricTestRunner::class)
class ModelCapabilityReaderTest {
    private lateinit var dir: File
    @Before fun setUp() { dir = Files.createTempDirectory("capability").toFile() }
    @After fun tearDown() { dir.deleteRecursively() }
    private fun write(json: String, mtime: Long? = null) = File(dir, "llm_config.json").apply { writeText(json); mtime?.let { setLastModified(it) } }

    @Test
    fun `reads flags handles invalid or missing configs refreshes on mtime and resolves config path`() {
        assertEquals(ModelCapabilities.UNKNOWN, ModelCapabilityReader.read(dir))
        write("""{"is_visual": true, "is_audio": false}""")
        assertEquals(ModelCapabilities(true, false), ModelCapabilityReader.read(dir))
        assertEquals(listOf("Vision"), ModelCapabilityReader.modalityTags(dir))

        write("""{"hidden_size": 1024, "is_visual": null, "is_audio": "yes"}""", mtime = 1_000_000L)
        assertEquals(ModelCapabilities(null, null), ModelCapabilityReader.read(dir))
        write("""{"is_visual": tr""", mtime = 1_500_000L)
        assertEquals(ModelCapabilities.UNKNOWN, ModelCapabilityReader.read(dir))
        assertEquals(emptyList<String>(), ModelCapabilityReader.modalityTags(dir))

        write("""{"is_visual": false}""", mtime = 2_000_000L)
        assertEquals(false, ModelCapabilityReader.read(dir).isVisual)
        write("""{"is_visual": true, "is_audio": true}""", mtime = 3_000_000L)
        assertEquals(true, ModelCapabilityReader.read(dir).isVisual)
        File(dir, "config.json").writeText("{}")
        assertEquals(true, ModelCapabilityReader.readForConfigPath(File(dir, "config.json").path).isAudio)
        assertNull(ModelCapabilityReader.readForConfigPath(null).isAudio)
    }
}
