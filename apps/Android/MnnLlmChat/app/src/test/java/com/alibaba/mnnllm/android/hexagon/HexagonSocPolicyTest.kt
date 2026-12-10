package com.alibaba.mnnllm.android.hexagon

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

/**
 * The Hexagon backend is only usable where a matching DSP skeleton ships, and a test build may narrow
 * that further to a single chip. Both rules are pure decisions, so they are pinned down here.
 */
class HexagonSocPolicyTest {

    @Test
    fun `known qualcomm socs map to their hexagon arch`() {
        assertEquals("V81", HexagonSocPolicy.archFor("SM8850"))
        assertEquals("V79", HexagonSocPolicy.archFor("SM8750"))
        assertEquals("V75", HexagonSocPolicy.archFor("SM8650"))
        assertEquals("V73", HexagonSocPolicy.archFor("SM8550"))
    }

    @Test
    fun `unknown or missing soc has no arch`() {
        assertNull(HexagonSocPolicy.archFor(null))
        assertNull(HexagonSocPolicy.archFor("SM8450"))
        assertNull(HexagonSocPolicy.archFor("random"))
    }

    @Test
    fun `empty property means no extra restriction`() {
        assertTrue(HexagonSocPolicy.parseAllowedSocs("").isEmpty())
        assertTrue(HexagonSocPolicy.parseAllowedSocs("  ").isEmpty())
        assertTrue(HexagonSocPolicy.parseAllowedSocs(",,").isEmpty())
    }

    @Test
    fun `property is parsed into a trimmed set`() {
        assertEquals(
            setOf("SM8850", "SM8750"),
            HexagonSocPolicy.parseAllowedSocs(" SM8850 , SM8750 ")
        )
    }

    @Test
    fun `empty whitelist allows every supported soc`() {
        val none = emptySet<String>()
        assertTrue(HexagonSocPolicy.isAllowedByBuild("SM8850", none))
        assertTrue(HexagonSocPolicy.isAllowedByBuild("SM8550", none))
    }

    @Test
    fun `restricted build only allows the listed soc`() {
        val onlyEliteGen5 = HexagonSocPolicy.parseAllowedSocs("SM8850")
        assertTrue(HexagonSocPolicy.isAllowedByBuild("SM8850", onlyEliteGen5))
        assertFalse(HexagonSocPolicy.isAllowedByBuild("SM8750", onlyEliteGen5))
        assertFalse(HexagonSocPolicy.isAllowedByBuild("SM8650", onlyEliteGen5))
        assertFalse(HexagonSocPolicy.isAllowedByBuild("SM8550", onlyEliteGen5))
    }
}