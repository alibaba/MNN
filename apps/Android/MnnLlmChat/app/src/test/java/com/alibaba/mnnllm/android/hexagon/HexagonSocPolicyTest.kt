package com.alibaba.mnnllm.android.hexagon

import org.junit.Assert.*
import org.junit.Test

class HexagonSocPolicyTest {
    @Test
    fun `soc arch mapping and whitelist filtering`() {
        mapOf("SM8850" to "V81", "SM8750" to "V79", "SM8650" to "V75", "SM8550" to "V73").forEach { (s, a) -> assertEquals(a, HexagonSocPolicy.archFor(s)) }
        listOf(null, "SM8450", "random").forEach { assertNull(HexagonSocPolicy.archFor(it)) }
        listOf("", "  ", ",,").forEach { assertTrue(HexagonSocPolicy.parseAllowedSocs(it).isEmpty()) }
        assertEquals(setOf("SM8850", "SM8750"), HexagonSocPolicy.parseAllowedSocs(" SM8850 , SM8750 "))
        assertTrue(HexagonSocPolicy.isAllowedByBuild("SM8850", emptySet()) && HexagonSocPolicy.isAllowedByBuild("SM8550", emptySet()))
        val only = HexagonSocPolicy.parseAllowedSocs("SM8850")
        assertTrue(HexagonSocPolicy.isAllowedByBuild("SM8850", only))
        listOf("SM8750", "SM8650", "SM8550").forEach { assertFalse(HexagonSocPolicy.isAllowedByBuild(it, only)) }
    }
}
