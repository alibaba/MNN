package com.alibaba.mnnllm.android.hexagon

import org.junit.Assert.*
import org.junit.Test

class HexagonSocPolicyTest {
    @Test
    fun `soc arch mapping and whitelist filtering`() {
        mapOf(
            "SM8850" to "V81", "SM8850-AC" to "V81", "SM8850P" to "V81", "sm8850-ab" to "V81",
            "SM8750" to "V79", "SM8750-3-AB" to "V79", "SM8750-AC" to "V79",
            "SM8650" to "V75", "SM8650-AC" to "V75", "SM8650P" to "V75",
            "SM8550" to "V73", "SM8550-AC" to "V73"
        ).forEach { (s, a) -> assertEquals(a, HexagonSocPolicy.archFor(s)) }
        listOf(null, "", "SM8450", "SM8475", "random").forEach { assertNull(HexagonSocPolicy.archFor(it)) }
        listOf("", "  ", ",,").forEach { assertTrue(HexagonSocPolicy.parseAllowedSocs(it).isEmpty()) }
        assertEquals(setOf("SM8850", "SM8750"), HexagonSocPolicy.parseAllowedSocs(" sm8850 , SM8750 "))
        assertTrue(HexagonSocPolicy.isAllowedByBuild("SM8850", emptySet()) && HexagonSocPolicy.isAllowedByBuild("SM8550-AC", emptySet()))
        val only = HexagonSocPolicy.parseAllowedSocs("SM8850")
        assertTrue(HexagonSocPolicy.isAllowedByBuild("SM8850", only))
        assertTrue(HexagonSocPolicy.isAllowedByBuild("SM8850-AC", only))
        listOf("SM8750", "SM8750-AC", "SM8650", "SM8550").forEach { assertFalse(HexagonSocPolicy.isAllowedByBuild(it, only)) }
    }

    @Test
    fun `prependSearchPath preserves existing entries and deduplicates`() {
        assertEquals("/app/lib", HexagonSocPolicy.prependSearchPath(null, "/app/lib", ';'))
        assertEquals("/app/lib", HexagonSocPolicy.prependSearchPath("", "/app/lib", ';'))
        assertEquals("/app/lib;/qnn/lib", HexagonSocPolicy.prependSearchPath("/qnn/lib", "/app/lib", ';'))
        assertEquals("/app/lib;/qnn/lib", HexagonSocPolicy.prependSearchPath("/qnn/lib;/app/lib", "/app/lib", ';'))
        assertEquals("/app/lib:/qnn/lib:/sys/lib", HexagonSocPolicy.prependSearchPath("/app/lib:/qnn/lib:/sys/lib", "/app/lib", ':'))
    }
}
