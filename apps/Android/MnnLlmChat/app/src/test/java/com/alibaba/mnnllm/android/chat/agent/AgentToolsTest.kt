package com.alibaba.mnnllm.android.chat.agent

import kotlinx.coroutines.*
import kotlinx.coroutines.test.runTest
import org.junit.Assert.*
import org.junit.Test
import java.time.ZonedDateTime

@OptIn(ExperimentalCoroutinesApi::class)
class AgentToolsTest {
    @Test
    fun `HTML extraction filters unsafe links and extracts readable page`() {
        val html = """<html><body><script><a href="https://bad.example/">Bad script result</a></script>
            <a href="https://example.com/a">A meaningful title</a><a href="https://example.com/a">A meaningful snippet</a>
            <a href="/redirect?url=https%3A%2F%2Fexample.org%2Fb">Another meaningful result</a>
            <a href="http://127.0.0.1/">Local meaningful result</a><a href="javascript:alert(1)">Invalid meaningful result</a>
            <a href="https://www.bing.com/help">Engine internal result</a></body></html>"""
        val hits = AgentHtml.searchHits(html, "https://www.bing.com/search?q=MNN")
        assertEquals(2, hits.size); assertTrue(hits[0].text.contains("snippet")); assertEquals("https://example.org/b", hits[1].url)
        val (title, body) = AgentHtml.readablePage(AgentFetchedPage("https://example.com/",
            "<title>A &amp; B</title><body><script>evil</script><nav>menu</nav><p>Hello</p><p>${"x".repeat(4000)}</p></body>", true))
        assertEquals("A & B", title); assertFalse(body.contains("evil") || body.contains("menu")); assertEquals(3000, body.length)
    }

    @Test
    fun `search fallback local tools network gating and timeout handling`() = runTest {
        val consent = AgentConsentController(); val rev = consent.confirmEnable().revision
        val reqs = mutableListOf<String>()
        val search = AgentTools(consent, AgentPageFetcher { url, _ ->
            reqs.add(url)
            AgentFetchedPage(url, if (reqs.size == 1) "<body>no hits</body>" else """<a href="https://example.com/a">First result title</a><a href="https://example.com/b">Second result title</a>""", true)
        }).execute(ValidatedAgentCall(AgentTool.SEARCH, "private history"), AgentToolContext("请搜索 MNN Android", rev))
        assertTrue(search.success); assertEquals(2, reqs.size); assertTrue(reqs.first().contains("MNN"))
        assertFalse(reqs.any { it.contains("private") }); assertEquals(2, search.searchHits.size); assertTrue(search.observation.contains("source: 360"))

        val offline = consent.confirmEnable(networkAllowed = false).revision; var fetched = false
        val tools = AgentTools(consent, AgentPageFetcher { _, _ -> fetched = true; error("Must not fetch") },
            now = { ZonedDateTime.parse("2026-11-22T11:30:01+08:00[Asia/Shanghai]") })
        val time = tools.execute(ValidatedAgentCall(AgentTool.TIME), AgentToolContext("time", offline))
        assertTrue(time.observation.contains("datetime: 2026-11-22 11:30:01") && time.observation.contains("weekday: Sunday") && time.observation.contains("timezone: Asia/Shanghai"))
        assertTrue(tools.execute(ValidatedAgentCall(AgentTool.CALCULATOR, "2*3"), AgentToolContext("calc", offline)).success)
        assertFalse(tools.execute(ValidatedAgentCall(AgentTool.SEARCH, "MNN"), AgentToolContext("MNN", offline)).success); assertFalse(fetched)

        val rev2 = consent.confirmEnable().revision
        val timedOut = AgentTools(consent, AgentPageFetcher { _, _ -> withTimeout(1) { awaitCancellation() } })
            .execute(ValidatedAgentCall(AgentTool.READ_PAGE, "https://example.com/"), AgentToolContext("read", rev2))
        assertFalse(timedOut.success); assertTrue(timedOut.observation.contains("timed out"))
    }
}
