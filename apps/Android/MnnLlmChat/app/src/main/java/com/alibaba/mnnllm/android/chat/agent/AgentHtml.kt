package com.alibaba.mnnllm.android.chat.agent

import okhttp3.HttpUrl
import org.jsoup.Jsoup
import org.jsoup.nodes.Element

data class AgentSearchHit(val text: String, val url: String)

object AgentHtml {
    const val MAX_SEARCH_RESULTS = 5
    const val MAX_PAGE_CHARACTERS = 3000
    private val policy = AgentUrlPolicy()

    fun searchHits(html: String, baseUrl: String): List<AgentSearchHit> {
        require(html.length <= AgentHttpClient.MAX_RESPONSE_BYTES)
        val base = policy.validate(baseUrl)
        val engineDomain = base.topPrivateDomain() ?: base.host
        val doc = Jsoup.parse(html, base.toString())
        doc.select("script,style,noscript,svg,iframe,form").remove()
        val hits = linkedMapOf<String, MutableList<String>>()
        for (a in doc.select("a[href]").take(2000)) {
            val text = a.text().trim().take(240)
            if (text.length < 8) continue
            val dest = destination(a, base) ?: continue
            val url = try { policy.validate(dest) } catch (_: IllegalArgumentException) { continue }
            if (url.host == engineDomain || url.host.endsWith(".$engineDomain")) continue
            val parts = hits.getOrPut(url.toString()) { mutableListOf() }
            if (text !in parts && parts.size < 3) parts.add(text)
        }
        return hits.entries.take(MAX_SEARCH_RESULTS).map { AgentSearchHit(it.value.joinToString(" — ").take(240), it.key) }
    }

    private fun destination(anchor: Element, base: HttpUrl): String? {
        for (attr in listOf("mu", "data-url", "data-mdurl")) {
            val v = anchor.attr(attr)
            if (v.startsWith("http://", true) || v.startsWith("https://", true)) return v
        }
        val resolved = base.resolve(anchor.attr("href")) ?: return null
        for (k in listOf("url", "u", "target")) {
            val v = resolved.queryParameter(k)
            if (v != null && (v.startsWith("http://", true) || v.startsWith("https://", true))) return v
        }
        return resolved.toString()
    }

    fun readablePage(page: AgentFetchedPage): Pair<String, String> {
        if (!page.isHtml) return "" to page.text.trim().take(MAX_PAGE_CHARACTERS)
        require(page.text.length <= AgentHttpClient.MAX_RESPONSE_BYTES)
        val doc = Jsoup.parse(page.text, page.url)
        val title = doc.title().trim().take(160)
        doc.select("script,style,noscript,svg,nav,footer,header,iframe,form,object,embed,template").remove()
        val body = doc.body() ?: return title to ""
        body.select("br").append("\n")
        body.select("p,div,li,tr,h1,h2,h3,h4,h5,h6,section,article,table").append("\n")
        val text = body.wholeText().replace(Regex("[ \\t\\r\\u00a0]+"), " ").replace(Regex(" *\\n *"), "\n").replace(Regex("\\n{2,}"), "\n").trim()
        return title to text.take(MAX_PAGE_CHARACTERS)
    }
}
