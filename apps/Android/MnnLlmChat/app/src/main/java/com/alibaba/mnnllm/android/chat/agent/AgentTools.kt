package com.alibaba.mnnllm.android.chat.agent

import kotlinx.coroutines.*
import okhttp3.*
import okhttp3.HttpUrl.Companion.toHttpUrl
import okhttp3.HttpUrl.Companion.toHttpUrlOrNull
import org.jsoup.Jsoup
import org.jsoup.nodes.Element
import java.io.*
import java.math.*
import java.net.*
import java.nio.charset.StandardCharsets
import java.time.ZonedDateTime
import java.time.format.DateTimeFormatter
import java.util.Locale
import java.util.concurrent.TimeUnit
import kotlin.coroutines.*
import kotlin.math.*

data class AgentToolContext(val userRequest: String, val consentRevision: Long)
data class AgentToolResult(val observation: String, val success: Boolean = true, val searchHits: List<AgentSearchHit> = emptyList()) {
    companion object { fun error(reason: String) = AgentToolResult("[TOOL_ERROR] ${reason.take(240)}", success = false) }
}
fun interface AgentToolExecutor { suspend fun execute(call: ValidatedAgentCall, context: AgentToolContext): AgentToolResult }

class AgentTools(
    private val consent: AgentConsentController,
    private val fetcher: AgentPageFetcher = AgentHttpClient(consent),
    private val now: () -> ZonedDateTime = { ZonedDateTime.now() },
) : AgentToolExecutor {
    override suspend fun execute(call: ValidatedAgentCall, context: AgentToolContext): AgentToolResult {
        currentCoroutineContext().ensureActive()
        if (!consent.isCurrent(context.consentRevision)) return AgentToolResult.error("Agent consent is required")
        if (call.tool in setOf(AgentTool.SEARCH, AgentTool.READ_PAGE) && !consent.canUseNetwork(context.consentRevision)) return AgentToolResult.error("Network consent is required")
        return try {
            when (call.tool) {
                AgentTool.TIME -> AgentToolResult(currentTime(now()))
                AgentTool.CALCULATOR -> AgentCalculator.observation(call.value).let { AgentToolResult(it, it.startsWith("[CALC_RESULT]")) }
                AgentTool.SEARCH -> search(call.value, context)
                AgentTool.READ_PAGE -> {
                    val page = fetcher.fetch(call.value, context.consentRevision)
                    val (title, text) = AgentHtml.readablePage(page)
                    if (text.isEmpty()) AgentToolResult.error("Page content could not be read")
                    else AgentToolResult("[BROWSE_RESULT]\nurl: ${page.url}\ntitle: $title\ntext:\n$text")
                }
                AgentTool.MEMORY -> AgentToolResult.error("Memory must be handled by the consent-gated store")
            }
        } catch (e: TimeoutCancellationException) { currentCoroutineContext().ensureActive(); AgentToolResult.error("${call.tool.wireName} timed out") }
        catch (e: CancellationException) { throw e }
        catch (e: Exception) { AgentToolResult.error("${call.tool.wireName} failed (${e.javaClass.simpleName})") }
    }

    private suspend fun search(modelQuery: String, context: AgentToolContext): AgentToolResult = withTimeout(35000) {
        val query = AgentInputPolicy.privateSearchQuery(modelQuery, context.userRequest)
        if (query.isBlank()) return@withTimeout AgentToolResult.error("No permitted search keywords in the current request")
        for ((name, base, param) in SEARCH_ENGINES) {
            currentCoroutineContext().ensureActive()
            if (!consent.canUseNetwork(context.consentRevision)) return@withTimeout AgentToolResult.error("Network consent was revoked")
            try {
                val url = base.toHttpUrl().newBuilder().addQueryParameter(param, query).build().toString()
                val hits = AgentHtml.searchHits(fetcher.fetch(url, context.consentRevision).text, url)
                if (hits.size < 2) continue
                val obs = buildString {
                    append("[SEARCH_RESULT]\nquery: $query\nsource: $name")
                    hits.forEachIndexed { i, h -> append("\n${i + 1}. ${h.text}\n   url: ${h.url}") }
                }
                return@withTimeout AgentToolResult(obs, searchHits = hits)
            } catch (e: TimeoutCancellationException) { currentCoroutineContext().ensureActive() }
            catch (e: CancellationException) { throw e }
            catch (_: Exception) {}
        }
        AgentToolResult.error("No search results were returned")
    }

    companion object {
        private val SEARCH_ENGINES = listOf(
            Triple("Sogou", "https://m.sogou.com/web/searchList.jsp", "keyword"),
            Triple("360", "https://m.so.com/s", "q"),
            Triple("Bing", "https://www.bing.com/search", "q"),
        )
        fun currentTime(now: ZonedDateTime = ZonedDateTime.now()) =
            "[TIME_RESULT]\ndatetime: ${now.format(DateTimeFormatter.ofPattern("yyyy-MM-dd HH:mm:ss", Locale.US))}\nweekday: ${now.format(DateTimeFormatter.ofPattern("EEEE", Locale.US))}\ntimezone: ${now.zone.id}"
    }
}

class AgentUrlPolicy {
    fun validate(raw: String): HttpUrl {
        require(raw.length in 1..2048 && raw.none { it.isWhitespace() || it.code < 32 || it == '\\' }) { "Invalid URL" }
        require(raw.startsWith("https://", true) || raw.startsWith("http://", true)) { "Only HTTP(S) URLs are allowed" }
        val url = requireNotNull(raw.toHttpUrlOrNull()) { "Invalid URL" }
        val authority = raw.substringAfter("://").substringBefore('/').substringBefore('?').substringBefore('#')
        require(url.username.isEmpty() && url.password.isEmpty() && '@' !in authority) { "URL credentials are forbidden" }
        require(url.port == if (url.isHttps) 443 else 80) { "Only default HTTP(S) ports are allowed" }
        validateHost(url.host)
        return url.newBuilder().fragment(null).build()
    }

    fun validateHost(rawHost: String) {
        val host = rawHost.trimEnd('.').lowercase(Locale.ROOT).removePrefix("[").removeSuffix("]")
        require(host.isNotEmpty() && '%' !in host) { "Invalid host" }
        require(host != "localhost" && listOf(".localhost", ".local", ".lan", ".internal", ".home", ".onion").none { host.endsWith(it) }) { "Local hosts are forbidden" }
        if (':' in host || host.all { it in '0'..'9' || it == '.' }) {
            val addr = try { InetAddress.getByName(host) } catch (_: Exception) { null }
            require(addr != null && isPublicAddress(addr)) { "Non-public address is forbidden" }
        } else {
            require('.' in host && host.split('.').all { l -> l.isNotEmpty() && l.length <= 63 && l.first() != '-' && l.last() != '-' && l.all { it in 'a'..'z' || it in '0'..'9' || it == '-' } }) { "Invalid public host" }
            require(!Regex("^(?:0x[0-9a-f]+|[0-9]+)(?:\\.(?:0x[0-9a-f]+|[0-9]+))*$").matches(host)) { "Numeric host is forbidden" }
        }
    }

    fun isPublicAddress(address: InetAddress): Boolean {
        if (address.isAnyLocalAddress || address.isLoopbackAddress || address.isLinkLocalAddress || address.isSiteLocalAddress || address.isMulticastAddress) return false
        val b = address.address.map { it.toInt() and 255 }
        return when (address) {
            is Inet4Address -> !(b[0] == 0 || b[0] == 10 || b[0] == 127 || b[0] >= 224 ||
                (b[0] == 100 && b[1] in 64..127) || (b[0] == 169 && b[1] == 254) || (b[0] == 172 && b[1] in 16..31) ||
                (b[0] == 192 && (b[1] == 168 || (b[1] == 0 && b[2] in 0..2) || (b[1] == 88 && b[2] == 99))) ||
                (b[0] == 198 && (b[1] in 18..19 || (b[1] == 51 && b[2] == 100))) || (b[0] == 203 && b[1] == 0 && b[2] == 113))
            is Inet6Address -> b[0] in 0x20..0x3f && !(b[0] == 0x20 && b[1] == 0x02) &&
                !(b[0] == 0x20 && b[1] == 0x01 && ((b[2] == 0x0d && b[3] == 0xb8) || b[2] < 2))
            else -> false
        }
    }

    fun urlsInUserText(text: String): Set<String> = Regex("https?://[^\\s<>\"'\\[\\]]+", RegexOption.IGNORE_CASE).findAll(text).take(32)
        .mapNotNull { try { validate(it.value.trimEnd('.', ',', '。', '，', ')', '）', ';', '；')).toString() } catch (_: IllegalArgumentException) { null } }.toSet()
}

class AgentPublicDns(private val policy: AgentUrlPolicy = AgentUrlPolicy(), private val resolver: Dns = Dns.SYSTEM) : Dns {
    override fun lookup(hostname: String): List<InetAddress> {
        try { policy.validateHost(hostname) } catch (_: IllegalArgumentException) { throw UnknownHostException("Non-public host is forbidden") }
        val addrs = resolver.lookup(hostname)
        if (addrs.isEmpty() || addrs.any { !policy.isPublicAddress(it) }) throw UnknownHostException("DNS returned a non-public address")
        return addrs.toList()
    }
}

data class AgentSearchHit(val text: String, val url: String)
data class AgentFetchedPage(val url: String, val text: String, val isHtml: Boolean)
fun interface AgentPageFetcher { suspend fun fetch(url: String, consentRevision: Long): AgentFetchedPage }

object AgentHtml {
    const val MAX_SEARCH_RESULTS = 5
    const val MAX_PAGE_CHARACTERS = 3000
    private val policy = AgentUrlPolicy()

    fun searchHits(html: String, baseUrl: String): List<AgentSearchHit> {
        require(html.length <= AgentHttpClient.MAX_RESPONSE_BYTES)
        val base = policy.validate(baseUrl); val engineDomain = base.topPrivateDomain() ?: base.host
        val doc = Jsoup.parse(html, base.toString()).apply { select("script,style,noscript,svg,iframe,form").remove() }
        val hits = linkedMapOf<String, MutableList<String>>()
        for (a in doc.select("a[href]").take(2000)) {
            val text = a.text().trim().take(240); if (text.length < 8) continue
            val url = try { policy.validate(destination(a, base) ?: continue) } catch (_: IllegalArgumentException) { continue }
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
        val doc = Jsoup.parse(page.text, page.url); val title = doc.title().trim().take(160)
        doc.select("script,style,noscript,svg,nav,footer,header,iframe,form,object,embed,template").remove()
        val body = doc.body() ?: return title to ""
        body.select("br").append("\n")
        body.select("p,div,li,tr,h1,h2,h3,h4,h5,h6,section,article,table").append("\n")
        return title to body.wholeText().replace(Regex("[ \\t\\r\\u00a0]+"), " ").replace(Regex(" *\\n *"), "\n").replace(Regex("\\n{2,}"), "\n").trim().take(MAX_PAGE_CHARACTERS)
    }
}

class AgentHttpClient(
    private val consent: AgentConsentController,
    private val policy: AgentUrlPolicy = AgentUrlPolicy(),
) : AgentPageFetcher {
    private val client = OkHttpClient.Builder().dns(AgentPublicDns(policy)).proxy(Proxy.NO_PROXY)
        .followRedirects(false).followSslRedirects(false).retryOnConnectionFailure(false)
        .connectTimeout(10, TimeUnit.SECONDS).readTimeout(10, TimeUnit.SECONDS).callTimeout(15, TimeUnit.SECONDS).build()

    override suspend fun fetch(url: String, consentRevision: Long) = fetchWithTransport(url, consentRevision) { fetchOnce(it, consentRevision) }

    internal suspend fun fetchWithTransport(url: String, consentRevision: Long, transport: suspend (HttpUrl) -> HttpResult): AgentFetchedPage = withTimeout(15000) {
        var current = policy.validate(url)
        repeat(5) { idx ->
            require(consent.canUseNetwork(consentRevision)) { "Network consent is required" }
            when (val fetched = transport(current)) {
                is HttpResult.Page -> return@withTimeout fetched.page
                is HttpResult.Redirect -> {
                    require(idx < 4) { "Too many redirects" }
                    val next = policy.validate(fetched.url)
                    require(!current.isHttps || next.isHttps) { "HTTPS downgrade is forbidden" }
                    current = next
                }
            }
        }
        error("Too many redirects")
    }

    internal sealed class HttpResult {
        data class Page(val page: AgentFetchedPage) : HttpResult()
        data class Redirect(val url: String) : HttpResult()
    }

    private suspend fun fetchOnce(url: HttpUrl, consentRevision: Long): HttpResult = suspendCancellableCoroutine { cont ->
        if (!consent.canUseNetwork(consentRevision)) { cont.resumeWithException(IllegalArgumentException("Network consent is required")); return@suspendCancellableCoroutine }
        val req = Request.Builder().url(url)
            .header("User-Agent", "Mozilla/5.0 (Linux; Android 8.0) AppleWebKit/537.36 Chrome/120.0 Mobile Safari/537.36 MNNChat")
            .header("Accept", "text/html,application/xhtml+xml,text/plain;q=0.9").header("Accept-Language", "zh-CN,zh;q=0.9,en;q=0.8").get().build()
        val call = client.newCall(req); cont.invokeOnCancellation { call.cancel() }
        call.enqueue(object : Callback {
            override fun onFailure(call: Call, e: IOException) { if (cont.isActive) cont.resumeWithException(IOException("Page request failed")) }
            override fun onResponse(call: Call, response: Response) {
                try { val res = readResponse(response, url, consentRevision) { cont.isActive }; if (cont.isActive) cont.resume(res) }
                catch (t: Throwable) { if (cont.isActive) cont.resumeWithException(t) }
            }
        })
    }

    internal fun readResponse(response: Response, url: HttpUrl, consentRevision: Long, isActive: () -> Boolean): HttpResult = response.use {
        require(consent.canUseNetwork(consentRevision)) { "Network consent was revoked" }
        if (it.code in setOf(301, 302, 303, 307, 308)) {
            val loc = it.header("Location") ?: throw IOException("Redirect has no location")
            return@use HttpResult.Redirect((url.resolve(loc) ?: throw IOException("Invalid redirect")).toString())
        }
        if (!it.isSuccessful) throw IOException("HTTP ${it.code}")
        val body = it.body ?: throw IOException("Empty page"); val type = body.contentType()
        val html = type?.type == "text" && type.subtype == "html" || type?.type == "application" && type.subtype == "xhtml+xml"
        require(html || (type?.type == "text" && type.subtype == "plain")) { "Unsupported page content type" }
        require(body.contentLength() <= MAX_RESPONSE_BYTES) { "Page response too large" }
        val bytes = ByteArrayOutputStream()
        body.byteStream().use { stream ->
            val buf = ByteArray(8192); var total = 0
            while (true) {
                if (!isActive() || !consent.canUseNetwork(consentRevision)) throw IOException("Request cancelled")
                val n = stream.read(buf); if (n < 0) break
                total += n; require(total <= MAX_RESPONSE_BYTES) { "Page response too large" }; bytes.write(buf, 0, n)
            }
        }
        HttpResult.Page(AgentFetchedPage(url.toString(), bytes.toString((type?.charset(StandardCharsets.UTF_8) ?: StandardCharsets.UTF_8).name()), html))
    }

    companion object { const val MAX_RESPONSE_BYTES = 512 * 1024 }
}

object AgentCalculator {
    const val MAX_LENGTH = 512; private const val MAX_DEPTH = 32
    private val replacements = listOf("\\times" to "*", "\\cdot" to "*", "\\div" to "/", "\\left" to "", "\\right" to "",
        "\\(" to "", "\\)" to "", "\\*" to "*", "×" to "*", "✕" to "*", "÷" to "/", "（" to "(", "）" to ")", "−" to "-", "－" to "-", "＋" to "+", "**" to "^", "π" to "pi")
    fun evaluate(expression: String): Double {
        require(expression.length in 1..MAX_LENGTH) { "Empty or oversized expression" }
        val norm = normalize(expression); require(norm.length in 1..MAX_LENGTH) { "Invalid expression" }
        return Parser(norm).parse()
    }
    fun normalize(expression: String): String {
        val text = replacements.fold(expression) { acc, (f, t) -> acc.replace(f, t) }
            .replace(Regex("\\\\frac\\{([^{}]*)\\}\\{([^{}]*)\\}"), "(($1)/($2))").replace(Regex("(?<=\\d),(?=\\d{3}\\b)"), "").trim()
        return if (text.endsWith("=")) text.dropLast(1).trim() else text
    }
    fun format(value: Double): String {
        require(value.isFinite()) { "Non-finite result" }
        return if (value == 0.0) "0" else BigDecimal.valueOf(value).round(MathContext(15, RoundingMode.HALF_UP)).stripTrailingZeros().toPlainString()
    }
    fun observation(expression: String): String = try { "[CALC_RESULT]\nexpression: ${normalize(expression)}\nresult: ${format(evaluate(expression))}" }
        catch (e: IllegalArgumentException) { "[CALC_ERROR] ${e.message ?: "Invalid arithmetic"}. Use plain arithmetic only." }
    fun correctArithmetic(text: String) = text
    fun repairArithmeticAnswers(text: String) = text
    private class Parser(private val text: String) {
        private var index = 0; private var depth = 0
        fun parse(): Double = finite(expression().also { require(peek() == null) { "Unexpected token" } })
        private fun finite(v: Double) = v.also { require(it.isFinite()) { "Non-finite result or division by zero" } }
        private fun peek(): Char? { while (index < text.length && text[index].isWhitespace()) index++; return text.getOrNull(index) }
        private fun nested(block: () -> Double): Double { require(++depth <= MAX_DEPTH) { "Expression too deeply nested" }; return try { block() } finally { depth-- } }
        private fun expression(): Double {
            var v = term(); while (peek() == '+' || peek() == '-') { val op = text[index++]; val r = term(); v = finite(if (op == '+') v + r else v - r) }; return v
        }
        private fun term(): Double {
            var v = unary(); while (peek() in listOf('*', '/', '%')) { val op = text[index++]; val r = unary(); v = finite(when (op) { '*' -> v * r; '/' -> v / r; else -> v % r }) }; return v
        }
        private fun power(): Double = nested { val b = primary(); if (peek() == '^') { index++; finite(b.pow(unary())) } else b }
        private fun unary(): Double = nested { when (peek()) { '-' -> { index++; -unary() }; '+' -> { index++; unary() }; else -> power() } }
        private fun primary(): Double {
            val ch = peek() ?: throw IllegalArgumentException("Expression ends too early")
            if (ch == '(') { index++; val v = nested { expression() }; require(peek() == ')') { "Missing closing parenthesis" }; index++; return percent(v) }
            if (ch in '0'..'9' || ch == '.') {
                val start = index; while (index < text.length && (text[index] in '0'..'9' || text[index] == '.')) index++
                if (text.getOrNull(index) in listOf('e', 'E') && text.getOrNull(index + 1)?.let { it in '0'..'9' || it in "+-" } == true) {
                    index++; if (text.getOrNull(index) in listOf('+', '-')) index++; while (index < text.length && text[index] in '0'..'9') index++
                }
                return percent(finite(text.substring(start, index).toDoubleOrNull() ?: throw IllegalArgumentException("Invalid number")))
            }
            if (ch in 'a'..'z' || ch in 'A'..'Z') {
                val start = index; while (index < text.length && text[index].isLetter()) index++
                val name = text.substring(start, index).lowercase(Locale.ROOT)
                if (name == "pi") return percent(Math.PI); if (name == "e") return percent(Math.E)
                require(name in setOf("sqrt", "abs", "round", "floor", "ceil", "ln", "log")) { "Unknown function" }
                require(peek() == '(') { "Missing function argument" }; index++
                val a = nested { expression() }; require(peek() == ')') { "Missing closing parenthesis" }; index++
                val v = when (name) { "sqrt" -> sqrt(a); "abs" -> abs(a); "round" -> if (a >= 0) floor(a + 0.5) else ceil(a - 0.5); "floor" -> floor(a); "ceil" -> ceil(a); "ln" -> ln(a); else -> log10(a) }
                return percent(finite(v))
            }
            throw IllegalArgumentException("Unexpected token")
        }
        private fun percent(value: Double): Double {
            if (peek() != '%') return value
            var look = index + 1; while (look < text.length && text[look].isWhitespace()) look++
            val next = text.getOrNull(look); if (next != null && (next in '0'..'9' || next == '(' || next == '.' || next.isLetter())) return value
            index++; return value / 100
        }
    }
}
