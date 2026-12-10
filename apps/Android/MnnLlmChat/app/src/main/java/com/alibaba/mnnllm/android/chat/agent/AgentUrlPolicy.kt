package com.alibaba.mnnllm.android.chat.agent

import okhttp3.*
import okhttp3.HttpUrl.Companion.toHttpUrlOrNull
import java.net.*
import java.util.Locale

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
