package com.alibaba.mnnllm.android.llm

// Outcome of the pre-send context budget check; codes match native mls::ContextAction.
enum class ContextAction(val code: Int) {
    SEND(0), COMPRESS(1), TOO_LONG(2);
    companion object { fun fromCode(code: Int) = entries.firstOrNull { it.code == code } ?: SEND }
}

data class ContextCheck(val tokens: Int, val budget: Int, val limit: Int, val action: ContextAction) {
    companion object { val NONE = ContextCheck(0, 0, 0, ContextAction.SEND) }
}
data class ContextCompression(val success: Boolean, val summary: String, val keptUserTurns: Int)
data class ContextLimits(val limit: Int, val modelMax: Int)

// Chat session with a token budget; all methods except cancelContextWork run on a worker thread.
interface ContextAwareSession {
    var contextSummary: String?
    var contextAnchorId: Long
    fun checkContext(prompt: String): ContextCheck
    fun compressContext(): ContextCompression
    fun countContextTokens(): Int
    fun contextLimits(): ContextLimits
    fun cancelContextWork()
}
