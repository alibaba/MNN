package com.alibaba.mnnllm.android.chat

import android.util.Log
import com.alibaba.mnnllm.android.chat.model.*
import com.alibaba.mnnllm.android.llm.*
import kotlinx.coroutines.flow.*
import java.util.Locale

data class ContextUsageState(val tokens: Int = 0, val limit: Int = 0, val modelMax: Int = 0, val compressing: Boolean = false) {
    val visible: Boolean get() = limit > 0
    val nearlyFull: Boolean get() = limit > 0 && tokens * 5 >= limit * 4
}

enum class ContextNotice { TRUNCATED, COMPRESSED }

interface ContextSummaryStore {
    fun load(sessionId: String): StoredContextSummary?
    fun save(sessionId: String, summary: String, anchorId: Long)
    fun clear(sessionId: String)
    fun userMessageIds(sessionId: String): List<Long>
}

class ChatDataContextStore(private val dm: ChatDataManager) : ContextSummaryStore {
    override fun load(sessionId: String) = dm.getContextSummary(sessionId)
    override fun save(sessionId: String, summary: String, anchorId: Long) = dm.setContextSummary(sessionId, summary, anchorId)
    override fun clear(sessionId: String) = dm.setContextSummary(sessionId, null, -1L)
    override fun userMessageIds(sessionId: String) = dm.getUserMessageIds(sessionId)
}

// Manages stored context summaries, auto-compression and usage indicator state.
class ChatContextManager(private val store: ContextSummaryStore) {
    private val _usage = MutableStateFlow(ContextUsageState())
    val usage: StateFlow<ContextUsageState> = _usage.asStateFlow()
    private val _notices = MutableSharedFlow<ContextNotice>(extraBufferCapacity = 4)
    val notices: SharedFlow<ContextNotice> = _notices
    @Volatile private var truncationNoticeShown = false
    // Written only after the turn runs; anchorId == -1 defers anchoring to the next turn.
    private data class PendingSummary(val sessionId: String, val summary: String, val anchorId: Long)
    @Volatile private var pendingSummary: PendingSummary? = null

    fun restore(sessionId: String?, history: List<ChatDataItem>?): StoredContextSummary? {
        if (sessionId.isNullOrEmpty() || history.isNullOrEmpty()) return null
        val stored = store.load(sessionId) ?: return null
        if (history.none { it.dbId == stored.anchorId }) { store.clear(sessionId); return null }
        return stored
    }

    fun apply(session: ContextAwareSession, restored: StoredContextSummary?) {
        session.contextSummary = restored?.summary; session.contextAnchorId = restored?.anchorId ?: -1L
    }

    fun check(session: ContextAwareSession, prompt: String): ContextCheck = try { session.checkContext(prompt) }
        catch (e: Exception) { Log.e(TAG, "Context check failed", e); ContextCheck.NONE }

    fun compressIfNeeded(session: ContextAwareSession, sessionId: String?, check: ContextCheck, pendingUserRowId: Long = -1L) {
        if (check.action != ContextAction.COMPRESS || sessionId.isNullOrEmpty()) return
        _usage.update { it.copy(compressing = true) }
        try {
            val res = session.compressContext()
            if (!res.success || res.summary.isEmpty()) return
            val anchor = anchorFor(store.userMessageIds(sessionId), res.keptUserTurns, pendingUserRowId)
                ?: (-1L).takeIf { res.keptUserTurns == 0 }
            pendingSummary = anchor?.let { PendingSummary(sessionId, res.summary, it) }
            _notices.tryEmit(ContextNotice.COMPRESSED)
        } catch (e: Exception) { Log.e(TAG, "Context compression failed", e) }
        finally { _usage.update { it.copy(compressing = false) } }
    }

    fun onTurnFinished(result: Map<String, Any>, pendingUserRowId: Long = -1L) {
        flushPendingSummary(result["message"] == ChatPresenter.CONTEXT_TOO_LONG, pendingUserRowId)
        val limit = (result["context_limit"] as? Number)?.toInt() ?: return
        val tokens = (result["context_tokens"] as? Number)?.toInt()
        _usage.update { it.copy(tokens = tokens ?: it.tokens, limit = limit, compressing = false) }
        if (result["context_truncated"] == true && !truncationNoticeShown) {
            truncationNoticeShown = true; _notices.tryEmit(ContextNotice.TRUNCATED)
        }
    }

    fun refresh(session: ContextAwareSession) {
        try {
            val limits = session.contextLimits(); val tokens = session.countContextTokens()
            _usage.update { it.copy(tokens = tokens, limit = limits.limit, modelMax = limits.modelMax) }
        } catch (e: Exception) { Log.e(TAG, "Context refresh failed", e) }
    }

    private fun flushPendingSummary(rejected: Boolean, pendingUserRowId: Long) {
        val pending = pendingSummary ?: return
        when {
            rejected && pending.anchorId == pendingUserRowId -> pendingSummary = pending.copy(anchorId = -1L)
            pending.anchorId >= 0 -> { store.save(pending.sessionId, pending.summary, pending.anchorId); pendingSummary = null }
            !rejected && pendingUserRowId >= 0 -> { store.save(pending.sessionId, pending.summary, pendingUserRowId); pendingSummary = null }
        }
    }

    fun onConversationReset() {
        pendingSummary = null; truncationNoticeShown = false
        _usage.update { it.copy(tokens = 0, compressing = false) }
    }

    companion object {
        private const val TAG = "ChatContextManager"
        fun anchorFor(userIds: List<Long>, keptUserTurns: Int, pendingUserRowId: Long = -1L): Long? {
            if (keptUserTurns == 0) return pendingUserRowId.takeIf { it >= 0 && it in userIds }
            val consumed = if (pendingUserRowId >= 0) userIds.filter { it != pendingUserRowId } else userIds
            return if (keptUserTurns in 0..consumed.size) consumed[consumed.size - keptUserTurns] else null
        }
    }
}

object ContextUsageFormat {
    fun tokens(count: Int): String = when {
        count < 1000 -> count.coerceAtLeast(0).toString()
        count % 1024 == 0 || count / 1024.0 >= 100 -> String.format(Locale.US, "%dK", Math.round(count / 1024.0))
        else -> String.format(Locale.US, "%.1fK", count / 1024.0)
    }
}
