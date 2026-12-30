package com.alibaba.mnnllm.android.chat.agent

import android.content.*
import android.database.sqlite.*
import kotlinx.coroutines.*
import kotlinx.coroutines.flow.*
import kotlinx.coroutines.sync.*
import java.time.Instant
import java.util.Locale

data class AgentConsentState(val enabled: Boolean = false, val networkAllowed: Boolean = false, val persistenceAllowed: Boolean = false, val revision: Long = 0)
class AgentConsentController(private val dispatcher: CoroutineDispatcher = Dispatchers.IO) {
    private val lock = Any(); private val mutableState = MutableStateFlow(AgentConsentState())
    val state: StateFlow<AgentConsentState> = mutableState.asStateFlow()
    suspend fun confirmEnable(networkAllowed: Boolean = true, persistenceAllowed: Boolean = true): AgentConsentState = withContext(dispatcher) {
        val ctx = currentCoroutineContext()
        synchronized(lock) { ctx.ensureActive(); AgentConsentState(true, networkAllowed, persistenceAllowed, mutableState.value.revision + 1).also { mutableState.value = it } }
    }
    suspend fun disable() = withContext(dispatcher) {
        val ctx = currentCoroutineContext()
        synchronized(lock) { ctx.ensureActive(); mutableState.value = AgentConsentState(revision = mutableState.value.revision + 1) }
    }
    fun isCurrent(revision: Long) = state.value.let { it.enabled && it.revision == revision }
    fun canUseNetwork(revision: Long) = state.value.let { it.enabled && it.revision == revision && it.networkAllowed }
    fun canPersist(revision: Long) = state.value.let { it.enabled && it.revision == revision && it.persistenceAllowed }
    internal fun <T> withPermit(revision: Long, persistence: Boolean, block: () -> T): T? = synchronized(lock) {
        if (!isCurrent(revision) || (persistence && !state.value.persistenceAllowed)) null else block()
    }
}
object AgentInputPolicy {
    private val memoryPrefixes = listOf("请记住", "记住", "记一下", "请记得", "记得", "remember that", "remember")
    private val procedureMarkers = listOf("保存技能", "记住步骤", "记住流程", "保存流程", "save skill", "remember these steps", "save procedure")
    private val storageDenials = listOf("不要记住", "不要保存", "不要记忆", "别记住", "别保存", "不需要记住", "don't remember", "do not remember", "don't save", "do not save")
    private val fillers = listOf("请帮我", "帮我", "帮忙", "麻烦", "请你", "请", "联网", "上网", "网上", "搜索一下", "搜一下", "搜索", "查一下", "查一查", "查查", "查询", "看一下", "看下", "告诉我", "一下", "能不能", "可以")
    private val englishFillers = setOf("what", "is", "it", "the", "a", "an", "of", "for", "to", "in", "and", "does", "do", "how", "about", "are", "which", "who", "me", "please", "search", "find", "look", "up")
    fun explicitMemory(request: String): String? {
        val t = request.trim(); val p = memoryPrefixes.firstOrNull { t.startsWith(it, ignoreCase = true) } ?: return null
        return t.drop(p.length).trim(' ', '\n', '\t', '：', ':', '，', ',', '。', '.').takeIf { it.length >= 2 }?.take(AgentStoreLimits.MAX_MEMORY_LENGTH)
    }
    private fun normalized(text: String) = text.trim().lowercase(Locale.ROOT).replace(Regex("\\s+"), " ")
    fun memoryIsGrounded(content: String, request: String) = normalized(content).let { t ->
        t.length >= 2 && storageDenials.none { request.contains(it, ignoreCase = true) } && normalized(request).contains(t)
    }
    fun skillIsGrounded(skill: AgentSkill, request: String) =
        procedureMarkers.any { request.contains(it, ignoreCase = true) } && skill.name.isNotBlank() &&
            memoryIsGrounded(skill.actionTemplate, request) && skill.triggers.isNotEmpty() &&
            skill.triggers.all { val kw = normalized(it); kw.isNotEmpty() && normalized(request).contains(kw) }
    fun coreSearchQuery(request: String) = fillers.fold(request.take(2048)) { acc, f -> acc.replace(f, " ") }
        .replace(Regex("https?://\\S+", RegexOption.IGNORE_CASE), " ").replace(Regex("[^\\p{L}\\p{N}\\s_.-]"), " ")
        .split(Regex("\\s+")).filter { it.isNotBlank() && it.lowercase(Locale.ROOT) !in englishFillers }.joinToString(" ").take(80).trim()
    fun privateSearchQuery(modelQuery: String, request: String): String {
        val q = modelQuery.trim(); val src = normalized(request)
        val tokens = q.split(Regex("[^\\p{L}\\p{N}_.-]+")).filter { it.isNotBlank() }
        val srcTokens = src.split(Regex("[^\\p{L}\\p{N}_.-]+"))
        val grounded = tokens.isNotEmpty() && tokens.all { t -> val w = t.lowercase(Locale.ROOT); if (w.any { it.code in 0x3400..0x9fff }) w.length >= 2 && src.contains(w) else w in srcTokens }
        return if (grounded && q.length <= 80 && !q.contains(Regex("https?://|@", RegexOption.IGNORE_CASE))) q else coreSearchQuery(request)
    }
    fun resultNumber(value: String): Int? = value.trim(' ', '[', ']', '(', ')', '#', '结', '果', '第', '条', '.', '。')
        .takeIf { it.isNotEmpty() && it.all { ch -> ch in '0'..'9' } }?.toIntOrNull()?.takeIf { it > 0 }
}

data class AgentMemory(val content: String, val category: String, val updatedAt: Long)
data class AgentSkill(val name: String, val triggers: List<String>, val actionTemplate: String, val updatedAt: Long = 0)
data class AgentStoredStep(val kind: AgentStepKind, val tool: String, val title: String, val status: AgentStepStatus) {
    companion object {
        fun from(step: AgentStep): AgentStoredStep {
            val tool = when (step.kind) {
                AgentStepKind.PREPARING -> "preparing_tool"; AgentStepKind.TIME -> "get_current_time"
                AgentStepKind.CALCULATOR -> "calculator"; AgentStepKind.SEARCH -> "web_search"
                AgentStepKind.READ_PAGE -> "read_webpage"; AgentStepKind.MEMORY -> "save_memory"
                AgentStepKind.SKILL -> "save_skill"; AgentStepKind.OTHER -> "unknown_tool"
            }
            return AgentStoredStep(step.kind, tool, tool, step.status)
        }
    }
}
data class AgentToolStepRecord(val assistantId: Long, val time: String, val phase: AgentPhase, val steps: List<AgentStoredStep>)

object AgentStoreLimits {
    const val MAX_MEMORIES = 30; const val MAX_SKILLS = 30
    const val MAX_MEMORY_LENGTH = 168; const val MAX_SKILL_LENGTH = 350
    const val MAX_NAME_LENGTH = 64; const val MAX_TRIGGERS = 8
    fun memory(content: String): String = content.trim().take(MAX_MEMORY_LENGTH).also {
        require(it.isNotEmpty() && it.none { ch -> ch.code < 32 && ch != '\n' && ch != '\t' }) { "Invalid memory" }
    }
    fun skill(skill: AgentSkill): AgentSkill {
        val name = skill.name.trim().take(MAX_NAME_LENGTH); val action = skill.actionTemplate.trim().take(MAX_SKILL_LENGTH)
        require(name.isNotEmpty() && action.isNotEmpty() && (name + action).none { it.code < 32 && it != '\n' && it != '\t' }) { "Invalid skill" }
        return skill.copy(name = name, actionTemplate = action, triggers = skill.triggers
            .map { it.trim().replace(Regex("[\\r\\n\\t]"), " ").take(MAX_NAME_LENGTH) }.filter { it.isNotEmpty() }.distinct().take(MAX_TRIGGERS))
    }
}

interface AgentStore {
    suspend fun isAgentSession(sessionId: String): Boolean
    suspend fun setAgentSession(sessionId: String, enabled: Boolean, consentRevision: Long): Boolean
    suspend fun allMemories(): List<AgentMemory>
    suspend fun allSkills(): List<AgentSkill>
    suspend fun saveMemory(content: String, category: String, consentRevision: Long): Boolean
    suspend fun saveSkill(skill: AgentSkill, consentRevision: Long): Boolean
    suspend fun deleteMemory(content: String)
    suspend fun deleteSkill(name: String)
    suspend fun clearMemories()
    suspend fun clearSkills()
    suspend fun clearAll()
    suspend fun saveToolSteps(sessionId: String, record: AgentToolStepRecord, consentRevision: Long): Boolean = false
    suspend fun toolStepsForSession(sessionId: String): List<AgentToolStepRecord> = emptyList()
    suspend fun clearToolSteps(sessionId: String) {}
}

class SqliteAgentStore(
    context: Context,
    private val consent: AgentConsentController,
    databaseName: String = "agent.sqlite3",
    private val dispatcher: CoroutineDispatcher = Dispatchers.IO,
    private val now: () -> Long = System::currentTimeMillis,
) : AgentStore {
    private val helper = Helper(context.applicationContext, databaseName)
    private val mutex = Mutex()

    private suspend fun <T> read(block: (SQLiteDatabase) -> T): T = withContext(dispatcher) {
        mutex.withLock { currentCoroutineContext().ensureActive(); block(helper.readableDatabase) }
    }

    private suspend fun write(consentRevision: Long? = null, persistence: Boolean = true, block: (SQLiteDatabase) -> Unit): Boolean =
        withContext(dispatcher) {
            mutex.withLock {
                val job = currentCoroutineContext().apply { ensureActive() }
                if (consentRevision != null && (!consent.isCurrent(consentRevision) || persistence && !consent.canPersist(consentRevision))) return@withLock false
                val db = helper.writableDatabase
                val op = {
                    job.ensureActive(); db.beginTransaction()
                    try { block(db); job.ensureActive(); db.setTransactionSuccessful() } finally { db.endTransaction() }
                    true
                }
                if (consentRevision == null) op() else consent.withPermit(consentRevision, persistence, op) ?: false
            }
        }

    override suspend fun isAgentSession(sessionId: String): Boolean = read { isSessionPresent(it, sessionId) }

    override suspend fun setAgentSession(sessionId: String, enabled: Boolean, consentRevision: Long): Boolean {
        require(sessionId.isNotBlank() && sessionId.length <= 256)
        return write(if (enabled) consentRevision else null, persistence = false) { db ->
            if (enabled) db.insertWithOnConflict("agentSessions", null, ContentValues().apply { put("historyId", sessionId) },
                SQLiteDatabase.CONFLICT_IGNORE).also { check(it != -1L || isSessionPresent(db, sessionId)) }
            else db.delete("agentSessions", "historyId=?", arrayOf(sessionId))
        }
    }

    private fun isSessionPresent(db: SQLiteDatabase, id: String) =
        db.rawQuery("SELECT 1 FROM agentSessions WHERE historyId=?", arrayOf(id)).use { it.moveToFirst() }

    override suspend fun allMemories(): List<AgentMemory> = read { db ->
        db.rawQuery("SELECT content,category,updatedAt FROM agentMemories ORDER BY updatedAt DESC,rowid DESC LIMIT ?",
            arrayOf(AgentStoreLimits.MAX_MEMORIES.toString())).use { c ->
            buildList { while (c.moveToNext()) add(AgentMemory(c.getString(0), c.getString(1), c.getLong(2))) }
        }
    }

    override suspend fun allSkills(): List<AgentSkill> = read { db ->
        db.rawQuery("SELECT name,triggers,actionTemplate,updatedAt FROM agentSkills ORDER BY updatedAt DESC,rowid DESC LIMIT ?",
            arrayOf(AgentStoreLimits.MAX_SKILLS.toString())).use { c ->
            buildList { while (c.moveToNext()) add(AgentSkill(c.getString(0), c.getString(1).split('\n').filter { it.isNotEmpty() }, c.getString(2), c.getLong(3))) }
        }
    }

    override suspend fun saveMemory(content: String, category: String, consentRevision: Long): Boolean {
        val text = AgentStoreLimits.memory(content)
        return write(consentRevision) { db ->
            val v = ContentValues().apply { put("content", text); put("category", category.trim().take(32).ifEmpty { "general" }); put("updatedAt", now()) }
            check(db.insertWithOnConflict("agentMemories", null, v, SQLiteDatabase.CONFLICT_REPLACE) != -1L)
            db.execSQL("DELETE FROM agentMemories WHERE rowid NOT IN (SELECT rowid FROM agentMemories ORDER BY updatedAt DESC,rowid DESC LIMIT ?)", arrayOf(AgentStoreLimits.MAX_MEMORIES))
        }
    }

    override suspend fun saveSkill(skill: AgentSkill, consentRevision: Long): Boolean {
        val b = AgentStoreLimits.skill(skill)
        return write(consentRevision) { db ->
            val v = ContentValues().apply { put("name", b.name); put("triggers", b.triggers.joinToString("\n")); put("actionTemplate", b.actionTemplate); put("updatedAt", now()) }
            check(db.insertWithOnConflict("agentSkills", null, v, SQLiteDatabase.CONFLICT_REPLACE) != -1L)
            db.execSQL("DELETE FROM agentSkills WHERE rowid NOT IN (SELECT rowid FROM agentSkills ORDER BY updatedAt DESC,rowid DESC LIMIT ?)", arrayOf(AgentStoreLimits.MAX_SKILLS))
        }
    }

    override suspend fun deleteMemory(content: String) { write { it.delete("agentMemories", "content=?", arrayOf(content)) } }
    override suspend fun deleteSkill(name: String) { write { it.delete("agentSkills", "name=?", arrayOf(name)) } }
    override suspend fun clearMemories() { write { it.delete("agentMemories", null, null) } }
    override suspend fun clearSkills() { write { it.delete("agentSkills", null, null) } }
    override suspend fun clearAll() { write { db -> db.delete("agentMemories", null, null); db.delete("agentSkills", null, null) } }

    override suspend fun saveToolSteps(sessionId: String, record: AgentToolStepRecord, consentRevision: Long): Boolean {
        require(sessionId.isNotBlank() && sessionId.length <= 256 && record.assistantId >= -1 && record.time.length <= 64)
        Instant.parse(record.time)
        require(record.phase in setOf(AgentPhase.COMPLETED, AgentPhase.CANCELLED, AgentPhase.FAILED))
        val steps = record.steps.take(64).map { s ->
            AgentStoredStep.from(AgentStep(0, s.kind, "", status = s.status)).copy(status = if (s.status != AgentStepStatus.RUNNING) s.status
                else if (record.phase == AgentPhase.CANCELLED) AgentStepStatus.CANCELLED else AgentStepStatus.FAILED)
        }
        return write(consentRevision, persistence = false) { db ->
            db.delete("agentToolSteps", "historyId=? AND turnTime=?", arrayOf(sessionId, record.time))
            steps.forEachIndexed { idx, s ->
                val v = ContentValues().apply {
                    put("historyId", sessionId); put("assistantId", record.assistantId); put("turnTime", record.time)
                    put("stepIndex", idx); put("phase", record.phase.name); put("kind", s.kind.name)
                    put("tool", s.tool); put("title", s.title); put("status", s.status.name)
                }
                check(db.insertOrThrow("agentToolSteps", null, v) != -1L)
            }
        }
    }

    override suspend fun toolStepsForSession(sessionId: String): List<AgentToolStepRecord> = read { db ->
        db.rawQuery("SELECT assistantId,turnTime,phase,kind,tool,title,status FROM agentToolSteps WHERE historyId=? ORDER BY turnTime,stepIndex", arrayOf(sessionId)).use { c ->
            val turns = linkedMapOf<String, AgentToolStepRecord>()
            while (c.moveToNext()) {
                val phase = AgentPhase.entries.firstOrNull { it.name == c.getString(2) } ?: continue
                val kind = AgentStepKind.entries.firstOrNull { it.name == c.getString(3) } ?: continue
                val status = AgentStepStatus.entries.firstOrNull { it.name == c.getString(6) } ?: continue
                val step = AgentStoredStep.from(AgentStep(0, kind, "", status = status))
                if (step.tool != c.getString(4) || step.title != c.getString(5)) continue
                val time = c.getString(1)
                val turn = turns[time] ?: AgentToolStepRecord(c.getLong(0), time, phase, emptyList())
                turns[time] = turn.copy(steps = turn.steps + step)
            }
            turns.values.toList()
        }
    }

    override suspend fun clearToolSteps(sessionId: String) { write { it.delete("agentToolSteps", "historyId=?", arrayOf(sessionId)) } }
    suspend fun close() = withContext(dispatcher) { mutex.withLock { helper.close() } }

    private class Helper(context: Context, name: String) : SQLiteOpenHelper(context, name, null, 2) {
        override fun onCreate(db: SQLiteDatabase) {
            db.execSQL("CREATE TABLE agentSessions(historyId TEXT PRIMARY KEY NOT NULL)")
            db.execSQL("CREATE TABLE agentMemories(content TEXT PRIMARY KEY NOT NULL,category TEXT NOT NULL,updatedAt INTEGER NOT NULL)")
            db.execSQL("CREATE TABLE agentSkills(name TEXT PRIMARY KEY NOT NULL,triggers TEXT NOT NULL,actionTemplate TEXT NOT NULL,updatedAt INTEGER NOT NULL)")
            createToolSteps(db)
        }
        private fun createToolSteps(db: SQLiteDatabase) = db.execSQL(
            "CREATE TABLE IF NOT EXISTS agentToolSteps(historyId TEXT NOT NULL,assistantId INTEGER NOT NULL,turnTime TEXT NOT NULL,stepIndex INTEGER NOT NULL,phase TEXT NOT NULL,kind TEXT NOT NULL,tool TEXT NOT NULL,title TEXT NOT NULL,status TEXT NOT NULL,PRIMARY KEY(historyId,turnTime,stepIndex))"
        )
        override fun onUpgrade(db: SQLiteDatabase, oldVersion: Int, newVersion: Int) {
            check(oldVersion == 1 && newVersion == 2) { "Unsupported agent database upgrade $oldVersion to $newVersion" }
            createToolSteps(db)
        }
    }
}
