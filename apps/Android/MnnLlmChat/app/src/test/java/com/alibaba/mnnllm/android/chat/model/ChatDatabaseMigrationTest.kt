package com.alibaba.mnnllm.android.chat.model

import android.content.Context
import android.database.sqlite.SQLiteDatabase
import androidx.test.core.app.ApplicationProvider
import org.junit.*
import org.junit.Assert.*
import org.junit.runner.RunWith
import org.robolectric.RobolectricTestRunner

@RunWith(RobolectricTestRunner::class)
class ChatDatabaseMigrationTest {
    private val context: Context get() = ApplicationProvider.getApplicationContext()
    @Before fun setUp() { context.deleteDatabase("chat.db") }
    @After fun tearDown() { context.deleteDatabase("chat.db") }

    private fun columns(db: SQLiteDatabase, table: String) = db.rawQuery("PRAGMA table_info($table)", null).use { c ->
        buildSet { while (c.moveToNext()) add(c.getString(1)) }
    }

    @Test
    fun `v8 upgrades in place preserving rows and fresh db has new columns`() {
        val path = context.getDatabasePath("chat.db").apply { parentFile?.mkdirs() }
        SQLiteDatabase.openOrCreateDatabase(path, null).use { db ->
            db.execSQL("CREATE TABLE Session (sessionId TEXT PRIMARY KEY, modelId TEXT, name TEXT, lastChatTime INTEGER DEFAULT 0)")
            db.execSQL("CREATE TABLE ChatData (_id INTEGER PRIMARY KEY AUTOINCREMENT, sessionId TEXT, time TEXT, type INTEGER, text TEXT, imageUri TEXT, audioUri TEXT, audioDuration REAL, videoUri TEXT, displayText TEXT, reserve1 TEXT, reserve2 TEXT, thinkingText TEXT, thinkingFinishedTime INTEGER)")
            db.execSQL("CREATE TABLE DownloadHistory (modelId TEXT PRIMARY KEY, downloadTime INTEGER, modelPath TEXT, modelType TEXT DEFAULT 'LLM')")
            db.execSQL("INSERT INTO Session (sessionId, modelId, name) VALUES ('s1', 'm1', 'old')")
            db.execSQL("INSERT INTO ChatData (sessionId, type, text) VALUES ('s1', 2, 'hello')")
            db.version = 8
        }
        ChatDatabaseHelper(context).writableDatabase.use { db ->
            assertEquals(9, db.version)
            assertTrue("benchmarkInfo" in columns(db, "ChatData"))
            assertTrue(columns(db, "Session").containsAll(listOf("contextSummary", "contextSummaryAnchorId")))
            db.rawQuery("SELECT text FROM ChatData WHERE sessionId='s1'", null).use { assertTrue(it.moveToFirst()); assertEquals("hello", it.getString(0)) }
        }
        context.deleteDatabase("chat.db")
        ChatDatabaseHelper(context).writableDatabase.use { db ->
            assertTrue("benchmarkInfo" in columns(db, "ChatData") && "contextSummary" in columns(db, "Session"))
        }
    }
}
