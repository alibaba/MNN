package com.alibaba.mnnllm.android.chat.chatlist

import android.os.Looper
import android.text.Spanned
import android.view.LayoutInflater
import android.widget.FrameLayout
import android.widget.HorizontalScrollView
import android.widget.TextView
import androidx.appcompat.app.AppCompatActivity
import com.alibaba.mnnllm.android.R
import com.alibaba.mnnllm.android.chat.model.ChatDataItem
import org.junit.Assert.assertTrue
import org.junit.Test
import org.junit.runner.RunWith
import org.robolectric.Robolectric
import org.robolectric.RobolectricTestRunner
import org.robolectric.annotation.Config
import org.robolectric.Shadows.shadowOf

@RunWith(RobolectricTestRunner::class)
@Config(sdk = [34])
class AssistantMarkdownTableRenderTest {

    @Test
    fun `assistant markdown should render gfm tables with table spans`() {
        val activity = Robolectric.buildActivity(AppCompatActivity::class.java).setup().get()
        activity.setTheme(R.style.AppTheme)
        val itemView = LayoutInflater.from(activity)
            .inflate(R.layout.item_holder_assistant, FrameLayout(activity), false)
        val holder = ChatViewHolders.AssistantViewHolder(itemView)
        val data = ChatDataItem(ChatViewHolders.ASSISTANT).apply {
            displayText = """
                | Model | Params |
                | --- | --- |
                | Qwen3 30B-A3B | 30B |
                | GPT-OSS 20B | 20B |
            """.trimIndent()
        }

        holder.bind(data, "Qwen", null)
        shadowOf(Looper.getMainLooper()).idle()

        val chatText = itemView.findViewById<MarkdownMessageView>(R.id.tv_chat_text)
        val tableScroll = chatText.getChildAt(0) as HorizontalScrollView
        val tableView = tableScroll.getChildAt(0) as android.widget.LinearLayout
        val cells = (0 until tableView.childCount).flatMap { rowIdx ->
            val row = tableView.getChildAt(rowIdx) as android.widget.LinearLayout
            (0 until row.childCount).map { colIdx -> (row.getChildAt(colIdx) as TextView).text.toString() }
        }
        assertTrue("Expected 3 rows, got ${tableView.childCount}", tableView.childCount == 3)
        listOf("Model", "Params", "Qwen3 30B-A3B", "30B", "GPT-OSS 20B", "20B").forEach { expected ->
            assertTrue("Missing cell '$expected' in $cells", cells.any { it.contains(expected) })
        }
    }

    @Test
    fun `assistant fenced code should render in a horizontal scroll view`() {
        val activity = Robolectric.buildActivity(AppCompatActivity::class.java).setup().get()
        activity.setTheme(R.style.AppTheme)
        val itemView = LayoutInflater.from(activity)
            .inflate(R.layout.item_holder_assistant, FrameLayout(activity), false)
        val holder = ChatViewHolders.AssistantViewHolder(itemView)
        val data = ChatDataItem(ChatViewHolders.ASSISTANT).apply {
            displayText = """
                Before

                ```kotlin
                val result = thisIsAnIntentionallyLongFunctionNameForHorizontalScrolling()
                ```

                After
            """.trimIndent()
        }

        holder.bind(data, "Qwen", null)

        val chatText = itemView.findViewById<MarkdownMessageView>(R.id.tv_chat_text)
        val codeBlock = chatText.getChildAt(1) as HorizontalScrollView
        val codeText = codeBlock.getChildAt(0) as TextView

        assertTrue(codeBlock.isHorizontalScrollBarEnabled)
        assertTrue(codeText.text.contains("thisIsAnIntentionallyLongFunctionName"))
    }
}
