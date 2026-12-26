// AssistantSelectTextTest.kt - MNN Android chat selection regression tests.
// Copyright (c) 2026 MNN contributors. All rights reserved.
package com.alibaba.mnnllm.android.chat.chatlist

import android.view.LayoutInflater
import android.widget.FrameLayout
import android.widget.ScrollView
import android.widget.TextView
import androidx.appcompat.app.AppCompatActivity
import com.alibaba.mnnllm.android.R
import com.alibaba.mnnllm.android.chat.SelectTextActivity
import com.alibaba.mnnllm.android.chat.model.ChatDataItem
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test
import org.junit.runner.RunWith
import org.robolectric.Robolectric
import org.robolectric.RobolectricTestRunner
import org.robolectric.Shadows.shadowOf
import org.robolectric.annotation.Config

@RunWith(RobolectricTestRunner::class)
@Config(sdk = [34])
class AssistantSelectTextTest {
    @Test
    fun selectingTextFromThinkingIncludesThinkingAndAnswer() {
        assertEquals("Thoughts\n\nAnswer", selectedContent("Thoughts\n", "Answer"))
    }

    @Test
    fun selectingTextWithoutThinkingKeepsTheAnswer() {
        assertEquals("Answer", selectedContent(null, "Answer"))
    }

    @Test
    fun selectingTextFromThinkingOnlyKeepsTheThoughts() {
        assertEquals("Thoughts", selectedContent("Thoughts", ""))
    }

    private fun selectedContent(thinkingText: String?, answer: String): String? {
        val activity = Robolectric.buildActivity(AppCompatActivity::class.java).setup().get()
        activity.setTheme(R.style.AppTheme)
        val root = FrameLayout(activity)
        activity.setContentView(root)
        val itemView = LayoutInflater.from(activity).inflate(R.layout.item_holder_assistant, root, true)
        val holder = ChatViewHolders.AssistantViewHolder(root.getChildAt(0))
        val data = ChatDataItem(ChatViewHolders.ASSISTANT).apply {
            this.thinkingText = thinkingText
            displayText = answer
        }
        holder.bind(data, "Qwen", null)
        val anchor = itemView.findViewById<android.view.View>(
            if (thinkingText.isNullOrEmpty()) R.id.tv_chat_text else R.id.tv_chat_thinking
        )
        holder.onLongClick(anchor)
        val popup = shadowOf(activity.application).latestPopupWindow
        popup.contentView.findViewById<TextView>(R.id.assistant_text_select).performClick()
        val intent = shadowOf(activity).nextStartedActivity
        val selectionActivity = Robolectric.buildActivity(SelectTextActivity::class.java, intent).setup().get()
        val contentView = selectionActivity.findViewById<TextView>(R.id.tvSelectContent)
        assertTrue(contentView.isTextSelectable)
        assertTrue(contentView.parent is ScrollView)
        return contentView.text.toString()
    }
}
