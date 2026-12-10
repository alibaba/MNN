package com.alibaba.mnnllm.android.llm

import com.alibaba.mnnllm.android.chat.chatlist.ChatViewHolders
import com.alibaba.mnnllm.android.chat.model.ChatDataItem

// Normalizes stored history into alternating user/assistant strings for native history rebuild.
object NativeHistory {
    fun alternate(items: List<ChatDataItem>): List<String> {
        val result = ArrayList<String>(items.size)
        var expectUser = true
        for (item in items) {
            val text = item.text ?: continue
            when (item.type) {
                ChatViewHolders.USER -> { if (!expectUser) result.add(""); result.add(text); expectUser = false }
                ChatViewHolders.ASSISTANT -> if (!expectUser) { result.add(text); expectUser = true }
            }
        }
        return result
    }
}
