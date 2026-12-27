package com.alibaba.mnnllm.android.modelist

import androidx.recyclerview.widget.RecyclerView
import com.alibaba.mls.api.ModelItem
import com.alibaba.mnnllm.android.model.Modality
import org.junit.Assert.assertEquals
import org.junit.Test
import org.junit.runner.RunWith
import org.robolectric.RobolectricTestRunner
import org.robolectric.annotation.Config

@RunWith(RobolectricTestRunner::class)
@Config(manifest = Config.NONE)
class ModelListAdapterDiffTest {

    @Test
    fun `updateItems dispatches remove when list shrinks without active filters`() {
        val initial = mutableListOf(
            wrapper("ModelScope/A"),
            wrapper("ModelScope/B"),
            wrapper("ModelScope/C")
        )
        val adapter = ModelListAdapter(initial)
        val observer = RecordingObserver()
        adapter.registerAdapterDataObserver(observer)

        adapter.updateItems(
            listOf(
                wrapper("ModelScope/A"),
                wrapper("ModelScope/B")
            )
        )

        assertEquals(2, adapter.itemCount)
        assertEquals(1, observer.removedCount)
    }

    @Test
    fun `updateItems deduplicates repeated model ids before diffing`() {
        val adapter = ModelListAdapter(mutableListOf())

        adapter.updateItems(
            listOf(
                wrapper("ModelScope/A"),
                wrapper("ModelScope/A"),
                wrapper("ModelScope/B")
            )
        )

        assertEquals(2, adapter.itemCount)
    }

    @Test
    fun `setFilter keeps itemCount unchanged until async diff dispatches`() {
        val adapter = ModelListAdapter(mutableListOf())
        adapter.updateItems(
            listOf(
                wrapper("ModelScope/A"),
                wrapper("ModelScope/B"),
                wrapper("ModelScope/C")
            )
        )

        adapter.setFilter("B")
        assertEquals(3, adapter.itemCount)

        adapter.unfilter()
        assertEquals(3, adapter.itemCount)
    }

    @Test
    fun `filterModality preserves mixed-case modelId and ignores -1 sentinel with active query`() {
        val mixedId = "ModelScope/MNN/MixedCase-MNN"
        val textId = "ModelScope/MNN/PlainText-MNN"
        val mixedWrapper = wrapper(mixedId).apply { modelItem.tags = listOf("Vision") }
        val textWrapper = wrapper(textId)
        @Suppress("UNCHECKED_CAST")
        val map = ModelListManager.getModelIdModelMap() as MutableMap<String, ModelItem>
        val previous = map.put(mixedId, mixedWrapper.modelItem)
        try {
            val adapter = ModelListAdapter(mutableListOf())
            adapter.filterModality(Modality.Visual)
            adapter.setFilter("MixedCase")
            adapter.updateItems(listOf(mixedWrapper, textWrapper))
            assertEquals(1, adapter.itemCount)

            adapter.filterModality("-1")
            adapter.updateItems(listOf(mixedWrapper, textWrapper))
            assertEquals(1, adapter.itemCount)
        } finally {
            if (previous == null) {
                map.remove(mixedId)
            } else {
                map[mixedId] = previous
            }
        }
    }

    private fun wrapper(modelId: String): ModelItemWrapper {
        return ModelItemWrapper(
            modelItem = ModelItem().apply {
                this.modelId = modelId
                this.modelName = modelId
            }
        )
    }

    private class RecordingObserver : RecyclerView.AdapterDataObserver() {
        var removedCount: Int = 0

        override fun onItemRangeRemoved(positionStart: Int, itemCount: Int) {
            removedCount += itemCount
        }
    }
}
