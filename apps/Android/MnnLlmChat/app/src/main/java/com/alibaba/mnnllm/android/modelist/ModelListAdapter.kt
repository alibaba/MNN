// Created by ruoyi.sjd on 2024/12/25.
// Copyright (c) 2024 Alibaba Group Holding Limited All rights reserved.
package com.alibaba.mnnllm.android.modelist

import android.util.Log
import android.view.LayoutInflater
import android.view.View
import android.view.ViewGroup
import androidx.recyclerview.widget.DiffUtil
import androidx.recyclerview.widget.RecyclerView
import com.alibaba.mls.api.ModelItem
import com.alibaba.mls.api.download.DownloadInfo
import com.alibaba.mls.api.download.DownloadState
import com.alibaba.mls.api.download.ModelDownloadManager
import com.alibaba.mnnllm.android.R
import com.alibaba.mnnllm.android.model.Modality
import com.alibaba.mnnllm.android.model.ModelUtils
import kotlinx.coroutines.*
import java.util.Locale

class ModelListAdapter(private val items: MutableList<ModelItemWrapper>) :
    RecyclerView.Adapter<RecyclerView.ViewHolder>() {
    var initialized = false
    private var isLoading = true  // Track loading state to prevent empty view flash
    private var filteredItems: List<ModelItemWrapper> = items.toList()
    // Single main-thread snapshot backing RecyclerView reads so async filtering never desyncs itemCount.
    private var displayedItems: List<ModelItemWrapper> = items.toList()
    private var modelListListener: ModelItemListener? = null
    
    // Use HashMap for O(1) lookups instead of iterating through all holders
    private val modelItemHoldersMap: MutableMap<String, ModelItemHolder> = HashMap()
    private val modelItemHolders: MutableSet<ModelItemHolder> = HashSet()
    
    private var filterQuery: String = ""
    private var filterQueryMap = mutableMapOf("query" to "", "vendor" to "", "modality" to "", "download" to "-1")
    private var emptyView: View? = null
    
    // Coroutine scope for async filtering
    private val adapterScope = CoroutineScope(Dispatchers.Main + SupervisorJob())
    private var filterJob: Job? = null

    // Pin toggle event callback
    interface OnPinToggleListener {
        fun onPinToggle(modelId: String, isPinned: Boolean)
    }
    
    private var onPinToggleListener: OnPinToggleListener? = null
    
    fun setOnPinToggleListener(listener: OnPinToggleListener?) {
        this.onPinToggleListener = listener
    }

    fun setModelListListener(modelListListener: ModelItemListener?) {
        this.modelListListener = modelListListener
    }

    override fun onCreateViewHolder(parent: ViewGroup, viewType: Int): RecyclerView.ViewHolder {
        val view =
            LayoutInflater.from(parent.context).inflate(R.layout.recycle_item_model, parent, false)
        
        // Create a wrapped listener to handle pin events
        val wrappedListener = object : ModelItemListener {
            override fun onItemClicked(modelItem: ModelItem) {
                modelListListener?.onItemClicked(modelItem)
            }
            
            override fun onItemLongClicked(modelItem: ModelItem): Boolean {
                val modelId = modelItem.modelId ?: return false
                val modelWrapper = items.find { it.modelItem.modelId == modelId }
                if (modelWrapper != null) {
                    val newPinState = !modelWrapper.isPinned
                    onPinToggleListener?.onPinToggle(modelId, newPinState)
                    return true
                }
                return false
            }
            
            override fun onItemDeleted(modelItem: ModelItem) {
                modelListListener?.onItemDeleted(modelItem)
            }
            
            override fun onItemUpdate(modelItem: ModelItem) {
                modelListListener?.onItemUpdate(modelItem)
            }
        }
        
        val holder = ModelItemHolder(view, wrappedListener)
        modelItemHolders.add(holder)
        return holder
    }

    override fun onBindViewHolder(holder: RecyclerView.ViewHolder, position: Int) {
        val modelWrapper = getItems()[position]
        val modelItemHolder = holder as ModelItemHolder
        
        // Register holder in map for fast lookups
        modelWrapper.modelItem.modelId?.let { modelId ->
            modelItemHoldersMap[modelId] = modelItemHolder
        }
        
        modelItemHolder.bind(modelWrapper)
    }
    
    override fun onBindViewHolder(holder: RecyclerView.ViewHolder, position: Int, payloads: MutableList<Any>) {
        if (payloads.isNotEmpty()) {
            val payload = payloads[0]
            if (payload is DownloadInfo) {
                // Handle progress update
                val modelItemHolder = holder as ModelItemHolder
                modelItemHolder.updateProgress(payload)
            } else {
                // Since all models are downloaded, we can do simpler updates
                val modelWrapper = getItems()[position]
                val modelItemHolder = holder as ModelItemHolder
                modelItemHolder.bind(modelWrapper) // Just rebind with new data
            }
        } else {
            super.onBindViewHolder(holder, position, payloads)
        }
    }
    
    override fun onViewRecycled(holder: RecyclerView.ViewHolder) {
        super.onViewRecycled(holder)
        // Remove from map when view is recycled
        val modelWrapper = holder.itemView.tag as? ModelItemWrapper
        modelWrapper?.modelItem?.modelId?.let { modelId ->
            modelItemHoldersMap.remove(modelId)
        }
    }

    override fun getItemCount(): Int {
        return getItems().size
    }

    fun updateItems(modelWrappers: List<ModelItemWrapper>) {
        filterJob?.cancel()
        val oldDisplayed = displayedItems
        val normalizedItems = deduplicateByModelId(modelWrappers)
        
        items.clear()
        items.addAll(normalizedItems)
        initialized = true
        isLoading = false  // Mark as no longer loading
        
        val newDisplayed = if (hasActiveFilters()) {
            applyFiltersToList(items, filterQueryMap)
        } else {
            items.toList()
        }
        filteredItems = newDisplayed
        displayedItems = newDisplayed
        
        val diffCallback = ModelWrapperDiffCallback(oldDisplayed, newDisplayed)
        val diffResult = DiffUtil.calculateDiff(diffCallback)
        diffResult.dispatchUpdatesTo(this)
        checkIfEmpty()
    }

    private fun deduplicateByModelId(modelWrappers: List<ModelItemWrapper>): List<ModelItemWrapper> {
        val seenModelIds = HashSet<String>()
        return modelWrappers.filter { wrapper ->
            val modelId = wrapper.modelItem.modelId
            if (modelId.isNullOrBlank()) {
                true
            } else {
                seenModelIds.add(modelId)
            }
        }
    }
    
    // Check if any filters are active
    private fun hasActiveFilters(): Boolean {
        return filterQueryMap.any { (key, value) -> 
            value.isNotEmpty() && value != "-1"
        }
    }

    fun updateItem(modelId: String) {
        val currentItems = getItems()
        var position = -1
        for (i in currentItems.indices) {
            if (currentItems[i].modelItem.modelId == modelId) {
                position = i
                break
            }
        }
        if (position >= 0) {
            notifyItemChanged(position)
        }
    }

    fun updateItemHasUpdate(modelId: String, hasUpdate: Boolean) {
        // Find the item in the original items list and displayed snapshot and update it
        for (i in items.indices) {
            if (items[i].modelItem.modelId == modelId) {
                items[i].hasUpdate = hasUpdate
                break
            }
        }
        for (i in displayedItems.indices) {
            if (displayedItems[i].modelItem.modelId == modelId) {
                displayedItems[i].hasUpdate = hasUpdate
                break
            }
        }
        
        // Update the item in the view
        updateItem(modelId)
    }

    /**
     * Update progress for a specific model when it's being updated
     */
    fun updateProgress(modelId: String, downloadInfo: DownloadInfo) {
        val currentItems = getItems()
        var position = -1
        for (i in currentItems.indices) {
            if (currentItems[i].modelItem.modelId == modelId) {
                position = i
                break
            }
        }
        if (position >= 0) {
            notifyItemChanged(position, downloadInfo)
        }
    }

    private fun getItems(): List<ModelItemWrapper> = displayedItems

    private fun applyFiltersToList(
        source: List<ModelItemWrapper>,
        queryMap: Map<String, String>
    ): List<ModelItemWrapper> {
        return source.filter { modelWrapper ->
            val modelItem = modelWrapper.modelItem
            val modelNameLowerCase = modelItem.modelName?.lowercase(Locale.getDefault()) ?: ""
            val modelId = modelItem.modelId.orEmpty()

            for ((key, value) in queryMap) {
                if (value.isEmpty() || value == "-1") {
                    continue
                }
                when (key) {
                    "vendor" -> {
                        val vendor = ModelUtils.getVendor(modelNameLowerCase)
                        if (vendor != value) {
                            return@filter false
                        }
                    }
                    "modality" -> {
                        if (!Modality.checkModality(modelId, value)) {
                            return@filter false
                        }
                    }
                    "download" -> {
                        if (value == "true") {
                            continue
                        }
                    }
                    else -> {
                        if (!modelNameLowerCase.contains(value.lowercase(Locale.getDefault()))) {
                            return@filter false
                        }
                    }
                }
            }
            true
        }
    }

    private fun filterItems() {
        // Don't filter if adapter hasn't been initialized with data yet
        if (!initialized) {
            Log.d(TAG, "filterItems: skipping filter - adapter not yet initialized")
            return
        }
        
        // Cancel previous filter job
        filterJob?.cancel()

        val sourceSnapshot = items.toList()
        val querySnapshot = filterQueryMap.toMap()
        
        // Perform filtering asynchronously without changing displayedItems until DiffUtil runs on main.
        filterJob = adapterScope.launch {
            val filtered = withContext(Dispatchers.Default) {
                if (querySnapshot.any { (_, value) -> value.isNotEmpty() && value != "-1" }) {
                    applyFiltersToList(sourceSnapshot, querySnapshot)
                } else {
                    sourceSnapshot
                }
            }
            
            // Back to main thread for UI updates
            if (isActive) {
                val oldDisplayed = displayedItems
                filteredItems = filtered
                displayedItems = filtered
                
                val diffCallback = ModelWrapperDiffCallback(oldDisplayed, filtered)
                val diffResult = DiffUtil.calculateDiff(diffCallback)
                diffResult.dispatchUpdatesTo(this@ModelListAdapter)
                
                checkIfEmpty()
            }
        }
    }

    fun unfilter() {
        filterJob?.cancel()
        
        val oldDisplayed = displayedItems
        
        // Clear all filters
        filterQueryMap.clear()
        filterQueryMap["query"] = ""
        filterQueryMap["vendor"] = ""
        filterQueryMap["modality"] = ""
        filterQueryMap["download"] = "-1"
        filterQuery = ""
        
        val newDisplayed = items.toList()
        filteredItems = newDisplayed
        displayedItems = newDisplayed
        
        val diffCallback = ModelWrapperDiffCallback(oldDisplayed, newDisplayed)
        val diffResult = DiffUtil.calculateDiff(diffCallback)
        diffResult.dispatchUpdatesTo(this)
        checkIfEmpty()
    }

    fun setFilter(filterQuery: String) {
        this.filterQuery = filterQuery
        this.filterQueryMap["query"] = filterQuery
        filterItems()
    }

    fun filterVendor(vendorFilter: String) {
        this.filterQueryMap["vendor"] = vendorFilter
        filterItems()
    }

    fun filterModality(modality: String) {
        this.filterQueryMap["modality"] = modality
        filterItems()
    }

    fun filterDownloadState(downloadState: String) {
        this.filterQueryMap["download"] = downloadState
        filterItems()
    }

    fun setEmptyView(emptyView: View) {
        this.emptyView = emptyView
    }

    private fun checkIfEmpty() {
        if (!initialized || isLoading) {
            return
        }
        if (emptyView != null) {
            emptyView?.visibility = if (itemCount == 0) View.VISIBLE else View.GONE
        }
    }
    
    // Clean up coroutines when adapter is destroyed
    fun onDestroy() {
        adapterScope.cancel()
        modelItemHoldersMap.clear()
        modelItemHolders.clear()
    }
    
    // DiffUtil callback for efficient list updates
    private class ModelWrapperDiffCallback(
        private val oldList: List<ModelItemWrapper>,
        private val newList: List<ModelItemWrapper>
    ) : DiffUtil.Callback() {
        
        override fun getOldListSize(): Int = oldList.size
        
        override fun getNewListSize(): Int = newList.size
        
        override fun areItemsTheSame(oldItemPosition: Int, newItemPosition: Int): Boolean {
            return oldList[oldItemPosition].modelItem.modelId == newList[newItemPosition].modelItem.modelId
        }
        
        override fun areContentsTheSame(oldItemPosition: Int, newItemPosition: Int): Boolean {
            val oldWrapper = oldList[oldItemPosition]
            val newWrapper = newList[newItemPosition]
            val oldItem = oldWrapper.modelItem
            val newItem = newWrapper.modelItem
            
            // Compare basic model properties including pin state
            return oldItem.modelId == newItem.modelId &&
                    oldItem.modelName == newItem.modelName &&
                    oldItem.isLocal == newItem.isLocal &&
                    oldItem.localPath == newItem.localPath &&
                    oldWrapper.downloadSize == newWrapper.downloadSize &&
                    oldWrapper.lastChatTime == newWrapper.lastChatTime &&
                    oldWrapper.downloadTime == newWrapper.downloadTime &&
                    oldWrapper.isPinned == newWrapper.isPinned && // Include pin state comparison
                    oldWrapper.hasUpdate == newWrapper.hasUpdate
        }
        
        override fun getChangePayload(oldItemPosition: Int, newItemPosition: Int): Any? {
            val oldWrapper = oldList[oldItemPosition]
            val newWrapper = newList[newItemPosition]
            val oldItem = oldWrapper.modelItem
            val newItem = newWrapper.modelItem
            
            if (oldItem.modelId != newItem.modelId) {
                return null // Different items, full rebind needed
            }
            
            // Create payload for specific changes to enable smooth animations
            return when {
                oldItem.modelName != newItem.modelName -> null // Full rebind needed
                oldWrapper.hasUpdate != newWrapper.hasUpdate -> null // Full rebind needed
                oldWrapper.isPinned != newWrapper.isPinned -> "PIN_STATE_UPDATE"
                oldWrapper.lastChatTime != newWrapper.lastChatTime -> "TIME_UPDATE"
                oldWrapper.downloadSize != newWrapper.downloadSize -> "SIZE_UPDATE"
                else -> "MINOR_UPDATE"
            }
        }
    }

    companion object {
        const val TAG = "ModelListAdapter"
    }

}
