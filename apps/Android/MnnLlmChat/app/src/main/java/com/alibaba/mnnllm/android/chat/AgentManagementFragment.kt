package com.alibaba.mnnllm.android.chat

import android.app.Dialog
import android.content.Context
import android.os.Bundle
import android.text.*
import android.util.TypedValue
import android.view.View
import android.widget.*
import androidx.appcompat.app.AlertDialog
import androidx.fragment.app.DialogFragment
import androidx.lifecycle.lifecycleScope
import com.alibaba.mnnllm.android.R
import com.alibaba.mnnllm.android.chat.agent.*
import com.google.android.material.button.MaterialButton
import com.google.android.material.color.MaterialColors
import com.google.android.material.dialog.MaterialAlertDialogBuilder
import kotlinx.coroutines.*

class AgentManagementFragment : DialogFragment() {
    private val consent = AgentConsentController()
    private lateinit var store: SqliteAgentStore; private lateinit var root: View
    private lateinit var memoriesColumn: LinearLayout; private lateinit var skillsColumn: LinearLayout
    private lateinit var toolHistorySection: LinearLayout; private lateinit var toolHistoryColumn: LinearLayout
    private lateinit var clearToolHistoryButton: MaterialButton
    private var busy = false; private var childDialog: AlertDialog? = null

    override fun onCreateDialog(savedInstanceState: Bundle?): Dialog {
        store = SqliteAgentStore(requireContext(), consent)
        root = layoutInflater.inflate(R.layout.dialog_agent_manage, null)
        memoriesColumn = root.findViewById(R.id.ll_agent_memories); skillsColumn = root.findViewById(R.id.ll_agent_skills)
        toolHistorySection = root.findViewById(R.id.section_agent_tool_history); toolHistoryColumn = root.findViewById(R.id.ll_agent_tool_history)
        clearToolHistoryButton = root.findViewById(R.id.btn_agent_clear_tool_history)
        root.findViewById<MaterialButton>(R.id.btn_agent_add_skill).setOnClickListener { if (!busy) editSkill(null) }
        root.findViewById<MaterialButton>(R.id.btn_agent_clear_memories).setOnClickListener { if (!busy) confirmDelete(getString(R.string.agent_clear_memories)) { store.clearMemories() } }
        root.findViewById<MaterialButton>(R.id.btn_agent_clear_skills).setOnClickListener { if (!busy) confirmDelete(getString(R.string.agent_clear_skills)) { store.clearSkills() } }
        root.findViewById<MaterialButton>(R.id.btn_agent_clear_all).setOnClickListener { if (!busy) confirmDelete(getString(R.string.agent_clear_all)) { store.clearAll() } }
        clearToolHistoryButton.setOnClickListener {
            val sid = arguments?.getString(ARG_SESSION_ID) ?: return@setOnClickListener
            if (!busy) confirmDelete(getString(R.string.agent_clear_tool_history)) { store.clearToolSteps(sid) }
        }
        return MaterialAlertDialogBuilder(requireContext()).setTitle(R.string.agent_manage).setView(root).setPositiveButton(android.R.string.ok, null).create()
    }

    override fun onStart() { super.onStart(); reload() }

    private fun rowText(ctx: Context, text: String, onClick: (() -> Unit)? = null) = TextView(ctx).apply {
        this.text = text
        setTextAppearance(if (onClick != null) com.google.android.material.R.style.TextAppearance_Material3_BodyMedium
            else com.google.android.material.R.style.TextAppearance_Material3_BodySmall)
        setTextColor(MaterialColors.getColor(this, if (onClick != null) com.google.android.material.R.attr.colorOnSurface
            else com.google.android.material.R.attr.colorOnSurfaceVariant))
        val v = (10 * resources.displayMetrics.density).toInt()
        setPadding(0, v, 0, v)
        if (onClick != null) {
            val out = TypedValue()
            ctx.theme.resolveAttribute(android.R.attr.selectableItemBackground, out, true)
            setBackgroundResource(out.resourceId); isClickable = true; isFocusable = true
            setOnClickListener { if (!busy) onClick() }
        }
    }

    private fun <T> populate(ctx: Context, col: LinearLayout, items: List<T>, emptyRes: Int, label: (T) -> String, onClick: (T) -> Unit) {
        col.removeAllViews()
        if (items.isEmpty()) col.addView(rowText(ctx, getString(emptyRes)))
        else items.forEach { e -> col.addView(rowText(ctx, label(e)) { onClick(e) }) }
    }

    private fun reload() = operation {
        val memories = store.allMemories(); val skills = store.allSkills(); val sid = arguments?.getString(ARG_SESSION_ID)
        val history = sid?.let { store.toolStepsForSession(it) }.orEmpty()
        val ctx = context?.takeIf { isAdded } ?: return@operation
        populate(ctx, memoriesColumn, memories, R.string.agent_memory_empty, { it.content }, ::showMemory)
        populate(ctx, skillsColumn, skills, R.string.agent_skills_empty, { "${it.name}\n${it.actionTemplate}" }, ::showSkill)
        toolHistorySection.visibility = if (sid != null) View.VISIBLE else View.GONE
        if (sid != null) {
            val indexed = history.asReversed().mapIndexed { i, r -> getString(R.string.agent_tool_turn_label, history.size - i, r.time) to r }
            populate(ctx, toolHistoryColumn, indexed, R.string.agent_tool_history_empty, { it.first }) { (t, r) -> showToolRecord(t, r) }
            clearToolHistoryButton.isEnabled = history.isNotEmpty()
        }
        root.findViewById<MaterialButton>(R.id.btn_agent_clear_memories).isEnabled = memories.isNotEmpty()
        root.findViewById<MaterialButton>(R.id.btn_agent_clear_skills).isEnabled = skills.isNotEmpty()
        root.findViewById<MaterialButton>(R.id.btn_agent_clear_all).isEnabled = memories.isNotEmpty() || skills.isNotEmpty()
    }

    private fun showToolRecord(title: String, record: AgentToolStepRecord) {
        val ctx = context?.takeIf { isAdded } ?: return
        val text = record.steps.joinToString("\n\n") { "${getString(AgentStepUi.title(it.kind))} · ${getString(AgentStepUi.status(it.status))}\n${it.tool}" }
        childDialog = MaterialAlertDialogBuilder(ctx).setTitle(title).setMessage(text).setPositiveButton(android.R.string.ok, null).show()
    }

    private fun showMemory(memory: AgentMemory) {
        val ctx = context?.takeIf { isAdded && !busy } ?: return
        childDialog = MaterialAlertDialogBuilder(ctx).setTitle(R.string.agent_memories).setMessage(memory.content)
            .setNegativeButton(android.R.string.cancel, null)
            .setPositiveButton(R.string.agent_delete_item) { _, _ -> confirmDelete(memory.content) { store.deleteMemory(memory.content) } }.show()
    }

    private fun showSkill(skill: AgentSkill) {
        val ctx = context?.takeIf { isAdded && !busy } ?: return
        childDialog = MaterialAlertDialogBuilder(ctx).setTitle(skill.name)
            .setMessage(skill.triggers.joinToString(", ") + "\n\n" + skill.actionTemplate)
            .setNegativeButton(android.R.string.cancel, null)
            .setNeutralButton(R.string.agent_edit_skill) { _, _ -> editSkill(skill) }
            .setPositiveButton(R.string.agent_delete_item) { _, _ -> confirmDelete(skill.name) { store.deleteSkill(skill.name) } }.show()
    }

    private fun confirmDelete(title: String, delete: suspend () -> Unit) {
        val ctx = context?.takeIf { isAdded } ?: return
        childDialog = MaterialAlertDialogBuilder(ctx).setTitle(title).setMessage(R.string.agent_delete_notice)
            .setNegativeButton(android.R.string.cancel, null)
            .setPositiveButton(R.string.agent_delete_item) { _, _ -> operation { delete(); reloadAfterOperation() } }.show()
    }

    private fun input(ctx: Context, hint: Int, max: Int, text: String = "") = EditText(ctx).apply {
        setHint(hint); inputType = InputType.TYPE_CLASS_TEXT or InputType.TYPE_TEXT_FLAG_MULTI_LINE
        filters = arrayOf(InputFilter.LengthFilter(max)); setText(text)
    }

    private fun editSkill(existing: AgentSkill?) {
        val ctx = context?.takeIf { isAdded } ?: return
        val pad = (16 * resources.displayMetrics.density).toInt()
        val form = LinearLayout(ctx).apply { orientation = LinearLayout.VERTICAL; setPadding(pad, pad, pad, pad) }
        val name = input(ctx, R.string.agent_skill_name, AgentStoreLimits.MAX_NAME_LENGTH, existing?.name.orEmpty()).apply { isEnabled = existing == null }
        val triggers = input(ctx, R.string.agent_skill_triggers, 520, existing?.triggers?.joinToString(", ").orEmpty())
        val procedure = input(ctx, R.string.agent_skill_procedure, AgentStoreLimits.MAX_SKILL_LENGTH, existing?.actionTemplate.orEmpty())
        form.addView(TextView(ctx).apply { text = getString(R.string.agent_skill_text_notice); setTextIsSelectable(true); setPadding(0, 12, 0, 12) })
        form.addView(name); form.addView(triggers); form.addView(procedure)
        val editor = MaterialAlertDialogBuilder(ctx)
            .setTitle(if (existing == null) R.string.agent_add_skill else R.string.agent_edit_skill)
            .setView(ScrollView(ctx).apply { addView(form) })
            .setNegativeButton(android.R.string.cancel, null).setPositiveButton(R.string.agent_save_skill, null).create()
        editor.setOnShowListener {
            editor.getButton(AlertDialog.BUTTON_POSITIVE).setOnClickListener {
                val skill = try {
                    val kw = triggers.text.toString().split(',', '，', '\n').map { it.trim() }.filter { it.isNotBlank() }
                    require(kw.size in 1..AgentStoreLimits.MAX_TRIGGERS && kw.all { it.length <= AgentStoreLimits.MAX_NAME_LENGTH })
                    AgentStoreLimits.skill(AgentSkill(name.text.toString(), kw, procedure.text.toString()))
                } catch (_: IllegalArgumentException) { procedure.error = getString(R.string.agent_skill_invalid); return@setOnClickListener }
                operation {
                    if (existing == null && store.allSkills().any { it.name == skill.name }) { name.error = getString(R.string.agent_skill_exists); return@operation }
                    val grant = consent.confirmEnable(networkAllowed = false, persistenceAllowed = true)
                    try { check(store.saveSkill(skill, grant.revision)) } finally { consent.disable() }
                    editor.dismiss(); reloadAfterOperation()
                }
            }
        }
        childDialog = editor; editor.show()
    }

    private fun reloadAfterOperation() { root.post { if (isAdded) reload() } }

    private fun operation(block: suspend () -> Unit) {
        if (busy || !isAdded) return
        busy = true
        lifecycleScope.launch {
            try { block() }
            catch (e: CancellationException) { throw e }
            catch (_: Exception) { context?.let { Toast.makeText(it, R.string.agent_operation_failed, Toast.LENGTH_LONG).show() } }
            finally { busy = false }
        }
    }

    override fun onDestroy() {
        childDialog?.dismiss(); childDialog = null; super.onDestroy()
        if (::store.isInitialized) CoroutineScope(Dispatchers.IO + SupervisorJob()).launch {
            runCatching { consent.disable() }; runCatching { store.close() }
        }
    }

    companion object { const val TAG = "AgentManagement"; const val ARG_SESSION_ID = "agent_session_id" }
}

internal object AgentStepUi {
    fun title(kind: AgentStepKind) = when (kind) {
        AgentStepKind.PREPARING -> R.string.agent_tool_preparing; AgentStepKind.TIME -> R.string.agent_tool_time
        AgentStepKind.CALCULATOR -> R.string.agent_tool_calculator; AgentStepKind.SEARCH -> R.string.agent_tool_search
        AgentStepKind.READ_PAGE -> R.string.agent_tool_page; AgentStepKind.MEMORY -> R.string.agent_tool_memory
        AgentStepKind.SKILL -> R.string.agent_tool_skill; AgentStepKind.OTHER -> R.string.agent_tool_other
    }
    fun status(status: AgentStepStatus) = when (status) {
        AgentStepStatus.RUNNING -> R.string.agent_step_running; AgentStepStatus.DONE -> R.string.agent_step_done
        AgentStepStatus.FAILED -> R.string.agent_step_failed; AgentStepStatus.SKIPPED -> R.string.agent_step_skipped
        AgentStepStatus.CANCELLED -> R.string.agent_step_cancelled
    }
}
