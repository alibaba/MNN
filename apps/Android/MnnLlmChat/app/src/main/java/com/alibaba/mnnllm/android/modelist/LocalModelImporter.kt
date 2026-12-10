package com.alibaba.mnnllm.android.modelist

import android.content.Context
import android.net.Uri
import android.util.Log
import androidx.documentfile.provider.DocumentFile
import java.io.File

// Copies SAF-picked model folders into app-private storage so MNN can load weights via plain file IO.
object LocalModelImporter {
    private const val TAG = "LocalModelImporter"
    private const val BUFFER_SIZE = 1 shl 16
    private const val ENTRY_CONFIG = "config.json"

    data class Progress(val modelName: String, val fileName: String, val copiedBytes: Long, val totalBytes: Long)
    data class Result(val importedPaths: List<String>, val failedNames: List<String>) {
        val isEmpty: Boolean get() = importedPaths.isEmpty() && failedNames.isEmpty()
    }

    fun findModelDirs(context: Context, treeUri: Uri): List<DocumentFile> {
        val root = DocumentFile.fromTreeUri(context, treeUri)?.takeIf { it.isDirectory } ?: return emptyList()
        return if (root.isModelDir()) listOf(root) else root.listFiles().filter { it.isDirectory && it.isModelDir() }
    }

    fun import(context: Context, treeUri: Uri, onProgress: (Progress) -> Unit): Result {
        val destRoot = LocalModelsProvider.importedModelsDir(context)
        val rootPrefix = destRoot.canonicalPath + File.separator
        val imported = mutableListOf<String>()
        val failed = mutableListOf<String>()
        findModelDirs(context, treeUri).forEach { modelDir ->
            val name = modelDir.name
            val dest = if (isSafeName(name)) File(destRoot, name!!) else null
            if (dest == null || !dest.canonicalPath.startsWith(rootPrefix)) {
                failed.add(name ?: modelDir.uri.toString())
                return@forEach
            }
            dest.deleteRecursively()
            if (copyTree(context, modelDir, dest, name!!, onProgress) && File(dest, ENTRY_CONFIG).isFile) {
                imported.add(dest.absolutePath)
            } else {
                dest.deleteRecursively(); failed.add(name)
            }
        }
        return Result(imported, failed)
    }

    internal fun isSafeName(name: String?): Boolean =
        !name.isNullOrBlank() && name != "." && name != ".." && '/' !in name && '\\' !in name && '\u0000' !in name

    private fun DocumentFile.isModelDir(): Boolean = findFile(ENTRY_CONFIG)?.isFile == true

    private fun copyTree(context: Context, src: DocumentFile, dest: File, modelName: String, onProgress: (Progress) -> Unit): Boolean {
        if (src.isFile) return copyFile(context, src, dest, modelName, onProgress)
        if (!dest.exists() && !dest.mkdirs()) return false
        val prefix = dest.canonicalPath + File.separator
        return src.listFiles().fold(true) { ok, child ->
            val name = child.name
            val target = if (isSafeName(name)) File(dest, name!!) else null
            if (target != null && target.canonicalPath.startsWith(prefix)) copyTree(context, child, target, modelName, onProgress) && ok else false
        }
    }

    private fun copyFile(context: Context, src: DocumentFile, dest: File, modelName: String, onProgress: (Progress) -> Unit): Boolean = try {
        val total = src.length()
        dest.parentFile?.mkdirs()
        val input = context.contentResolver.openInputStream(src.uri) ?: return false
        input.use { from ->
            dest.outputStream().use { to ->
                val buf = ByteArray(BUFFER_SIZE); var copied = 0L
                while (true) {
                    val n = from.read(buf); if (n <= 0) break
                    to.write(buf, 0, n); copied += n
                    onProgress(Progress(modelName, dest.name, copied, total))
                }
            }
        }
        true
    } catch (e: Exception) {
        Log.e(TAG, "Failed to copy ${src.name} to ${dest.absolutePath}", e)
        dest.delete(); false
    }
}
