package io.github.kazeevn.cosyvoice

import android.content.Context
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder
import org.json.JSONObject

/** A recording that the model imitates. [language]: ISO 639-1. */
data class VoiceInfo(val id: String, val name: String, val language: String, val builtIn: Boolean) {
    /** See voice_file.h. */
    fun read(context: Context): ByteArray =
        if (builtIn) context.assets.open("cosyvoice/voices/$id.voice").use { it.readBytes() } else Voices.file(context, id).readBytes()
}

object Voices {
    const val DEFAULT = "anastasia"

    /** Readers of LibriVox, public domain (see README.md). */
    val BUILT_IN = listOf(
        VoiceInfo("anastasia", "Анастасия", "ru", true),
        VoiceInfo("xenia", "Ксения", "ru", true),
        VoiceInfo("mark", "Марк", "ru", true),
        VoiceInfo("tovarisch", "Товарищ", "ru", true),
    )

    private fun dir(context: Context) = File(context.filesDir, "voices").apply { mkdirs() }

    fun file(context: Context, id: String) = File(dir(context), "$id.voice")

    fun all(context: Context): List<VoiceInfo> = BUILT_IN + dir(context).listFiles { f -> f.extension == "json" }.orEmpty().sortedBy { it.lastModified() }.mapNotNull { f ->
        runCatching { JSONObject(f.readText()).let { VoiceInfo(f.nameWithoutExtension, it.getString("name"), it.getString("language"), false) } }.getOrNull()
    }

    fun find(context: Context, id: String?): VoiceInfo = all(context).let { v -> v.firstOrNull { it.id == id } ?: v.first() }

    fun add(context: Context, name: String, language: String, data: ByteArray): VoiceInfo {
        val id = "my" + System.currentTimeMillis()
        file(context, id).writeBytes(data)
        // the description comes last: without it the voice doesn't exist
        File(dir(context), "$id.json").writeText(JSONObject().put("name", name).put("language", language).toString())
        return VoiceInfo(id, name, language, false)
    }

    fun delete(context: Context, voice: VoiceInfo) {
        if (voice.builtIn) return
        File(dir(context), "${voice.id}.json").delete()
        file(context, voice.id).delete()
    }

    fun pack(text: IntArray, speech: IntArray, speaker: FloatArray, mel: FloatArray): ByteArray {
        require(speaker.size == 192 && mel.size == speech.size * 2 * 80)
        val b = ByteBuffer.allocate(12 + 4 * (text.size + speech.size + speaker.size + mel.size)).order(ByteOrder.LITTLE_ENDIAN)
        b.put("CV3V".toByteArray()).putInt(text.size).putInt(speech.size)
        text.forEach(b::putInt)
        speech.forEach(b::putInt)
        speaker.forEach(b::putFloat)
        mel.forEach(b::putFloat)
        return b.array()
    }
}
