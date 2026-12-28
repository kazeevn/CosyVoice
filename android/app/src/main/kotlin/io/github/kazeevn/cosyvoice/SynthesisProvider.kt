package io.github.kazeevn.cosyvoice

import android.content.ContentProvider
import android.content.ContentValues
import android.content.res.AssetFileDescriptor
import android.database.Cursor
import android.net.Uri
import android.os.Bundle
import android.os.CancellationSignal
import android.os.ParcelFileDescriptor
import android.util.Log
import java.io.BufferedOutputStream
import java.io.DataOutputStream
import java.io.IOException
import java.util.concurrent.ConcurrentHashMap
import java.util.concurrent.Executors

/**
 * Direct synthesis for apps that schedule playback themselves (Readest): text in, 24 kHz PCM out. Unlike the system
 * TTS API, the caller can ask for sentences ahead of playback. The same protocol as in the Kokoro TTS app, plus names
 * and languages; there are no word timings, the model doesn't give them.
 *
 * - `call("voices")` → `voices`, `names`, `languages` (String[]; every voice speaks every language), `default`
 *   (String), `sampleRate` (Int).
 * - `call("cancel", id)` stops request `id`.
 * - `openTypedAssetFile(content://AUTHORITY/synthesize, <any MIME type>, {text, voice, language, id})` returns a pipe of
 *   records (big-endian ints): `'A'` nbytes, then 16-bit little-endian mono PCM; `'E'`: done; `'X'` + UTF message:
 *   failed. A stream that ends without either was cut off. Closing the read end also cancels, at the next audio.
 *
 * Requests run one at a time, in arrival order. Style and quality are those set in the app; the speed is always 1.
 */
class SynthesisProvider : ContentProvider() {
    private class Job { @Volatile var cancelled = false }

    private val executor = Executors.newSingleThreadExecutor { Thread(it, "cosyvoice-synthesis") }
    private val jobs = ConcurrentHashMap<String, Job>()
    @Volatile private var speaking: Job? = null

    override fun onCreate() = true

    override fun call(method: String, arg: String?, extras: Bundle?): Bundle? = when (method) {
        // doesn't load the models
        "voices" -> Bundle().apply {
            val voices = Voices.all(context!!)
            putStringArray("voices", voices.map { it.id }.toTypedArray())
            putStringArray("names", voices.map { it.name }.toTypedArray())
            putStringArray("languages", Languages.LOCALES.map { it.toLanguageTag() }.toTypedArray())
            putString("default", Voices.find(context!!, Settings(context!!).voice).id)
            putInt("sampleRate", Speech.SAMPLE_RATE)
        }
        "cancel" -> {
            arg?.let { jobs[it] }?.let {
                it.cancelled = true
                // not what the app's own screen or another request may be saying
                if (speaking === it) Speech.cancel()
            }
            null
        }
        else -> null
    }

    override fun openTypedAssetFile(uri: Uri, mimeTypeFilter: String, opts: Bundle?, signal: CancellationSignal?): AssetFileDescriptor {
        val text = opts?.getString("text") ?: throw IllegalArgumentException("missing text")
        val voice = opts.getString("voice")
        val language = opts.getString("language")
        val id = opts.getString("id")
        val job = Job()
        if (id != null) jobs[id] = job
        val (read, write) = ParcelFileDescriptor.createPipe()
        executor.execute {
            try {
                DataOutputStream(BufferedOutputStream(ParcelFileDescriptor.AutoCloseOutputStream(write))).use {
                    if (!job.cancelled) speak(it, text, voice, language, job)
                }
            } catch (e: IOException) {
                Log.d(TAG, "reader went away: ${e.message}")
            } finally {
                if (id != null) jobs.remove(id, job)
            }
        }
        return AssetFileDescriptor(read, 0, AssetFileDescriptor.UNKNOWN_LENGTH)
    }

    private fun speak(out: DataOutputStream, text: String, voice: String?, language: String?, job: Job) {
        val context = context!!
        val settings = Settings(context)
        val latin = language?.let { Languages.find(it.substringBefore('-')) }?.language ?: "en"
        val request = Request(
            text, Voices.find(context, voice ?: settings.voice),
            // a Russian or Chinese sentence stays one whatever language the app asked for
            language = Languages.detect(text, latin), style = settings.style, steps = settings.steps,
        )
        val cancellations = Speech.cancellations
        speaking = job
        try {
            Speech.speak(context, request) { pcm ->
                val bytes = pcm.toBytes()
                out.writeByte('A'.code)
                out.writeInt(bytes.size)
                out.write(bytes)
                out.flush()
                !job.cancelled
            }
        } catch (e: IOException) {
            throw e
        } catch (e: Throwable) {
            Log.e(TAG, "synthesis failed", e)
            fail(out, e.message ?: e.javaClass.simpleName)
            return
        } finally {
            speaking = null
        }
        if (job.cancelled) return
        // stopped by someone else, e.g. on the app's screen: what was written may be only a part
        if (Speech.cancellations != cancellations) return fail(out, "interrupted")
        out.writeByte('E'.code)
        out.flush()
    }

    private fun fail(out: DataOutputStream, message: String) {
        out.writeByte('X'.code)
        out.writeUTF(message)
        out.flush()
    }

    override fun getType(uri: Uri): String? = null
    override fun query(uri: Uri, p: Array<out String>?, s: String?, a: Array<out String>?, o: String?): Cursor? = null
    override fun insert(uri: Uri, values: ContentValues?): Uri? = null
    override fun delete(uri: Uri, s: String?, a: Array<out String>?) = 0
    override fun update(uri: Uri, values: ContentValues?, s: String?, a: Array<out String>?) = 0

    private companion object {
        const val TAG = "CosyVoice"
    }
}
