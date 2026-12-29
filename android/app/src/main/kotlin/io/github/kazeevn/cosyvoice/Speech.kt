package io.github.kazeevn.cosyvoice

import android.content.Context
import android.icu.text.MessageFormat
import android.os.SystemClock
import android.util.Log
import io.github.kazeevn.cosyvoice.text.Script
import io.github.kazeevn.cosyvoice.text.Tokenizer
import java.io.FileInputStream
import java.nio.channels.FileChannel
import java.util.Locale
import java.util.concurrent.Executors
import java.util.concurrent.Future
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow

/** Only changed by instrumentation, before the service starts. */
internal object Tuning {
    var threads = 4
}

/** What to say and how. [style]: an instruction such as "Говори шёпотом", or blank. */
data class Request(
    val text: String,
    val voice: VoiceInfo,
    val language: String = Languages.detect(text),
    val style: String = "",
    val steps: Int = Settings.DEFAULT_STEPS,
    val speed: Float = 1f,
    val seed: Int = 0,
)

data class Stats(val firstAudioMs: Double, val totalMs: Double, val llmMs: Double, val flowMs: Double, val vocoderMs: Double, val audioMs: Double, val tokens: Int, val windows: Int)

/**
 * The process-wide engine: loaded once in the background, shared by the service, the provider and the UI. One request at
 * a time, except that [generate] and [render] can work on different ones.
 */
object Speech {
    enum class State { IDLE, LOADING, READY, FAILED }

    const val SAMPLE_RATE = 24000
    private const val TAG = "CosyVoice"
    private const val ASSETS = "cosyvoice"

    private class Loaded(val engine: Long, val tokenizer: Tokenizer, val script: Script)

    private val loader = Executors.newSingleThreadExecutor { Thread(it, "cosyvoice-loader") }
    private var future: Future<Loaded>? = null
    private val _state = MutableStateFlow(State.IDLE)
    val state: StateFlow<State> = _state
    @Volatile var loadMs = 0L
        private set

    // counts the cancellations: one that comes before its request reaches the engine isn't lost
    @Volatile private var cancellations = 0
    // what uses the sound half: SPEAKING, a Job or null. Native.cancel is only called while it is held.
    private var user: Any? = null
    private val userLock = Any()
    private val SPEAKING = Any()

    /** A request to [generate] and [render]. */
    class Job {
        @Volatile var cancelled = false
            internal set
    }

    /** What [generate] made of a request, for [render]. */
    class Draft internal constructor(internal val request: Request, internal val voice: ByteArray, internal val tokens: IntArray, internal val ms: Long)

    @Synchronized
    private fun loadAsync(context: Context): Future<Loaded> {
        future?.let { if (!(it.isDone && runCatching { it.get() }.isFailure)) return it }
        val app = context.applicationContext
        _state.value = State.LOADING
        return loader.submit<Loaded> {
            try {
                load(app).also { _state.value = State.READY }
            } catch (e: Throwable) {
                Log.e(TAG, "loading failed", e)
                _state.value = State.FAILED
                throw e
            }
        }.also { future = it }
    }

    /** Starts loading unless loaded. */
    fun prepare(context: Context) {
        loadAsync(context)
    }

    private fun load(app: Context): Loaded {
        val t0 = SystemClock.elapsedRealtime()
        val names = arrayOf(
            "llm_prefill_gpu.tflite", "llm_decode_cpu.tflite", "speech_emb.bin", "text_emb.bin",
            "flow.bin", "dit_a.tflite", "dit_b.tflite", "f0.tflite", "hift.tflite", "hift.bin",
        )
        // compiled GPU programs, valid for this version of the app
        val cache = app.codeCacheDir.resolve("gpu").apply { mkdirs() }
        val files = names.map { app.assets.openFd("$ASSETS/$it") }
        val engine = try {
            Native.create(
                app.applicationInfo.nativeLibraryDir, cache.path, names,
                IntArray(names.size) { files[it].parcelFileDescriptor.fd },
                LongArray(names.size) { files[it].startOffset },
                LongArray(names.size) { files[it].length },
                Tuning.threads,
            )
        } finally {
            files.forEach { it.close() }
        }
        val tokenizer = app.assets.openFd("$ASSETS/tokenizer.bin").use { fd ->
            FileInputStream(fd.fileDescriptor).use { Tokenizer(it.channel.map(FileChannel.MapMode.READ_ONLY, fd.startOffset, fd.length)) }
        }
        loadMs = SystemClock.elapsedRealtime() - t0
        Log.i(TAG, "loaded in $loadMs ms")
        return Loaded(engine, tokenizer, Script(tokenizer, ::spell))
    }

    private fun spell(language: String, number: String): String =
        MessageFormat("{0,spellout}", Locale.forLanguageTag(language)).format(arrayOf<Any>(number.toDouble()))

    fun tokenize(context: Context, text: String): IntArray = loadAsync(context).get().tokenizer.encode(text)

    // Everything the language model needs to know, or null if there is nothing to say.
    private class Prompt(val system: IntArray, val segments: Array<IntArray>, val voice: ByteArray, val continues: Boolean)

    private fun prompt(context: Context, l: Loaded, r: Request): Prompt? {
        val segments = l.script.segments(r.text, r.language)
        if (segments.isEmpty()) return null
        val style = r.style.trim()
        val system = l.tokenizer.encode(if (style.isEmpty()) SYSTEM else "You are a helpful assistant. $style<|endofprompt|>")
        // The recording's text and speech are what the language model continues. With an instruction, or when the
        // languages differ (the accent would carry over), it only gets the text, and the voice comes from the flow model.
        val continues = style.isEmpty() && r.voice.language == r.language
        return Prompt(system, segments.toTypedArray(), r.voice.read(context), continues)
    }

    /** Blocks until everything is spoken, [sink] returns false or [cancel] is called. Returns null if there is nothing to say. */
    fun speak(context: Context, r: Request, sink: (ShortArray) -> Boolean): Stats? {
        val ticket = cancellations
        val l = loadAsync(context).get()
        val p = prompt(context, l, r) ?: return null
        synchronized(llmLock) {
            synchronized(soundLock) {
                if (ticket != cancellations) return null
                return using(SPEAKING) {
                    stats(Native.speak(l.engine, p.system, p.segments, p.voice, r.steps, r.seed, p.continues, r.speed) {
                        ticket == cancellations && sink(it)
                    })
                }
            }
        }
    }

    /**
     * The first half of [speak], for requests that are only used once complete; the request's speed is ignored. Returns
     * null if there is nothing to say or [job] is cancelled.
     */
    fun generate(context: Context, r: Request, job: Job): Draft? {
        val l = loadAsync(context).get()
        val p = prompt(context, l, r) ?: return null
        synchronized(llmLock) {
            if (job.cancelled) return null
            val t0 = SystemClock.elapsedRealtime()
            val tokens = Native.generate(l.engine, p.system, p.segments, p.voice, r.seed, p.continues) { !job.cancelled }
            return if (job.cancelled) null else Draft(r, p.voice, tokens, SystemClock.elapsedRealtime() - t0)
        }
    }

    /** The second half: blocks until everything is spoken, [sink] returns false or [job] is cancelled. */
    fun render(context: Context, draft: Draft, job: Job, sink: (ShortArray) -> Boolean) {
        val l = loadAsync(context).get()
        synchronized(soundLock) {
            if (job.cancelled) return
            using(job) {
                val s = Native.render(l.engine, draft.tokens, draft.voice, draft.request.steps) { !job.cancelled && sink(it) }
                s[2] = draft.ms.toDouble()
                stats(s)
            }
        }
    }

    private inline fun <T> using(who: Any, block: () -> T): T {
        synchronized(userLock) { user = who }
        try {
            return block()
        } finally {
            synchronized(userLock) { user = null }
        }
    }

    private fun stats(s: DoubleArray) = Stats(s[0], s[1], s[2], s[3], s[4], s[5], s[6].toInt(), s[7].toInt()).also {
        Log.i(TAG, "%.1f s of speech in %.1f s (first after %.1f s; LLM %.1f, flow %.1f in %d windows, vocoder %.1f)".format(
            it.audioMs / 1e3, it.totalMs / 1e3, it.firstAudioMs / 1e3, it.llmMs / 1e3, it.flowMs / 1e3, it.windows, it.vocoderMs / 1e3))
    }

    // the language model, and the other two stages; whoever needs both takes them in this order
    private val llmLock = Any()
    private val soundLock = Any()

    /** Stops [speak]. */
    fun cancel() {
        cancellations++
        stop(SPEAKING)
    }

    fun cancel(job: Job) {
        job.cancelled = true
        stop(job)
    }

    private fun stop(who: Any) = synchronized(userLock) {
        if (user === who) future?.let { Native.cancel(it.get().engine) }
    }

    private const val SYSTEM = "You are a helpful assistant.<|endofprompt|>"
}
