package io.github.kazeevn.cosyvoice

/** The synthesis engine (src/main/cpp/engine.h). */
internal object Native {
    fun interface Sink {
        /** 24 kHz mono, in order, on the thread that called [speak]; returns whether to go on. */
        fun audio(samples: ShortArray): Boolean
    }

    fun interface Check {
        /** Whether to go on. */
        fun go(): Boolean
    }

    init {
        System.loadLibrary("cosyvoice")
    }

    external fun create(
        libDir: String, cacheDir: String, names: Array<String>, fds: IntArray, offsets: LongArray, sizes: LongArray,
        threads: Int, poll: Int, prefix: Boolean,
    ): Long

    external fun destroy(engine: Long)

    /** Makes the running [speak] or [render] return early; from any thread. */
    external fun cancel(engine: Long)

    /** Returns first audio, total, LLM, flow, vocoder, audio duration (ms); speech tokens; flow windows. */
    external fun speak(
        engine: Long, system: IntArray, segments: Array<IntArray>, voice: ByteArray,
        steps: Int, seed: Int, promptLlm: Boolean, speed: Float, sink: Sink,
    ): DoubleArray

    /** The first half of [speak]: the speech tokens. One text can be here while another one is in [render]. */
    external fun generate(
        engine: Long, system: IntArray, segments: Array<IntArray>, voice: ByteArray, seed: Int, promptLlm: Boolean, check: Check,
    ): IntArray

    /** The second half, for audio that is only used once it is complete. Returns the same as [speak]. */
    external fun render(engine: Long, tokens: IntArray, voice: ByteArray, steps: Int, sink: Sink): DoubleArray
}
