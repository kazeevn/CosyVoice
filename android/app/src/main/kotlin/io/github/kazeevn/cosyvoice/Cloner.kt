package io.github.kazeevn.cosyvoice

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import android.content.Context
import java.io.FileInputStream
import java.nio.FloatBuffer
import java.nio.IntBuffer
import java.nio.channels.FileChannel

/** Makes a voice from a recording: speech tokens, mel spectrogram and speaker embedding. */
object Cloner {
    /** [transcript] may be blank: then only the timbre is imitated, not the manner of speaking. */
    fun clone(context: Context, clip: Clip, transcript: String): ByteArray {
        val c = Features.trim(clip)
        require(c.seconds >= MIN_SECONDS) { "the recording is too short" }
        val x16 = Features.resample(c.samples, c.rate, 16000)
        val x24 = Features.resample(c.samples, c.rate, 24000)
        val w = Features.whisper(x16)
        val frames = w.size / 128
        val across = FloatArray(w.size) { w[it % frames * 128 + it / frames] }
        val codes = session(context, "speech_tokenizer.onnx") { env, s ->
            val names = s.inputNames.toList()
            OnnxTensor.createTensor(env, FloatBuffer.wrap(across), longArrayOf(1, 128, frames.toLong())).use { a ->
                OnnxTensor.createTensor(env, IntBuffer.wrap(intArrayOf(frames)), longArrayOf(1)).use { n ->
                    s.run(mapOf(names[0] to a, names[1] to n)).use { r -> (r[0] as OnnxTensor).let { t -> ints(t) } }
                }
            }
        }
        val k = Features.kaldi(x16)
        val speaker = session(context, "campplus.onnx") { env, s ->
            OnnxTensor.createTensor(env, FloatBuffer.wrap(k), longArrayOf(1, k.size / 80L, 80)).use { a ->
                s.run(mapOf(s.inputNames.first() to a)).use { r -> (r[0] as OnnxTensor).floatBuffer.let { b -> FloatArray(b.remaining()).also(b::get) } }
            }
        }
        val mel = Features.mel(x24)
        val n = minOf(codes.size, mel.size / 160)
        val text = if (transcript.isBlank()) IntArray(0) else Speech.tokenize(context, transcript.trim())
        return Voices.pack(text, codes.copyOf(n), speaker, mel.copyOf(n * 160))
    }

    const val MIN_SECONDS = 2f

    private fun ints(t: OnnxTensor): IntArray = when (t.info.type) {
        ai.onnxruntime.OnnxJavaType.INT64 -> t.longBuffer.let { b -> IntArray(b.remaining()) { b.get().toInt() } }
        else -> t.intBuffer.let { b -> IntArray(b.remaining()).also(b::get) }
    }

    private fun <T> session(context: Context, name: String, use: (OrtEnvironment, OrtSession) -> T): T {
        val env = OrtEnvironment.getEnvironment()
        val model = context.assets.openFd("cosyvoice/$name").use { fd ->
            FileInputStream(fd.fileDescriptor).use { it.channel.map(FileChannel.MapMode.READ_ONLY, fd.startOffset, fd.length) }
        }
        return OrtSession.SessionOptions().use { o ->
            o.setIntraOpNumThreads(4)
            env.createSession(model, o).use { use(env, it) }
        }
    }
}
