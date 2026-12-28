package io.github.kazeevn.cosyvoice

import android.app.Application
import android.net.Uri
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableFloatStateOf
import androidx.compose.runtime.mutableIntStateOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.setValue
import androidx.lifecycle.AndroidViewModel
import androidx.lifecycle.viewModelScope
import java.io.File
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext

class MainViewModel(app: Application) : AndroidViewModel(app) {
    enum class Phase { IDLE, THINKING, SPEAKING }

    private val settings = Settings(app)
    val engine = Speech.state

    var text by mutableStateOf(settings.text ?: app.getString(R.string.sample))
        private set
    var voices by mutableStateOf(Voices.all(app))
        private set
    var voice by mutableStateOf(Voices.find(app, settings.voice))
        private set
    var style by mutableStateOf(settings.style)
        private set
    var steps by mutableIntStateOf(settings.steps)
        private set
    var speed by mutableFloatStateOf(settings.speed)
        private set
    var phase by mutableStateOf(Phase.IDLE)
        private set
    var stats by mutableStateOf<Stats?>(null)
        private set
    var error by mutableStateOf<String?>(null)
    /** The last result, complete. */
    var audio by mutableStateOf<List<ShortArray>?>(null)
        private set

    private var job: Job? = null

    init {
        Speech.prepare(app)
    }

    fun edit(t: String) {
        text = t
        settings.text = t
    }

    fun choose(v: VoiceInfo) {
        voice = v
        settings.voice = v.id
    }

    fun instruct(s: String) {
        style = s
        settings.style = s
    }

    fun quality(n: Int) {
        steps = n
        settings.steps = n
    }

    fun rate(s: Float) {
        speed = s
        settings.speed = s
    }

    fun delete(v: VoiceInfo) {
        Voices.delete(getApplication(), v)
        voices = Voices.all(getApplication())
        if (voice == v) choose(voices.first())
    }

    fun speak() {
        if (phase != Phase.IDLE || text.isBlank()) return
        phase = Phase.THINKING
        stats = null
        error = null
        audio = null
        val r = Request(text, voice, style = style, steps = steps, speed = speed)
        job = viewModelScope.launch(Dispatchers.IO) {
            val made = ArrayList<ShortArray>()
            try {
                Player().use { player ->
                    val active = { job?.isActive != false }
                    // null: nothing to say; the engine runs ahead of playback, up to the player's buffer
                    val s = Speech.speak(getApplication(), r) { pcm ->
                        made += pcm
                        if (phase == Phase.THINKING) phase = Phase.SPEAKING
                        player.write(pcm, active)
                    }
                    if (active() && s != null) {
                        stats = s
                        audio = made
                        player.drain(active)
                    }
                }
            } catch (e: Exception) {
                error = e.message ?: e.toString()
            } finally {
                phase = Phase.IDLE
            }
        }
    }

    fun stop() {
        job?.cancel()
        Speech.cancel()
    }

    fun save(uri: Uri, done: () -> Unit) {
        val a = audio ?: return
        viewModelScope.launch {
            try {
                withContext(Dispatchers.IO) { getApplication<Application>().contentResolver.openOutputStream(uri, "wt")!!.buffered().use { writeWav(it, a) } }
                done()
            } catch (e: Exception) {
                error = e.message ?: e.toString()
            }
        }
    }

    fun sharedFile(done: (File) -> Unit) {
        val a = audio ?: return
        viewModelScope.launch {
            val f = File(getApplication<Application>().cacheDir, "shared").apply { mkdirs() }.resolve("speech.wav")
            withContext(Dispatchers.IO) { f.outputStream().buffered().use { writeWav(it, a) } }
            done(f)
        }
    }

    // ---- a new voice

    var clip by mutableStateOf<Clip?>(null)
        private set
    var recording by mutableStateOf(false)
        private set
    var level by mutableFloatStateOf(0f)
        private set
    var cloning by mutableStateOf(false)
        private set

    fun startRecording() {
        if (recording) return
        recording = true
        clip = null
        error = null
        viewModelScope.launch(Dispatchers.IO) {
            try {
                clip = record({ recording }) { level = it }
            } catch (e: Exception) {
                error = e.message ?: e.toString()
            } finally {
                recording = false
                level = 0f
            }
        }
    }

    fun stopRecording() {
        recording = false
    }

    fun pick(uri: Uri) {
        error = null
        viewModelScope.launch(Dispatchers.IO) {
            try {
                clip = decode(getApplication(), uri)
            } catch (e: Exception) {
                error = e.message ?: e.toString()
            }
        }
    }

    fun listen() {
        val c = clip ?: return
        viewModelScope.launch(Dispatchers.IO) {
            val x = Features.resample(c.samples, c.rate, Speech.SAMPLE_RATE)
            Player().use { p ->
                p.write(ShortArray(x.size) { (x[it].coerceIn(-1f, 1f) * 32767).toInt().toShort() }) { true }
                p.drain { true }
            }
        }
    }

    fun discardClip() {
        recording = false
        clip = null
    }

    fun create(name: String, language: String, transcript: String, done: () -> Unit) {
        val c = clip ?: return
        cloning = true
        error = null
        viewModelScope.launch {
            try {
                val v = withContext(Dispatchers.Default) {
                    Voices.add(getApplication(), name, language, Cloner.clone(getApplication(), c, transcript))
                }
                voices = Voices.all(getApplication())
                choose(v)
                clip = null
                done()
            } catch (e: Exception) {
                error = e.message ?: e.toString()
            } finally {
                cloning = false
            }
        }
    }

    override fun onCleared() {
        if (phase != Phase.IDLE) stop()
        recording = false
    }
}
