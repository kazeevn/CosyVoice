package io.github.kazeevn.cosyvoice

import android.content.Context
import android.content.SharedPreferences
import androidx.core.content.edit

class Settings(context: Context) {
    private val p: SharedPreferences = context.applicationContext.getSharedPreferences("settings", Context.MODE_PRIVATE)

    var voice: String
        get() = p.getString("voice", null) ?: Voices.DEFAULT
        set(v) = p.edit { putString("voice", v) }
    var steps: Int
        get() = p.getInt("steps", DEFAULT_STEPS)
        set(v) = p.edit { putInt("steps", v) }
    var style: String
        get() = p.getString("style", null).orEmpty()
        set(v) = p.edit { putString("style", v) }
    var speed: Float
        get() = p.getFloat("speed", 1f)
        set(v) = p.edit { putFloat("speed", v) }
    var text: String?
        get() = p.getString("text", null)
        set(v) = p.edit { putString("text", v) }

    companion object {
        /** Steps of the diffusion solver; the models contain the tables for these. */
        val STEPS = listOf(4, 6, 10)
        const val DEFAULT_STEPS = 6
    }
}
