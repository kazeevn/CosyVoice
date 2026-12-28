# called from native code
-keep class io.github.kazeevn.cosyvoice.Native { *; }
-keep interface io.github.kazeevn.cosyvoice.Native$Sink { *; }
-keepclassmembers class * implements io.github.kazeevn.cosyvoice.Native$Sink { boolean audio(short[]); }
-keep interface io.github.kazeevn.cosyvoice.Native$Check { *; }
-keepclassmembers class * implements io.github.kazeevn.cosyvoice.Native$Check { boolean go(); }
-keep class ai.onnxruntime.** { *; }
-keep class com.google.ai.edge.litert.** { *; }
-dontwarn com.google.ai.edge.litert.**
# LiteRT pulls in WorkManager, whose Room database is instantiated by name
-keep class * extends androidx.room.RoomDatabase { <init>(); }
