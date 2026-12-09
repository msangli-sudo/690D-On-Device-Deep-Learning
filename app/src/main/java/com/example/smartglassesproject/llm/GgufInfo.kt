package com.example.smartglassesproject.llm

import java.io.BufferedInputStream
import java.io.DataInputStream
import java.io.InputStream

enum class GgufKind { TextModel, VisionProjector, NotGguf }

data class GgufInfo(val kind: GgufKind, val architecture: String?, val name: String?)

/**
 * Reads just the start of a GGUF header to tell a text model apart from an
 * mmproj (vision projector) file. mmproj files use architecture "clip".
 */
object GgufInspector {
    private const val MAX_KEYS = 64

    fun inspect(input: InputStream): GgufInfo = runCatching {
        DataInputStream(BufferedInputStream(input, 64 * 1024)).use { raw ->
            val r = LeReader(raw)
            val magic = ByteArray(4).also { raw.readFully(it) }
            if (String(magic, Charsets.US_ASCII) != "GGUF") return GgufInfo(GgufKind.NotGguf, null, null)
            r.u32()          // version
            r.u64()          // tensor count
            val nKv = r.u64()
            var arch: String? = null
            var name: String? = null
            for (i in 0 until minOf(nKv, MAX_KEYS.toLong())) {
                val key = r.str()
                val type = r.u32()
                if (type == 8) {
                    val value = r.str()
                    if (key == "general.architecture") arch = value
                    if (key == "general.name") name = value
                } else {
                    r.skipValue(type)
                }
                if (arch != null && name != null) break
            }
            val kind = if (arch == "clip") GgufKind.VisionProjector else GgufKind.TextModel
            GgufInfo(kind, arch, name)
        }
    }.getOrElse { GgufInfo(GgufKind.NotGguf, null, null) }

    private class LeReader(private val s: DataInputStream) {
        fun u32(): Int = Integer.reverseBytes(s.readInt())
        fun u64(): Long = java.lang.Long.reverseBytes(s.readLong())
        fun str(): String {
            val len = u64()
            require(len in 0..1_000_000) { "bad string length" }
            return ByteArray(len.toInt()).also { s.readFully(it) }.toString(Charsets.UTF_8)
        }
        fun skip(n: Long) {
            var left = n
            while (left > 0) {
                val k = s.skip(left)
                if (k <= 0) { s.readByte(); left-- } else left -= k
            }
        }
        fun skipValue(type: Int) {
            when (type) {
                0, 1, 7 -> skip(1)
                2, 3 -> skip(2)
                4, 5, 6 -> skip(4)
                10, 11, 12 -> skip(8)
                8 -> str()
                9 -> {
                    val elemType = u32()
                    val n = u64()
                    if (elemType == 8) repeat(n.toInt()) { str() }
                    else skip(n * elemSize(elemType))
                }
                else -> error("unknown gguf type $type")
            }
        }
        private fun elemSize(t: Int) = when (t) {
            0, 1, 7 -> 1L; 2, 3 -> 2L; 4, 5, 6 -> 4L; 10, 11, 12 -> 8L
            else -> error("unknown gguf array type $t")
        }
    }
}
