package com.example.smartglassesproject

import androidx.test.ext.junit.runners.AndroidJUnit4
import com.example.smartglassesproject.chat.ChatViewModel
import com.example.smartglassesproject.remote.PiClient
import com.example.smartglassesproject.remote.SmallModelResult
import kotlinx.coroutines.runBlocking
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertTrue
import org.junit.Test
import org.junit.runner.RunWith

/**
 * Hits the real Pi (phone and Pi must be on the same Wi-Fi).
 * Run: ./gradlew :app:connectedDebugAndroidTest
 */
@RunWith(AndroidJUnit4::class)
class PiClientLiveTest {
    private val pi = PiClient(ChatViewModel.DEFAULT_PI_URL, ChatViewModel.DEFAULT_IMAGE_PATH)

    @Test
    fun parsesRealAnsweredAndRerouteReplies() {
        val answered = """{"status": "answered", "answer": "That looks like a curtain.", "branch": "SMALL", "reason": null, "hint": null}"""
        assertEquals(SmallModelResult.Answer("That looks like a curtain."), PiClient.parseSmallModel(answered))

        val reroute = """{"status": "reroute", "answer": null, "branch": "BIG", "reason": "[READ] needs the big model", "image_b64": "abc"}"""
        assertEquals(SmallModelResult.Reroute("[READ] needs the big model", "abc"), PiClient.parseSmallModel(reroute))
    }

    @Test
    fun smallQuestionIsAnswered() = runBlocking {
        val r = pi.querySmallModel("what is in front of me")
        assertTrue("expected an answer, got $r", r is SmallModelResult.Answer && r.text.isNotBlank())
    }

    @Test
    fun readQuestionReroutesWithImage() = runBlocking {
        val r = pi.querySmallModel("read the text on this page")
        assertTrue("expected reroute, got $r", r is SmallModelResult.Reroute)
        val embedded = pi.decodeEmbedded((r as SmallModelResult.Reroute).imageB64)
        assertNotNull("embedded image_b64 did not decode", embedded)

        val frame = pi.fetchImage()
        assertEquals(embedded!!.width, frame.width)
        assertEquals(embedded.height, frame.height)
    }
}
