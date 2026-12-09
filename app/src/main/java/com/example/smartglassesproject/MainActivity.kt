package com.example.smartglassesproject

import android.os.Bundle
import androidx.activity.ComponentActivity
import androidx.activity.compose.setContent
import androidx.activity.enableEdgeToEdge
import com.example.smartglassesproject.chat.ChatScreen
import com.example.smartglassesproject.ui.theme.SmartGlassesProjectTheme

class MainActivity : ComponentActivity() {
    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        enableEdgeToEdge()
        setContent {
            SmartGlassesProjectTheme {
                ChatScreen()
            }
        }
    }
}
