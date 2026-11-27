#!/usr/bin/env python3
"""
GROQ SPEECH-TO-TEXT TEST
Standalone test for voice input functionality
Press 'r' to start recording, 'r' again to stop and transcribe
Type 'quit' to exit

Test this first, then integrate into main Dobot code later
"""

import os
import pyaudio
import wave  # Built-in Python module, no pip install needed
from groq import Groq
import threading

# ==========================================
# CONFIGURATION
# ==========================================
GROQ_API_KEY = "your_api_key"
os.environ["GROQ_API_KEY"] = GROQ_API_KEY

# Audio settings
CHUNK = 1024
FORMAT = pyaudio.paInt16
CHANNELS = 1
RATE = 16000  # 16kHz is optimal for Whisper
TEMP_AUDIO_FILE = "temp_recording.wav"


# ==========================================
# CLASS: VOICE INPUT HANDLER
# ==========================================
class VoiceInput:
    """Handles voice recording and transcription using Groq API"""
    
    def __init__(self, api_key):
        self.client = Groq(api_key=api_key)
        self.audio = pyaudio.PyAudio()
        self.is_recording = False
        self.frames = []
        
        print("[Voice] ✓ Voice input system initialized")
        print(f"[Voice] Using model: whisper-large-v3-turbo")
        print(f"[Voice] Audio settings: {RATE}Hz, {CHANNELS} channel(s)")
    
    def start_recording(self):
        """Start recording audio from microphone"""
        print("\n[Voice] 🎤 Recording started... (press 'r' again to stop)")
        
        self.is_recording = True
        self.frames = []
        
        try:
            self.stream = self.audio.open(
                format=FORMAT,
                channels=CHANNELS,
                rate=RATE,
                input=True,
                frames_per_buffer=CHUNK
            )
        except Exception as e:
            print(f"[Voice] ✗ ERROR: Could not open microphone")
            print(f"[Voice] {e}")
            self.is_recording = False
            return False
        
        return True
    
    def record_chunk(self):
        """Record a single chunk of audio (call repeatedly while recording)"""
        if self.is_recording and hasattr(self, 'stream'):
            try:
                data = self.stream.read(CHUNK, exception_on_overflow=False)
                self.frames.append(data)
                return True
            except Exception as e:
                print(f"[Voice] Recording error: {e}")
                return False
        return False
    
    def stop_recording(self):
        """Stop recording and save audio file"""
        if not self.is_recording:
            return False
        
        print("[Voice] ⏹️  Recording stopped")
        
        self.is_recording = False
        
        # Close stream
        if hasattr(self, 'stream'):
            self.stream.stop_stream()
            self.stream.close()
        
        # Save to WAV file
        if len(self.frames) == 0:
            print("[Voice] ⚠️  No audio recorded")
            return False
        
        try:
            wf = wave.open(TEMP_AUDIO_FILE, 'wb')
            wf.setnchannels(CHANNELS)
            wf.setsampwidth(self.audio.get_sample_size(FORMAT))
            wf.setframerate(RATE)
            wf.writeframes(b''.join(self.frames))
            wf.close()
            
            print(f"[Voice] ✓ Audio saved to {TEMP_AUDIO_FILE}")
            return True
            
        except Exception as e:
            print(f"[Voice] ✗ ERROR saving audio: {e}")
            return False
    
    def transcribe(self):
        """Transcribe the recorded audio using Groq API"""
        if not os.path.exists(TEMP_AUDIO_FILE):
            print("[Voice] ✗ ERROR: No audio file to transcribe")
            return None
        
        print("\n[Voice] 🔄 Transcribing with Groq API...")
        
        try:
            # Open and send audio file to Groq
            with open(TEMP_AUDIO_FILE, "rb") as file:
                transcription = self.client.audio.transcriptions.create(
                    file=(TEMP_AUDIO_FILE, file.read()),
                    model="whisper-large-v3-turbo",  # Fast and accurate
                    response_format="json",  # Simple text response
                    language="en",  # English language
                    temperature=0.0  # Deterministic output
                )
            
            # Extract transcribed text
            transcribed_text = transcription.text.strip()
            
            print(f"[Voice] ✓ Transcription complete!")
            print(f"[Voice] You said: '{transcribed_text}'")
            
            # Clean up temp file
            try:
                os.remove(TEMP_AUDIO_FILE)
            except:
                pass
            
            return transcribed_text
            
        except Exception as e:
            print(f"[Voice] ✗ Transcription ERROR: {e}")
            import traceback
            traceback.print_exc()
            return None
    
    def cleanup(self):
        """Clean up audio resources"""
        try:
            if hasattr(self, 'stream'):
                if self.stream.is_active():
                    self.stream.stop_stream()
                self.stream.close()
        except:
            pass
        
        try:
            self.audio.terminate()
        except:
            pass
        
        # Remove temp file
        try:
            if os.path.exists(TEMP_AUDIO_FILE):
                os.remove(TEMP_AUDIO_FILE)
        except:
            pass


# ==========================================
# MAIN FUNCTION
# ==========================================
def main():
    """
    Non-blocking voice input with threading
    Press 'r' to start/stop recording
    """
    
    print("""
╔══════════════════════════════════════════════════════════╗
║       GROQ SPEECH-TO-TEXT TEST v1.1 (Non-blocking)       ║
╚══════════════════════════════════════════════════════════╝
    """)
    
    print("\n📋 INSTRUCTIONS:")
    print("="*70)
    print("  1. Press 'r' + ENTER to START recording")
    print("  2. Speak your command clearly")
    print("  3. Press 'r' + ENTER again to STOP and transcribe")
    print("  4. Type 'quit' to exit")
    print("="*70)
    
    voice = VoiceInput(GROQ_API_KEY)
    recording_thread = None
    
    def record_audio():
        """Background thread for recording"""
        while voice.is_recording:
            voice.record_chunk()
    
    print("\n✓ Ready for voice commands!")
    print("-"*70)
    
    try:
        while True:
            user_input = input("\n[Command] 'r' for voice / 'quit' to exit: ").strip().lower()
            
            if user_input in ['quit', 'exit', 'q']:
                print("\n[System] Exiting...")
                break
            
            if user_input == 'r':
                if not voice.is_recording:
                    # Start recording in background thread
                    if voice.start_recording():
                        recording_thread = threading.Thread(target=record_audio, daemon=True)
                        recording_thread.start()
                else:
                    # Stop recording
                    if voice.stop_recording():
                        if recording_thread:
                            recording_thread.join(timeout=1.0)
                        
                        # Transcribe
                        transcribed_text = voice.transcribe()
                        
                        if transcribed_text:
                            print("\n" + "="*70)
                            print("✅ TRANSCRIPTION RESULT:")
                            print("-"*70)
                            print(f"   \"{transcribed_text}\"")
                            print("="*70)
                            print("\n💡 In the real system, this would execute:")
                            print(f"   Command: {transcribed_text}")
                        else:
                            print("\n❌ Transcription failed")
    
    except KeyboardInterrupt:
        print("\n\n[System] Interrupted")
    
    finally:
        voice.cleanup()
        print("\n✓ Cleanup complete")


# ==========================================
# ENTRY POINT
# ==========================================
if __name__ == "__main__":
    main()
