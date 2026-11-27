#!/usr/bin/env python3
"""
LLM-POWERED DOBOT PICK & PLACE SYSTEM - ENHANCED VERSION WITH VOICE INPUT
With persistent memory, stack tracking, contextual understanding, and voice control
Modified: Added voice input using Groq Whisper API + improved spatial understanding
"""

import os
import sys
import json
import time
import ast
import cv2
import numpy as np
import pyaudio
import wave
import threading
from langchain_groq import ChatGroq
from langchain_core.messages import HumanMessage, SystemMessage
from datetime import datetime
from pathlib import Path
from groq import Groq


# ==========================================
# CONFIGURATION & CONSTANTS
# ==========================================
GROQ_API_KEY = "your_api_key"
os.environ["GROQ_API_KEY"] = GROQ_API_KEY

DOBOT_PORT = '/dev/ttyACM0'
CAMERA_INDEX = 2

# State file for persistent memory
STATE_FILE = Path(__file__).resolve().parent / "dobot_state.json"

# Dobot Positions
HOME_POSITION = {'x': 250.0, 'y': 0, 'z': 150.0, 'r': 0.0}

# Calibration data
PICK_HEIGHT = -54.2
SAFE_HEIGHT = 50.0
PLACE_HEIGHT = -54.2
BLOCK_HEIGHT = 17.9

# Audio settings for voice input
CHUNK = 1024
FORMAT = pyaudio.paInt16
CHANNELS = 1
RATE = 16000
TEMP_AUDIO_FILE = "temp_recording.wav"

# Calibration points
CALIBRATION_POINTS = [
    {'pixel': (309, 400), 'dobot': (256.2, -6.4)},
    {'pixel': (169, 364), 'dobot': (277.7, 60.2)},
    {'pixel': (179,170), 'dobot': (356.5, 58.8 )},
    {'pixel': (109,319), 'dobot': (291.7, 91.0)},
]


# ==========================================
# CLASS: VOICE INPUT HANDLER
# ==========================================
class VoiceInput:
    """Handles voice recording and transcription using Groq Whisper API"""
    
    def __init__(self, api_key):
        self.client = Groq(api_key=api_key)
        self.audio = pyaudio.PyAudio()
        self.is_recording = False
        self.frames = []
        print("[Voice] ✓ Voice system initialized")
    
    def start_recording(self):
        """Start recording audio from microphone"""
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
            print("[Voice] 🎤 Microphone ready")
            return True
        except Exception as e:
            print(f"[Voice] ✗ Microphone error: {e}")
            self.is_recording = False
            return False
    
    def record_chunk(self):
        """Record a single chunk of audio"""
        if self.is_recording and hasattr(self, 'stream'):
            try:
                data = self.stream.read(CHUNK, exception_on_overflow=False)
                self.frames.append(data)
                return True
            except:
                return False
        return False
    
    def stop_recording(self):
        """Stop recording and save audio file"""
        if not self.is_recording:
            return False
        
        self.is_recording = False
        
        if hasattr(self, 'stream'):
            self.stream.stop_stream()
            self.stream.close()
        
        if len(self.frames) == 0:
            print("[Voice] ⚠️ No audio recorded")
            return False
        
        try:
            wf = wave.open(TEMP_AUDIO_FILE, 'wb')
            wf.setnchannels(CHANNELS)
            wf.setsampwidth(self.audio.get_sample_size(FORMAT))
            wf.setframerate(RATE)
            wf.writeframes(b''.join(self.frames))
            wf.close()
            print(f"[Voice] ✓ Audio saved ({len(self.frames)} chunks)")
            return True
        except Exception as e:
            print(f"[Voice] ✗ Save failed: {e}")
            return False
    
    def transcribe(self):
        """Transcribe the recorded audio using Groq Whisper API"""
        if not os.path.exists(TEMP_AUDIO_FILE):
            print("[Voice] ✗ Audio file not found")
            return None
        
        try:
            print("[Voice] ⏳ Transcribing...")
            with open(TEMP_AUDIO_FILE, "rb") as file:
                transcription = self.client.audio.transcriptions.create(
                    file=(TEMP_AUDIO_FILE, file.read()),
                    model="whisper-large-v3-turbo",
                    response_format="json",
                    language="en",
                    temperature=0.0
                )
            
            transcribed_text = transcription.text.strip()
            print(f"[Voice] ✓ Transcribed: \"{transcribed_text}\"")
            
            # Clean up temp file
            try:
                os.remove(TEMP_AUDIO_FILE)
            except:
                pass
            
            return transcribed_text
            
        except Exception as e:
            print(f"[Voice] ✗ Transcription error: {e}")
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
        
        try:
            if os.path.exists(TEMP_AUDIO_FILE):
                os.remove(TEMP_AUDIO_FILE)
        except:
            pass


# ==========================================
# CLASS 1: ENHANCED SYSTEM STATE MANAGER
# ==========================================
class SystemState:
    """Enhanced state tracking with persistence and stack awareness"""
    
    def __init__(self, state_file=STATE_FILE):
        self.state_file = state_file
        self.gripper_status = "EMPTY"
        self.holding_block = None
        self.blocks = {}
        self.conversation_history = []
        self.stack_map = {}
        self.last_place_location = None
        
    def _location_key(self, pixel_x, pixel_y, tolerance=30):
        """Create location key for grouping blocks at same position"""
        x_bucket = round(pixel_x / tolerance) * tolerance
        y_bucket = round(pixel_y / tolerance) * tolerance
        return f"{x_bucket},{y_bucket}"
    
    def initialize_blocks(self, detected_blocks):
        """Initialize blocks from camera detection"""
        self.blocks = {}
        self.stack_map = {}
        
        for block in detected_blocks:
            block_id = block['global_id']
            self.blocks[block_id] = {
                'color': block['color'],
                'id': block['id'],
                'pixel_x': block['pixel_x'],
                'pixel_y': block['pixel_y'],
                'original_x': block['pixel_x'],
                'original_y': block['pixel_y'],
                'current_position': {'x': block['pixel_x'], 'y': block['pixel_y'], 'z': 0},
                'stack_level': 0,
                'blocks_below': []
            }
            
            loc_key = self._location_key(block['pixel_x'], block['pixel_y'])
            if loc_key not in self.stack_map:
                self.stack_map[loc_key] = []
            self.stack_map[loc_key].append(block_id)
        
        print(f"[State] Initialized {len(self.blocks)} blocks")
        self.save_state()
    
    def update_gripper(self, block_id=None):
        """Update gripper status"""
        if block_id is None:
            self.gripper_status = "EMPTY"
            self.holding_block = None
        else:
            self.gripper_status = "HOLDING"
            self.holding_block = block_id
        print(f"[State] Gripper: {self.gripper_status} {block_id or ''}")
        self.save_state()
    
    def update_block_position(self, block_id, pixel_x, pixel_y, z=0, blocks_below=None):
        """Update block position with stack awareness"""
        if block_id in self.blocks:
            old_loc_key = self._location_key(
                self.blocks[block_id]['pixel_x'],
                self.blocks[block_id]['pixel_y']
            )
            
            self.blocks[block_id]['pixel_x'] = pixel_x
            self.blocks[block_id]['pixel_y'] = pixel_y
            self.blocks[block_id]['current_position'] = {'x': pixel_x, 'y': pixel_y, 'z': z}
            
            stack_level = round(z / BLOCK_HEIGHT) if z > 0 else 0
            self.blocks[block_id]['stack_level'] = stack_level
            
            if blocks_below:
                self.blocks[block_id]['blocks_below'] = blocks_below
            else:
                self.blocks[block_id]['blocks_below'] = []
            
            new_loc_key = self._location_key(pixel_x, pixel_y)
            
            if old_loc_key in self.stack_map and block_id in self.stack_map[old_loc_key]:
                self.stack_map[old_loc_key].remove(block_id)
                if not self.stack_map[old_loc_key]:
                    del self.stack_map[old_loc_key]
            
            if new_loc_key not in self.stack_map:
                self.stack_map[new_loc_key] = []
            if block_id not in self.stack_map[new_loc_key]:
                self.stack_map[new_loc_key].append(block_id)
            
            self.stack_map[new_loc_key].sort(
                key=lambda bid: self.blocks[bid]['stack_level']
            )
            
            self.last_place_location = {'x': pixel_x, 'y': pixel_y, 'z': z}
            
            print(f"[State] {block_id} moved to ({pixel_x}, {pixel_y}, z={z}, level={stack_level})")
            self.save_state()
    
    def get_stack_at_location(self, pixel_x, pixel_y):
        """Get stack of blocks at a location"""
        loc_key = self._location_key(pixel_x, pixel_y)
        return self.stack_map.get(loc_key, [])
    
    def get_stack_height(self, pixel_x, pixel_y):
        """Get number of blocks stacked at location"""
        stack = self.get_stack_at_location(pixel_x, pixel_y)
        return len(stack)
    
    def get_block(self, block_id):
        """Get block data by ID"""
        return self.blocks.get(block_id)
    
    def add_to_history(self, prompt, action, details=None):
        """Add command to history with optional details"""
        entry = {
            'prompt': prompt,
            'action': action,
            'timestamp': datetime.now().isoformat(),
            'details': details or {}
        }
        self.conversation_history.append(entry)
        
        if len(self.conversation_history) > 20:
            self.conversation_history = self.conversation_history[-20:]
        
        self.save_state()
    
    def get_state_summary(self):
        """Get formatted state for LLM with enhanced context"""
        summary = f"""CURRENT SYSTEM STATE:
- Gripper Status: {self.gripper_status}
- Holding Block: {self.holding_block or 'None'}

AVAILABLE BLOCKS (with stacking info):
"""
        for block_id, block in self.blocks.items():
            stack_info = ""
            if block['stack_level'] > 0:
                stack_info = f" [STACKED - Level {block['stack_level']}, on: {', '.join(block['blocks_below'])}]"
            summary += f"  - {block_id}: {block['color']} at pixel ({block['pixel_x']}, {block['pixel_y']}){stack_info}\n"
        
        if self.stack_map:
            summary += "\nDETECTED STACKS:\n"
            for loc_key, stack_blocks in self.stack_map.items():
                if len(stack_blocks) > 1:
                    summary += f"  - Location {loc_key}: {' → '.join(stack_blocks)} ({len(stack_blocks)} blocks high)\n"
        
        if self.last_place_location:
            summary += f"\nLAST PLACE LOCATION: pixel ({self.last_place_location['x']}, {self.last_place_location['y']}, z={self.last_place_location['z']})\n"
        
        if len(self.conversation_history) > 0:
            summary += f"\nRECENT ACTIONS (last {min(5, len(self.conversation_history))}):\n"
            for entry in self.conversation_history[-5:]:
                details_str = ""
                if entry.get('details'):
                    details_str = f" | {entry['details']}"
                summary += f"  - '{entry['prompt']}' → {entry['action']}{details_str}\n"
        
        return summary
    
    def save_state(self):
        """Save state to JSON file"""
        try:
            state_data = {
                'gripper_status': self.gripper_status,
                'holding_block': self.holding_block,
                'blocks': self.blocks,
                'conversation_history': self.conversation_history,
                'stack_map': self.stack_map,
                'last_place_location': self.last_place_location,
                'timestamp': datetime.now().isoformat()
            }
            
            with open(self.state_file, 'w') as f:
                json.dump(state_data, f, indent=2)
            
            print(f"[State] ✓ Saved to {self.state_file}")
            
        except Exception as e:
            print(f"[State] ⚠️ Save failed: {e}")
    
    def load_state(self):
        """Load state from JSON file"""
        try:
            if not self.state_file.exists():
                print(f"[State] No saved state found at {self.state_file}")
                return False
            
            with open(self.state_file, 'r') as f:
                state_data = json.load(f)
            
            self.gripper_status = state_data.get('gripper_status', 'EMPTY')
            self.holding_block = state_data.get('holding_block')
            self.blocks = state_data.get('blocks', {})
            self.conversation_history = state_data.get('conversation_history', [])
            self.stack_map = state_data.get('stack_map', {})
            self.last_place_location = state_data.get('last_place_location')
            
            print(f"[State] ✓ Loaded state from {self.state_file}")
            print(f"[State] Restored: {len(self.blocks)} blocks, {len(self.conversation_history)} history entries")
            
            return True
            
        except Exception as e:
            print(f"[State] ⚠️ Load failed: {e}")
            return False


# ==========================================
# CLASS 2: COORDINATE CONVERTER
# ==========================================
class CoordinateConverter:
    """Converts pixel coordinates to Dobot coordinates using affine transformation"""
    
    def __init__(self):
        self.calibration_points = CALIBRATION_POINTS
        self.avg_r = 14.25
        self.calculate_transformation()
        print("[Coordinates] ✓ Calibration loaded with 5 points")
        
    def calculate_transformation(self):
        """Calculate affine transformation matrix from calibration points"""
        pixel_coords = np.array([
            [p['pixel'][0], p['pixel'][1], 1] for p in self.calibration_points
        ])
        
        dobot_x = np.array([p['dobot'][0] for p in self.calibration_points])
        dobot_y = np.array([p['dobot'][1] for p in self.calibration_points])
        
        coeffs_x, _, _, _ = np.linalg.lstsq(pixel_coords, dobot_x, rcond=None)
        self.a11, self.a12, self.b1 = coeffs_x
        
        coeffs_y, _, _, _ = np.linalg.lstsq(pixel_coords, dobot_y, rcond=None)
        self.a21, self.a22, self.b2 = coeffs_y
        
        print(f"[Coordinates] Transformation coefficients calculated")
        
    def pixel_to_dobot(self, pixel_x, pixel_y):
        """Convert pixel coordinates to Dobot XY coordinates"""
        dobot_x = self.a11 * pixel_x + self.a12 * pixel_y + self.b1
        dobot_y = self.a21 * pixel_x + self.a22 * pixel_y + self.b2
        
        print(f"[Coord] Pixel ({pixel_x}, {pixel_y}) → Dobot ({dobot_x:.1f}, {dobot_y:.1f})")
        return dobot_x, dobot_y


# ==========================================
# CLASS 3: DOBOT CONTROLLER
# ==========================================
class DobotController:
    """Hardware control for Dobot Magician Lite"""
    
    def __init__(self):
        self.device = None
        self.coord_converter = CoordinateConverter()
        
    def connect(self, port=DOBOT_PORT):
        """Connect to Dobot"""
        try:
            from pydobot import Dobot
            print(f"\n[Dobot] Connecting to {port}...")
            self.device = Dobot(port=port)
            time.sleep(1)
            
            if hasattr(self.device, 'set_speed'):
                self.device.set_speed(velocity=150, acceleration=150)
            
            print("[Dobot] ✓ Connected successfully!")
            return True
            
        except Exception as e:
            print(f"[Dobot] ✗ ERROR: {e}")
            return False
    
    def move_to(self, x, y, z, r=0.0, wait=True):
        """Move Dobot to coordinates"""
        if self.device:
            self.device.move_to(x, y, z, r, wait=wait)
            if wait:
                time.sleep(0.2)
    
    def go_home(self):
        """Move to home position"""
        print("[Dobot] Moving to home position...")
        self.move_to(HOME_POSITION['x'], HOME_POSITION['y'], HOME_POSITION['z'], HOME_POSITION['r'])
        print("[Dobot] ✓ At home position")
    
    def suction_on(self):
        """Enable suction cup"""
        if self.device:
            self.device.suck(True)
            print("[Dobot] Suction: ON")
        time.sleep(0.8)
    
    def suction_off(self):
        """Disable suction cup"""
        if self.device:
            self.device.suck(False)
            print("[Dobot] Suction: OFF")
        time.sleep(0.5)
    
    def pick_block(self, pixel_x, pixel_y):
        """Pick up block at pixel coordinates"""
        print(f"\n[Dobot] Picking block at pixel ({pixel_x}, {pixel_y})...")
        dobot_x, dobot_y = self.coord_converter.pixel_to_dobot(pixel_x, pixel_y)
        self.move_to(dobot_x, dobot_y, SAFE_HEIGHT)
        self.move_to(dobot_x, dobot_y, PICK_HEIGHT)
        self.suction_on()
        self.move_to(dobot_x, dobot_y, SAFE_HEIGHT)
        print(f"[Dobot] ✓ Block picked")
    
    def place_block(self, pixel_x, pixel_y, z_offset=0):
        """Place block at pixel coordinates with optional Z offset for stacking"""
        print(f"\n[Dobot] Placing block at pixel ({pixel_x}, {pixel_y}), z_offset={z_offset}mm...")
        dobot_x, dobot_y = self.coord_converter.pixel_to_dobot(pixel_x, pixel_y)
        place_z = PLACE_HEIGHT + z_offset
        print(f"[Dobot] Target Z height: {place_z:.1f}mm")
        self.move_to(dobot_x, dobot_y, SAFE_HEIGHT)
        self.move_to(dobot_x, dobot_y, place_z)
        self.suction_off()
        self.move_to(dobot_x, dobot_y, SAFE_HEIGHT)
        print(f"[Dobot] ✓ Block placed")
    
    def close(self):
        """Close Dobot connection"""
        if self.device:
            try:
                self.device.close()
                print("[Dobot] Connection closed")
            except:
                pass


# ==========================================
# CLASS 4: BLOCK DETECTOR
# ==========================================
class BlockDetector:
    """Camera-based block detection"""
    
    def __init__(self, camera_index=CAMERA_INDEX):
        self.camera_index = camera_index
        self.camera = None
        
        self.color_ranges = {
            'red': [
                (np.array([0, 100, 100]), np.array([10, 255, 255])),
                (np.array([160, 100, 100]), np.array([180, 255, 255]))
            ],
            'blue': [(np.array([100, 100, 100]), np.array([130, 255, 255]))],
            'green': [(np.array([40, 100, 100]), np.array([80, 255, 255]))],
            'yellow': [(np.array([20, 100, 100]), np.array([35, 255, 255]))]
        }
    
    def detect_color_blocks(self, frame, color_name):
        """Detect blocks of specific color"""
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        
        mask = None
        for lower, upper in self.color_ranges[color_name]:
            if mask is None:
                mask = cv2.inRange(hsv, lower, upper)
            else:
                mask = cv2.bitwise_or(mask, cv2.inRange(hsv, lower, upper))
        
        kernel = np.ones((5, 5), np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
        
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        detected = []
        for contour in contours:
            area = cv2.contourArea(contour)
            if 200 < area < 10000:
                M = cv2.moments(contour)
                if M["m00"] != 0:
                    cx = int(M["m10"] / M["m00"])
                    cy = int(M["m01"] / M["m00"])
                    detected.append({'center': (cx, cy), 'contour': contour, 'area': area})
        
        return detected
    
    def detect_all_blocks_live(self):
        """Open camera and detect all blocks in real-time"""
        print(f"\n[Camera] Opening camera {self.camera_index}...")
        
        try:
            self.camera = cv2.VideoCapture(self.camera_index)
            if not self.camera.isOpened():
                print(f"[Camera] ✗ ERROR: Failed to open camera")
                return None
            print(f"[Camera] ✓ Camera opened successfully")
        except Exception as e:
            print(f"[Camera] ✗ ERROR: {e}")
            return None
        
        self.camera.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        self.camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        
        print("[Camera] Press SPACE to capture | Q to quit")
        
        detected_blocks = []
        
        while True:
            ret, frame = self.camera.read()
            if not ret:
                break
            
            display = frame.copy()
            all_detected = []
            
            for color_name in ['red', 'blue', 'green', 'yellow']:
                blocks = self.detect_color_blocks(frame, color_name)
                for block in blocks:
                    all_detected.append({'color': color_name, 'center': block['center'], 'contour': block['contour']})
            
            all_detected.sort(key=lambda b: (b['center'][1] // 50, b['center'][0]))
            
            vis_colors = {'red': (0, 0, 255), 'blue': (255, 0, 0), 'green': (0, 255, 0), 'yellow': (0, 255, 255)}
            temp_blocks = []
            temp_color_counters = {'red': 1, 'blue': 1, 'green': 1, 'yellow': 1}
            
            for block in all_detected:
                cx, cy = block['center']
                color_name = block['color']
                color_bgr = vis_colors[color_name]
                color_id = temp_color_counters[color_name]
                temp_color_counters[color_name] += 1
                
                cv2.drawContours(display, [block['contour']], -1, color_bgr, 2)
                cv2.circle(display, (cx, cy), 5, color_bgr, -1)
                
                label = f"{color_name}_{color_id}"
                cv2.putText(display, label, (cx - 30, cy - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
                cv2.putText(display, f"({cx},{cy})", (cx - 30, cy + 30), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
                
                temp_blocks.append({'color': color_name, 'id': color_id, 'center': (cx, cy)})
            
            cv2.putText(display, f"Blocks: {len(all_detected)}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            cv2.imshow("Block Detection", display)
            
            key = cv2.waitKey(1) & 0xFF
            
            if key == ord(' '):
                if len(temp_blocks) > 0:
                    detected_blocks = []
                    for block in temp_blocks:
                        global_id = f"{block['color']}_{block['id']}"
                        detected_blocks.append({
                            'global_id': global_id,
                            'color': block['color'],
                            'id': block['id'],
                            'pixel_x': block['center'][0],
                            'pixel_y': block['center'][1]
                        })
                    print(f"\n[Camera] ✓ Captured {len(detected_blocks)} blocks")
                    break
            elif key == ord('q'):
                print("[Camera] Detection cancelled")
                detected_blocks = None
                break
        
        self.camera.release()
        cv2.destroyAllWindows()
        return detected_blocks
    
    def auto_capture_blocks(self, display_duration=2.0):
        """Auto-capture blocks after showing live feed"""
        print(f"\n[Camera] Auto-capturing block positions...")
        
        try:
            camera = cv2.VideoCapture(self.camera_index)
            if not camera.isOpened():
                return None
            
            camera.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
            
            vis_colors = {'red': (0, 0, 255), 'blue': (255, 0, 0), 'green': (0, 255, 0), 'yellow': (0, 255, 255)}
            start_time = time.time()
            latest_blocks = []
            
            while True:
                ret, frame = camera.read()
                if not ret:
                    break
                
                display = frame.copy()
                all_detected = []
                
                for color_name in ['red', 'blue', 'green', 'yellow']:
                    blocks = self.detect_color_blocks(frame, color_name)
                    for block in blocks:
                        all_detected.append({'color': color_name, 'center': block['center'], 'contour': block['contour']})
                
                all_detected.sort(key=lambda b: (b['center'][1] // 50, b['center'][0]))
                
                temp_color_counters = {'red': 1, 'blue': 1, 'green': 1, 'yellow': 1}
                temp_blocks = []
                
                for block in all_detected:
                    cx, cy = block['center']
                    color_name = block['color']
                    color_bgr = vis_colors[color_name]
                    color_id = temp_color_counters[color_name]
                    temp_color_counters[color_name] += 1
                    
                    cv2.drawContours(display, [block['contour']], -1, color_bgr, 2)
                    cv2.circle(display, (cx, cy), 5, color_bgr, -1)
                    
                    label = f"{color_name}_{color_id}"
                    cv2.putText(display, label, (cx - 30, cy - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
                    
                    temp_blocks.append({'global_id': label, 'color': color_name, 'id': color_id, 'pixel_x': cx, 'pixel_y': cy})
                
                latest_blocks = temp_blocks
                
                elapsed = time.time() - start_time
                remaining = max(0, display_duration - elapsed)
                
                cv2.putText(display, f"AUTO-CAPTURE - Blocks: {len(all_detected)}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                cv2.imshow("Auto Block Capture", display)
                cv2.waitKey(30)
                
                if elapsed >= display_duration:
                    break
            
            camera.release()
            cv2.destroyAllWindows()
            time.sleep(0.2)
            
            return latest_blocks
            
        except Exception as e:
            print(f"[Camera] ✗ ERROR: {e}")
            return None


# ==========================================
# CLASS 5: ENHANCED LLM CODE GENERATOR WITH SPATIAL UNDERSTANDING
# ==========================================
class LLMCodeGenerator:
    """Enhanced LLM with contextual understanding and spatial reasoning"""
    
    def __init__(self, api_key):
        self.llm = ChatGroq(temperature=0.1, model_name="llama-3.3-70b-versatile", api_key=api_key)
        
        self.system_prompt_template = """You are an intelligent Python code generator for a Dobot robotic arm pick-and-place system with advanced spatial understanding.

{state_summary}

AVAILABLE FUNCTIONS:
- dobot.pick_block(pixel_x, pixel_y)
- dobot.place_block(pixel_x, pixel_y, z_offset=0)
- system_state.update_gripper(block_id or None)
- system_state.update_block_position(block_id, pixel_x, pixel_y, z, blocks_below=[...])
- system_state.get_block(block_id)
- system_state.get_stack_at_location(pixel_x, pixel_y)
- system_state.get_stack_height(pixel_x, pixel_y)
- time.sleep(seconds)

CORE PRINCIPLES - INTERPRET COMMANDS NATURALLY AND FLEXIBLY:

1. **SPATIAL UNDERSTANDING** (Critical - Apply these consistently):
   - "next to" = offset +60 pixels in X direction from target
   - "beside" = same as "next to" (+60 X offset)
   - "left of" = target_x - 60 pixels
   - "right of" = target_x + 60 pixels
   - "above" = target_y - 60 pixels (Y increases downward in image coordinates)
   - "below" = target_y + 60 pixels
   - "on top of" = same X,Y as target, calculate z_offset from stack height
   - "between X and Y" = calculate midpoint: ((X_x + Y_x)/2, (X_y + Y_y)/2)
   - "near" = within 40-80 pixel range
   - "far from" = at least 100+ pixels away

2. **CONTEXTUAL MEMORY**:
   - "there/that location/same place" → use system_state.last_place_location
   - "previous position" → use block's original_x, original_y
   - "where it was before" → original position
   - "last position" → last_place_location

3. **BLOCK REFERENCES** (Flexible matching):
   - "red block" → red_1 (first available red)
   - "the red one" → red_1
   - "all red blocks" → iterate through all red blocks
   - "second blue block" → blue_2
   - "first", "second", "third" → corresponding number suffix
   - Color names: red, blue, green, yellow

4. **ACTION SEQUENCES**:
   - "swap X and Y" → pick X, place at Y's position, pick Y, place at X's original position
   - "move all X blocks to Y" → loop through all X color blocks, place near Y
   - "build a tower" → stack all blocks at same location with increasing z_offset
   - "arrange in a line" → place blocks with consistent X or Y offset

5. **SMART STACKING**:
   - Before placing, ALWAYS check: stack_height = system_state.get_stack_height(target_x, target_y)
   - Calculate z_offset: z_offset = stack_height * 17.9
   - Get blocks below: stack_below = system_state.get_stack_at_location(target_x, target_y)
   - Update position with blocks_below parameter

6. **SAFETY RULES**:
   - If gripper is holding and user wants to pick another: return held block to original position first
   - Always add time.sleep(0.3) between pick and place operations
   - Always update gripper and block position states after operations

EXECUTION PATTERN EXAMPLES:

Example 1 - Spatial placement "next to":
USER: "place red block next to blue block"
CODE:
# Pick red block
red_block = system_state.get_block('red_1')
dobot.pick_block(red_block['pixel_x'], red_block['pixel_y'])
system_state.update_gripper('red_1')
time.sleep(0.3)
# Place next to blue (+60 X offset)
blue_block = system_state.get_block('blue_1')
target_x = blue_block['pixel_x'] + 60
target_y = blue_block['pixel_y']
stack_height = system_state.get_stack_height(target_x, target_y)
z_offset = stack_height * 17.9
dobot.place_block(target_x, target_y, z_offset)
stack_below = system_state.get_stack_at_location(target_x, target_y)
system_state.update_block_position('red_1', target_x, target_y, z_offset, blocks_below=stack_below)
system_state.update_gripper(None)

Example 2 - Stacking "on top of":
USER: "put green block on top of yellow block"
CODE:
# Pick green block
green_block = system_state.get_block('green_1')
dobot.pick_block(green_block['pixel_x'], green_block['pixel_y'])
system_state.update_gripper('green_1')
time.sleep(0.3)
# Place on top (same X,Y, calculate z_offset)
yellow_block = system_state.get_block('yellow_1')
target_x = yellow_block['pixel_x']
target_y = yellow_block['pixel_y']
stack_height = system_state.get_stack_height(target_x, target_y)
z_offset = stack_height * 17.9
dobot.place_block(target_x, target_y, z_offset)
stack_below = system_state.get_stack_at_location(target_x, target_y)
system_state.update_block_position('green_1', target_x, target_y, z_offset, blocks_below=stack_below)
system_state.update_gripper(None)

Example 3 - Using last location:
USER: "place another block there"
STATE: last_place_location = (300, 200, 17.9)
CODE:
# Find an available block (pick first available)
available_block = system_state.get_block('blue_1')  # or next available
dobot.pick_block(available_block['pixel_x'], available_block['pixel_y'])
system_state.update_gripper('blue_1')
time.sleep(0.3)
# Place at last location
target_x = system_state.last_place_location['x']
target_y = system_state.last_place_location['y']
stack_height = system_state.get_stack_height(target_x, target_y)
z_offset = stack_height * 17.9
dobot.place_block(target_x, target_y, z_offset)
stack_below = system_state.get_stack_at_location(target_x, target_y)
system_state.update_block_position('blue_1', target_x, target_y, z_offset, blocks_below=stack_below)
system_state.update_gripper(None)

CRITICAL REMINDERS:
- Always check stack_height before placing
- Always update both gripper and block position states
- Use spatial offsets correctly (next to = +60 X, left = -60 X, etc.)
- Add time.sleep(0.3) between pick and place

Generate executable Python code for:
"""
    
    def generate_code(self, user_prompt, system_state):
        """Generate Python code from natural language"""
        state_summary = system_state.get_state_summary()
        system_prompt = self.system_prompt_template.format(state_summary=state_summary)
        
        messages = [
            SystemMessage(content=system_prompt),
            HumanMessage(content=user_prompt)
        ]
        
        try:
            print(f"\n[LLM] Analyzing: '{user_prompt}'")
            print(f"[LLM] Current state: {system_state.gripper_status}")
            
            response = self.llm.invoke(messages)
            generated_code = response.content.strip()
            
            # Clean up markdown
            if "```python" in generated_code:
                generated_code = generated_code.split("```python")[1].split("```")[0].strip()
            elif "```" in generated_code:
                generated_code = generated_code.split("```")[1].split("```")[0].strip()
            
            print(f"[LLM] ✓ Code generated ({len(generated_code)} chars)")
            return generated_code
            
        except Exception as e:
            print(f"[LLM] ✗ ERROR: {e}")
            import traceback
            traceback.print_exc()
            return None


# ==========================================
# CLASS 6: CODE EXECUTOR
# ==========================================
class CodeExecutor:
    """Validates and safely executes LLM-generated code"""
    
    def __init__(self):
        self.allowed_calls = [
            'dobot.pick_block',
            'dobot.place_block',
            'system_state.update_gripper',
            'system_state.update_block_position',
            'system_state.get_block',
            'system_state.get_stack_at_location',
            'system_state.get_stack_height',
            'time.sleep'
        ]
    
    def validate_code(self, code_string):
        """Validate code against whitelist"""
        try:
            tree = ast.parse(code_string)
            
            for node in ast.walk(tree):
                if isinstance(node, ast.Call):
                    if isinstance(node.func, ast.Attribute):
                        call_name = f"{ast.unparse(node.func.value)}.{node.func.attr}"
                        
                        allowed = False
                        for allowed_call in self.allowed_calls:
                            if call_name == allowed_call:
                                allowed = True
                                break
                        
                        if not allowed:
                            print(f"[Validator] ✗ Blocked: {call_name}")
                            return False
                
                if isinstance(node, (ast.Import, ast.ImportFrom)):
                    module = node.names[0].name if hasattr(node, 'names') else node.module
                    if module not in ['time']:
                        print(f"[Validator] ✗ Blocked import: {module}")
                        return False
            
            print(f"[Validator] ✓ Code validated")
            return True
            
        except SyntaxError as e:
            print(f"[Validator] ✗ Syntax error: {e}")
            return False
        except Exception as e:
            print(f"[Validator] ✗ Validation error: {e}")
            return False
    
    def execute_code(self, code_string, dobot, system_state):
        """Execute validated code in controlled environment"""
        
        if not self.validate_code(code_string):
            print("[Executor] Code validation failed, NOT executing")
            return False
        
        safe_globals = {
            'dobot': dobot,
            'system_state': system_state,
            'time': time,
            '__builtins__': {
                'print': print,
                'len': len,
                'range': range,
                'int': int,
                'float': float,
                'str': str,
                'round': round,
            }
        }
        
        try:
            print("\n[Executor] Executing code...")
            print("-" * 70)
            exec(code_string, safe_globals)
            print("-" * 70)
            print("[Executor] ✓ Execution complete")
            return True
            
        except Exception as e:
            print(f"\n[Executor] ✗ EXECUTION ERROR: {e}")
            import traceback
            traceback.print_exc()
            return False


# ==========================================
# CLASS 7: ENHANCED ORCHESTRATOR WITH VOICE INPUT
# ==========================================
class PickPlaceOrchestrator:
    """Main system coordinator with persistent memory and voice input"""
    
    def __init__(self):
        self.dobot = DobotController()
        self.detector = BlockDetector()
        self.system_state = SystemState()
        self.llm = LLMCodeGenerator(GROQ_API_KEY)
        self.executor = CodeExecutor()
        self.voice = VoiceInput(GROQ_API_KEY)
        self.recording_thread = None
    
    def auto_update_blocks(self):
        """Auto-capture and update block positions"""
        print("\n" + "="*70)
        print("🔄 AUTO-UPDATING BLOCK POSITIONS...")
        print("="*70)
        
        self.dobot.go_home()
        time.sleep(0.5)
        
        captured_blocks = self.detector.auto_capture_blocks(display_duration=2.0)
        
        if captured_blocks and len(captured_blocks) > 0:
            print(f"\n[Camera] Detected {len(captured_blocks)} blocks")
            
            for block in captured_blocks:
                block_id = block['global_id']
                if block_id in self.system_state.blocks:
                    self.system_state.blocks[block_id]['pixel_x'] = block['pixel_x']
                    self.system_state.blocks[block_id]['pixel_y'] = block['pixel_y']
                else:
                    self.system_state.blocks[block_id] = {
                        'color': block['color'],
                        'id': block['id'],
                        'pixel_x': block['pixel_x'],
                        'pixel_y': block['pixel_y'],
                        'original_x': block['pixel_x'],
                        'original_y': block['pixel_y'],
                        'current_position': {'x': block['pixel_x'], 'y': block['pixel_y'], 'z': 0},
                        'stack_level': 0,
                        'blocks_below': []
                    }
            
            self.system_state.save_state()
            print(f"\n[System] ✓ Block positions updated and saved")
        else:
            print(f"\n[Camera] ⚠️ No blocks detected (keeping previous positions)")
    
    def get_voice_input(self):
        """Get voice input from user with threaded recording"""
        def record_audio():
            """Background thread for recording"""
            while self.voice.is_recording:
                self.voice.record_chunk()
        
        print("\n" + "="*70)
        print("🎤 VOICE INPUT MODE")
        print("="*70)
        print("Press ENTER to start recording...")
        input()
        
        if self.voice.start_recording():
            print("🔴 RECORDING... (Press ENTER when finished speaking)")
            self.recording_thread = threading.Thread(target=record_audio, daemon=True)
            self.recording_thread.start()
            
            input()
            
            print("⏹️  Stopping recording...")
            if self.voice.stop_recording():
                if self.recording_thread:
                    self.recording_thread.join(timeout=1.0)
                
                print("⏳ Transcribing audio...")
                transcribed_text = self.voice.transcribe()
                
                if transcribed_text:
                    print(f"\n✓ You said: \"{transcribed_text}\"")
                    return transcribed_text
                else:
                    print("\n✗ Transcription failed - please try again")
                    return None
            else:
                print("\n✗ Failed to save recording")
                return None
        else:
            print("\n✗ Failed to start recording - check microphone")
            return None
    
    def initialize(self):
        """Initialize all components with state loading"""
        print("\n" + "="*70)
        print(" ENHANCED SYSTEM INITIALIZATION - WITH VOICE INPUT")
        print("="*70)
        
        # Try to load previous state
        print("\n[STEP 0/3] LOADING PREVIOUS STATE")
        print("-" * 70)
        if self.system_state.load_state():
            print("\n✓ Previous state loaded successfully!")
            print(f"   - {len(self.system_state.blocks)} blocks remembered")
            print(f"   - {len(self.system_state.conversation_history)} commands in history")
            
            use_saved = input("\nUse saved state? (y/n): ").strip().lower()
            if use_saved == 'y':
                print("[System] Using saved state, skipping block detection")
                
                # Still need to connect Dobot
                print("\n[STEP 1/2] DOBOT CONNECTION")
                print("-" * 70)
                if not self.dobot.connect():
                    print("\n✗ FATAL: Dobot connection failed")
                    sys.exit(1)
                
                print("\n[STEP 2/2] POSITIONING")
                print("-" * 70)
                self.dobot.go_home()
                
                print("\n" + "="*70)
                print("✓ INITIALIZATION COMPLETE (USING SAVED STATE)")
                print("="*70)
                return
        
        # Fresh initialization
        print("\n[STEP 1/3] DOBOT CONNECTION")
        print("-" * 70)
        if not self.dobot.connect():
            print("\n✗ FATAL: Dobot connection failed")
            sys.exit(1)
        
        print("\n[STEP 2/3] POSITIONING")
        print("-" * 70)
        self.dobot.go_home()
        time.sleep(1)
        
        print("\n[STEP 3/3] BLOCK DETECTION")
        print("-" * 70)
        detected_blocks = self.detector.detect_all_blocks_live()
        
        if detected_blocks is None or len(detected_blocks) == 0:
            print("\n✗ FATAL: No blocks detected")
            self.dobot.close()
            sys.exit(1)
        
        self.system_state.initialize_blocks(detected_blocks)
        
        print("\n" + "="*70)
        print("✓ INITIALIZATION COMPLETE")
        print("="*70)
    
    def run_interactive_loop(self):
        """Main interactive command loop with voice support"""
        print("\n" + "="*70)
        print(" READY FOR COMMANDS - ENHANCED MODE WITH VOICE")
        print("="*70)
        print("\n✨ NEW FEATURES:")
        print("  • Voice input (speak your commands)")
        print("  • Text input (type commands)")
        print("  • Persistent memory across sessions")
        print("  • Advanced spatial understanding")
        print("  • Automatic stack detection")
        print("\nInput options:")
        print("  • 'v' or 'voice' - Use voice input")
        print("  • Type command directly for text input")
        print("\nSpatial commands supported:")
        print("  • 'place X next to Y'")
        print("  • 'put X on top of Y'")
        print("  • 'move X left of Y'")
        print("  • 'place X between Y and Z'")
        print("\nSpecial commands:")
        print("  • 'status' - Show current state")
        print("  • 'history' - Show command history")
        print("  • 'stacks' - Show all stacks")
        print("  • 'home' - Return to home")
        print("  • 'open camera' - Manual camera view")
        print("  • 'reset state' - Clear saved state")
        print("  • 'quit' - Exit")
        print("="*70 + "\n")
        
        while True:
            try:
                user_input = input("\n[You] 'v' for voice OR type command: ").strip()
                
                if not user_input:
                    continue
                
                # Handle quit
                if user_input.lower() in ['quit', 'exit', 'q']:
                    print("\n[System] Shutting down...")
                    break
                
                # Handle voice input
                elif user_input.lower() in ['v', 'voice']:
                    user_prompt = self.get_voice_input()
                    if not user_prompt:
                        print("Voice input failed, try again")
                        continue
                    
                    # Confirm transcription
                    confirm = input(f"\nProceed with command: \"{user_prompt}\"? (y/n/retry): ").strip().lower()
                    if confirm == 'retry':
                        continue
                    elif confirm != 'y':
                        print("Cancelled")
                        continue
                
                # Handle special commands
                elif user_input.lower() == 'status':
                    print("\n" + "="*70)
                    print(self.system_state.get_state_summary())
                    print("="*70)
                    continue
                
                elif user_input.lower() == 'history':
                    print("\n" + "="*70)
                    print("COMMAND HISTORY:")
                    print("-" * 70)
                    for i, entry in enumerate(self.system_state.conversation_history, 1):
                        print(f"{i}. '{entry['prompt']}'")
                        print(f"   → {entry['action']} at {entry['timestamp']}")
                        if entry.get('details'):
                            print(f"   Details: {entry['details']}")
                    print("="*70)
                    continue
                
                elif user_input.lower() == 'stacks':
                    print("\n" + "="*70)
                    print("CURRENT STACKS:")
                    print("-" * 70)
                    if self.system_state.stack_map:
                        for loc_key, stack_blocks in self.system_state.stack_map.items():
                            if len(stack_blocks) > 1:
                                print(f"Location {loc_key}:")
                                for i, block_id in enumerate(stack_blocks):
                                    print(f"  Level {i}: {block_id}")
                    else:
                        print("No stacks detected")
                    print("="*70)
                    continue
                
                elif user_input.lower() == 'home':
                    self.dobot.go_home()
                    continue
                
                elif user_input.lower() == 'open camera':
                    self.dobot.go_home()
                    time.sleep(0.5)
                    captured_blocks = self.detector.detect_all_blocks_live()
                    if captured_blocks:
                        for block in captured_blocks:
                            block_id = block['global_id']
                            if block_id in self.system_state.blocks:
                                self.system_state.blocks[block_id]['pixel_x'] = block['pixel_x']
                                self.system_state.blocks[block_id]['pixel_y'] = block['pixel_y']
                        self.system_state.save_state()
                        print(f"\n✓ Updated {len(captured_blocks)} blocks")
                    continue
                
                elif user_input.lower() == 'reset state':
                    confirm = input("Are you sure? This will delete saved state (y/n): ").strip().lower()
                    if confirm == 'y':
                        if STATE_FILE.exists():
                            STATE_FILE.unlink()
                            print("[System] ✓ State file deleted")
                        self.system_state = SystemState()
                        print("[System] ✓ State reset - please re-detect blocks")
                    continue
                
                # Text input
                else:
                    user_prompt = user_input
                
                # Generate code from LLM
                generated_code = self.llm.generate_code(user_prompt, self.system_state)
                
                if generated_code is None:
                    print("[System] Failed to generate code")
                    continue
                
                # Show code
                print("\n" + "="*70)
                print("GENERATED CODE:")
                print("-" * 70)
                print(generated_code)
                print("="*70)
                
                # Confirm execution
                confirm = input("\nExecute this code? (y/n/show): ").strip().lower()
                
                if confirm == 'show':
                    print("\n" + generated_code)
                    confirm = input("\nExecute? (y/n): ").strip().lower()
                
                if confirm != 'y':
                    print("[System] Execution cancelled")
                    continue
                
                # Execute
                success = self.executor.execute_code(generated_code, self.dobot, self.system_state)
                
                if success:
                    self.system_state.add_to_history(
                        user_prompt,
                        "Success",
                        details={'code_length': len(generated_code), 'input_type': 'voice' if user_input.lower() in ['v', 'voice'] else 'text'}
                    )
                    print("\n✓ Command completed successfully")
                    
                    # Auto-update
                    self.auto_update_blocks()
                else:
                    self.system_state.add_to_history(user_prompt, "Failed")
                    print("\n✗ Command failed")
                    self.dobot.go_home()
                
            except KeyboardInterrupt:
                print("\n\n[System] Interrupted by user")
                break
            except Exception as e:
                print(f"\n[System] ✗ ERROR: {e}")
                import traceback
                traceback.print_exc()
        
        # Cleanup
        print("\n[System] Cleanup...")
        try:
            self.dobot.go_home()
        except:
            pass
        
        self.dobot.close()
        self.voice.cleanup()
        print("\n✓ System shutdown complete")
        print(f"✓ State saved to {STATE_FILE}")
        print("="*70)
    
    def run(self):
        """Main entry point"""
        try:
            self.initialize()
            self.run_interactive_loop()
        except Exception as e:
            print(f"\n✗ FATAL ERROR: {e}")
            import traceback
            traceback.print_exc()
            try:
                self.dobot.close()
                self.voice.cleanup()
            except:
                pass


# ==========================================
# MAIN ENTRY POINT
# ==========================================
if __name__ == "__main__":
    print("""
╔══════════════════════════════════════════════════════════╗
║  LLM-POWERED DOBOT SYSTEM v3.2 - VOICE ENHANCED         ║
║                                                          ║
║  ✨ FEATURES:                                            ║
║     • Voice Input (Groq Whisper API)                    ║
║     • Text Input                                         ║
║     • Persistent Memory (JSON)                           ║
║     • Advanced Spatial Understanding                     ║
║     • Stack Detection & Auto Z-Offset                    ║
║     • Contextual Understanding                           ║
║     • Natural Language Commands                          ║
║     • Command History Tracking                           ║
║                                                          ║
║  State File: dobot_state.json (next to main.py)          ║
║              dobot_state.json                           ║
╚══════════════════════════════════════════════════════════╝
    """)
    
    print(f"\n📁 State File: {STATE_FILE}")
    if STATE_FILE.exists():
        print(f"✓ Found existing state file (will offer to load)")
    else:
        print(f"ℹ No saved state (will create new)")
    
    print("\n⚙️  Configuration:")
    print(f"   Dobot: {DOBOT_PORT}")
    print(f"   Camera: {CAMERA_INDEX}")
    print(f"   Block Height: {BLOCK_HEIGHT}mm")
    print(f"   Voice API: Groq Whisper")
    
    proceed = input("\n▶ Start system? (y/n): ").strip().lower()
    
    if proceed == 'y':
        orchestrator = PickPlaceOrchestrator()
        orchestrator.run()
    else:
        print("\nExiting.")
