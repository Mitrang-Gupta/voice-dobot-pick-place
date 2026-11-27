# Voice-Controlled Block Manipulation with Dobot Magician Lite

Speak or type a command ("put the red block on the blue block") and the Dobot Magician Lite picks and places coloured blocks. A camera finds the blocks, Groq Whisper turns speech into text, and a Groq LLM turns the command into robot actions.

RS1 Final Lab, Arizona State University.

## Demo

[demo_video.mp4](demo_video.mp4)

## How it works

1. **Camera:** a top-down camera detects red, green, blue and yellow blocks (OpenCV HSV colour masks).
2. **Voice:** PyAudio records from the microphone. Groq `whisper-large-v3-turbo` transcribes it.
3. **LLM:** Groq `llama-3.3-70b-versatile` writes short Python using a small set of robot functions (`pick_block`, `place_block`, state updates). It understands spatial words like "next to", "on top of", "between" and "back to its original position".
4. **Safety check:** the generated code is checked against an allow-list of calls and shown to you. It runs only after you type `y`.
5. **Robot:** pixel coordinates are converted to Dobot coordinates with an affine calibration. The arm picks with the suction cup and stacks blocks at the right height.
6. **Memory:** block positions, stacks and command history are saved in `dobot_state.json`, so the system remembers the scene between runs.

## Files

| File | What it is |
|---|---|
| `main.py` | The full system: camera, voice, LLM, safety check and robot control |
| `speech_to_text.py` | Standalone microphone and Groq Whisper test |
| `dobot_state.json` | Saved scene state from a lab session |
| `Final Lab Report.pdf` | Lab report |
| `demo_video.mp4` | Demo video |

## Setup

Hardware: Dobot Magician Lite with suction cup (USB), a top-down USB camera, a microphone.

```bash
sudo apt install portaudio19-dev
pip install -r requirements.txt
```

On Linux, allow access to the robot's serial port, then log out and back in:

```bash
sudo usermod -aG dialout $USER
```

Put your Groq API key (from console.groq.com) in `main.py` and `speech_to_text.py`:

```python
GROQ_API_KEY = "your_api_key"
```

Check these settings at the top of `main.py` for your setup:

- `DOBOT_PORT` (default `/dev/ttyACM0`)
- `CAMERA_INDEX` (default `2`)
- `CALIBRATION_POINTS` (redo for your camera position)
- `PICK_HEIGHT` / `PLACE_HEIGHT`

## Run

```bash
python3 main.py
```

- Type a command, or `v` to speak one.
- Other commands: `status`, `history`, `stacks`, `home`, `open camera`, `reset state`, `quit`.

To test only the microphone and transcription:

```bash
python3 speech_to_text.py
```
