# Go realtime streaming

This folder streams a video from a host computer to a Looking Glass Go. The host estimates depth with GoDepthV2, weaves a 1440×2560 hologram, and sends adaptive JPEG frames plus 48 kHz stereo audio. A Python listener on the Go waits for that connection, paints the frames, and restores the stock player when the stream ends.

The host streamer does not upload files and does not start or stop the Go process. Those steps use the scripts in this folder, or a copy of `go/` on the Go media volume. Streaming itself uses TCP and UDP only. SSH is optional.

## Layout

- `server/go_realtime_streaming/` — host CLI, GUI, weave path, and discovery
- `go/` — listener files that run on a standard Go
- `upload_go_server.*`, `start_go_server.*`, `stop_go_server.*` — copy, start, and stop helpers for POSIX shells, PowerShell, and `cmd`
- `gui_start.bat`, `gui_start.ps1`, `gui_start.sh` — open the host streaming window from this folder's `.venv`
- `.env.example` — local SSH settings template. Copy it to `.env` and fill in the Go values.
- `go_ssh.ps1`, `go_ssh.sh`, `go_ssh_askpass.cmd`, `go_ssh_askpass.sh` — shared `.env` loading and SSH helpers
- `pyproject.toml` — package file for this folder only

The parent GoDepthV2 package stays separate. Install that package first so `godepthv2` and `weights/godepth-v2.pt` are available.

## Install

Use a Python 3.11+ virtual environment. From this folder:

```bash
python -m venv .venv
```

Activate it on Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

On Windows `cmd`:

```bat
.venv\Scripts\activate.bat
```

On a POSIX shell:

```bash
source .venv/bin/activate
```

Then install the parent GoDepthV2 package and this streamer into that environment:

```bash
python -m pip install --upgrade pip
python -m pip install -e ..
python -m pip install -e .
```

The parent package supplies `godepthv2`. The default checkpoint is `../weights/godepth-v2.pt`. Keep `.venv/` local; Git already ignores it.

If PowerShell blocks `Activate.ps1`, run the same commands with `.venv\Scripts\python.exe`. After activation, `go-realtime-streaming` and `go-realtime-streaming-gui` are on `PATH`.

The host also needs `ffmpeg` and `ffprobe` on `PATH`. The window checks for them at startup and stops with a message if either one is missing. A plain `pip install torch` on Windows installs the CPU build.

Depth uses CUDA when that GPU is present, and Apple MPS on a Mac. The stats table shows `CUDA`, `MPS`, or `Off`. The weave path stays on OpenGL through `moderngl`.

Optional splat acceleration:

```bash
python -m pip install -e ".[fast]"
```

## Upload the Go listener

Copy `.env.example` to `.env` and fill in the local Go values. Git ignores `.env`. The committed example leaves those fields empty.

```bash
GO_USER=
GO_IP=
GO_SSH_KEY=
GO_PASSWORD=
GO_SSH_PORT=22
```

`GO_USER` and `GO_IP` are required unless they are passed on the command line. `GO_SSH_KEY` is the private-key path. `GO_PASSWORD` supplies the SSH password when a key is not used. `GO_SSH_PORT` defaults to 22. Process environment values override `.env`, and command-line user and address override both.

After `.env` is filled in:

```bash
sh upload_go_server.sh
```

```powershell
.\upload_go_server.ps1
```

```bat
upload_go_server.bat
```

The same scripts still accept the SSH user and Go address:

```bash
sh upload_go_server.sh <ssh-user> <go-ip>
```

```powershell
.\upload_go_server.ps1 <ssh-user> <go-ip>
```

```bat
upload_go_server.bat <ssh-user> <go-ip>
```

The upload copies `go/*.py`, `go/config.json`, and the on-device start and stop scripts to `/LKG/realtime-streaming/`. The upload scripts rewrite those `.sh` files with Unix line endings before the copy. That folder sits on the Go media volume. The same files can be copied onto an SD card or USB stick and edited there without SSH. Keep the on-device `.sh` files in Unix line endings.

If SSH is missing, the host is unreachable, key login fails, or the Go asks for a password and the prompt cannot run, the script prints a short error and exits with a non-zero code. The error says that `/LKG/realtime-streaming/` can be copied from the SD card or USB stick.

## Start and stop the listener

Start launches the listener from `/LKG/realtime-streaming/` with `nohup` and then exits. The SSH session does not stay open.

```bash
sh start_go_server.sh
sh stop_go_server.sh
```

```powershell
.\start_go_server.ps1
.\stop_go_server.ps1
```

```bat
start_go_server.bat
stop_go_server.bat
```

These scripts use the same `.env` values and optional `<ssh-user> <go-ip>` arguments as the upload script. If `GO_PASSWORD` is empty and a terminal is attached, `ssh` or `scp` may prompt for a password. If no terminal is attached, no password or key is available, or the prompt is cancelled, the script prints a short error and exits. Start and stop can also be done on the Go:

```bash
sh /LKG/realtime-streaming/start_listener.sh
sh /LKG/realtime-streaming/stop_listener.sh
```

The listener waits. It does not take the panel until a video connection arrives. `go/config.json` holds the listen ports and the audio device, so those values can be changed from the SD card or USB stick. Playback opens the USB 3.5 mm adapter when that card is present. When the adapter is unplugged, playback opens the HDMI headphone output.

The host sends the first audio track this ffmpeg can decode, as 48 kHz stereo. An iPhone clip whose first track is Apple spatial audio (APAC) uses the stereo AAC track in the same file. If none of the tracks can be decoded, the status bar names those codecs and the picture still streams.

## Calibration

A real `visual.json` from the Go is needed for a correct hologram. If no file is given, the streamer uses a built-in placeholder. Screen size is 1440×2560. Pitch, slope, center, and the other weave values are 0. A safe fallback keeps a zero slope from dividing by zero. The streamer does not fetch calibration from the Go.

CLI:

```bash
python -m go_realtime_streaming clip.mp4 --host <go-ip> --calibration path/to/visual.json
```

The GUI has a calibration file picker and accepts a dropped JSON file.

## CLI

From this folder, after the venv is activated and the package is installed:

```bash
python -m go_realtime_streaming clip.mp4 --host <go-ip>
```

If `--host` is omitted, the CLI broadcasts UDP `DISC` on port 8059 and uses the first reply. Other options:

- `--calibration` optional `visual.json`
- `--offset-x` portrait-window origin in source pixels. Omit it to center the window.
- `--zoom` crop scale. `1.0` fits the video width to the frame, so the left and right edges meet. Omit it to fit the video height, so the top and bottom edges meet.
- `--focus` 0–1 plane. Omit it to use the upper-middle median.
- `--depth` 0–200, default 150. Gain is `depth / 200`. Depth 200 is the full Go shift.
- `--depth-ease` 0–100, default 80. Zero keeps a straight line. Higher values keep the shift at the focus and reduce it in front of and behind the focus.
- `--volume-db` default `-18`
- `--min-jpeg-quality` lowest JPEG quality from 1 to 40. Omit it to leave quality automatic.
- `--checkpoint` default `../weights/godepth-v2.pt`

The CLI connects to the already-running listener and streams until the clip ends or Ctrl+C. If the listener is not running, the connection is refused, or discovery finds no Go, the CLI prints the error and exits.

## GUI

From this folder:

```bash
sh gui_start.sh
```

```powershell
.\gui_start.ps1
```

```bat
gui_start.bat
```

These scripts use `.venv` in this folder. The window starts with GoDepthV2. Pass `--model v2m` or `--model v2s` to start with GoDepthV2M or GoDepthV2S. `--checkpoint` takes a checkpoint file and overrides `--model`. The Model list in the window can change that choice before the next send.

```bat
gui_start.bat --model v2m
```

After the venv is activated, the window can also be opened with:

```bash
python -m go_realtime_streaming.gui
```

or:

```bash
go-realtime-streaming-gui
```

The window uses a dark theme. The left side accepts a dropped or selected video and shows the portrait crop of the first frame. That canvas fills the left panel and grows when the window grows. Zoom and X Position update that preview as the sliders move. Dropping a video while a clip is already sending stops that clip and starts the new one after the Go has finished the previous stream. The window title is Go Realtime Streamer. The preview does not play the live weave. The top of the right side lists discovered Go addresses and the send button. The button says **Waiting...** while discovery is running or the previous stream is still shutting down. Discovery returns as soon as the Go answers. Stopping a stream closes the decoders immediately, so the button returns to **Send to Go** when those processes exit. When the window is ready, the button says **Send to Go**. **Send to Go** starts the stream and becomes **Stop**. Stop is available at any time. Stop changes the button to **Waiting...** immediately. **Send to Go** returns when that shutdown finishes.

The host does not need to keep sending frames between clips. When a stream ends, the Go keeps the last frame and leaves the stock player stopped for 30 seconds. The status bar counts that hold down. During the hold, **Send to Go** can start the same clip or a different clip. If no new stream arrives, the listener restores the stock player.

The calibration row shows the selected file, a file button, and **Clear**. Clear returns to the built-in placeholder. A calibration change is used the next time a clip is sent. The window remembers the last video and the last calibration file, including a file that was dropped in. Clear forgets the calibration file. A remembered file is loaded again the next time the window opens, if that file is still there.

Zoom and X Position are under **Live**. `1.0` fits the video width to the frame. A new video starts at the zoom where the top and bottom of the video meet the top and bottom of the frame. Zoom and X Position apply on the next frame. Zoom keeps the current X center. Auto Focus, Depth, Depth Ease, and Volume are also under **Live**. Those apply on the next frame or audio packet. **Min JPEG Quality** is under Volume and starts on Auto. Auto keeps the built-in floor of 15. A set value is the lowest quality the encoder may use, and it applies on the next frame. **Loop** is under that slider and starts enabled. When the clip finishes, it starts again from the beginning. Stop still ends the stream.

A table under the live controls shows the stream statistics and keeps the last values after the clip stops:

- Sender FPS and Painted FPS, each averaged over the last 5 seconds
- Frames Sent, Frames Skipped, and Frames Dropped
- JPEG Quality and mean JPEG Size in KB
- Send Latency
- Audio Packets
- GPU device: `CUDA`, `MPS`, or `Off`. Off is shown in red.

Connection and discovery errors appear in the status bar. The window stays open.

## Server path

The default model is GoDepthV2. Each kept frame follows this path:

1. Crop a 176×256 window, with an X offset and a zoom. Zoom 1.0 fits the video width. The default zoom fits the video height.
2. Run GoDepthV2 depth.
3. Splat the 66 views on the CPU.
4. Flip the original 140×256 views and upload them as a texture array.
5. Sample that array with `sampler2DArray` linear filtering onto the 1440×2560 weave.
6. Encode one adaptive 4:2:0 JPEG per frame.

The adaptive controller uses a 45.4 Mbps ceiling, a 1.54 Mbps audio reserve, a 38.4 Mbps / 200,000-byte target, quality 15–40, a start quality of 35, and a 12-frame window. It drops or raises quality from rolling JPEG size, send latency, and queue occupancy.

Video uses TCP port 8766. Audio uses TCP port 8767. The listener status port is 8768.

## Go listener

A standard Go already has Python, `/dev/fb0`, and `libturbojpeg`. The listener does not change firmware, EDID, or display mode. When a video connection arrives, it stops the stock player and paints incoming frames. Audio uses the second port. The listener waits for the first painted frame, skips audio from before that frame, and then feeds the player continuously so playback can start and stay with the picture. When the stream ends or the client disconnects, the listener keeps the last frame and leaves the stock player stopped for 30 seconds. A new connection during that hold starts the next clip on the same panel. If the hold expires, or the stop script signals the listener, the stock player is restored. After that the listener keeps waiting for the next connection until the stop script ends the process.

## Tests

Activate the venv first. From the parent public repository:

```bash
python -m unittest discover -s tests -v
```

From this folder:

```bash
python -m unittest discover -s tests -v
```

The checks cover packet framing, DISC reply parsing, default calibration, depth/ease math, and `.env` loading. Repository hygiene still rejects private addresses, local user paths, camera clip names, and sample videos. A local gitignored `.env` stays out of that scan.

## License

Apache License, Version 2.0. Keep the Apache-2.0 attribution for Depth Anything V2 Small. The released GoDepthV2 checkpoint in `../weights/godepth-v2.pt` was trained from random initialization.
