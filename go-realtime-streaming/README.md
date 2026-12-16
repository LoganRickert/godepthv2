# Go realtime streaming

This folder streams a video from a host computer to a Looking Glass Go. The host estimates depth with GoDepthV2, weaves a 1440×2560 hologram, and sends adaptive JPEG frames plus 48 kHz stereo audio. A Python listener on the Go waits for that connection, paints the frames, and restores the stock player when the stream ends.

The host streamer does not upload files and does not start or stop the Go process. Those steps use the scripts in this folder, or a copy of `go/` on the Go media volume. Streaming itself uses TCP and UDP only. SSH is optional.

For YouTube or another browser video, see [Browser Cast](#browser-cast). For a local file, use the [GUI](#gui) or [CLI](#cli).

## JPEG profiles for hardware testing

Choose **Encoding** before starting a stream. The CLI uses `--jpeg-mode`. Pillow is a host dependency for the custom profiles.

| GUI | CLI | Go requirement |
|---|---|---|
| Standard JPEG (default) | `standard` | Existing listener |
| Standard JPEG, aligned | `aligned` | Updated listener with the native painter |
| Custom tables only | `tables` | Existing listener |
| Lenticular JPEG (experimental) | `lenticular` | Updated listener with the native painter |
| Hybrid (experimental) | `hybrid` | Rebuilt painter advertising `hybrid_v1` |

For either aligned mode, stop the existing listener, upload the updated Go folder including both ARM libraries, and start it again. Use the supplied stop, upload and start scripts in that order. Load the display's real `visual.json` on the host. The host samples the view-selection shader and selects blue and red offsets independently within six rows of green. The status area shows the offsets. With a placeholder or zero offsets, Lenticular JPEG uses custom tables alone and Standard JPEG, aligned uses an ordinary standard JPEG. Both modes check receiver support before opening a stream. Transmission stays at 100% because the row offsets refer to physical panel coordinates. Pillow is required only for the custom profiles.

Start at depth 200, source 100%, transmission 100%, minimum Auto, maximum 100 and 33.6 Mbps (175 KB per frame). Compare the same scene across the four modes. Watch Painted FPS, Pending, Late, paint time and color fringing at the top and bottom edges. The custom modes start at a bandwidth-dependent quality and allow Auto to drop to 1. Standard JPEG and Standard JPEG, aligned keep the standard Auto floor of 15. Explicit floors still apply. Quality numbers are not directly comparable between quantization profiles. The encoded JPEGs are independently decodable and no previous frame is needed.

To separate alignment from the custom tables, set both quality sliders to 40 and run the same clip in all four modes. Read JPEG Size, Sent, Need at 24 FPS, JPEG, Send Latency, Decode, and Paint. Those numbers are already on the status panel.

Hybrid keeps those standard JPEG tables and asks the Go to reuse the framebuffer. A still frame sends an empty skip. A small change sends one JPEG of the 32×32 tiles that moved, plus a 450-byte bitmap. Continuous motion can send a residual JPEG centered at 128. A full frame still goes out on the first frame, every 24 frames, after a skipped source frame, and whenever a partial packet would be larger. The status line shows which of those four the last packet used. Rebuild `align32.so` and `align64.so` from `go/align.c` before expecting `hybrid_v1`. An older listener just receives full frames.

## Layout

- [`browser-extension/`](browser-extension/README.md) - Chrome and Edge video capture, player audio, and troubleshooting popup
- `server/go_realtime_streaming/` — host CLI, GUI, weave path, and discovery
- `go/` — listener files that run on a standard Go
- `upload_go_server.*`, `start_go_server.*`, `stop_go_server.*` — copy, start, and stop helpers for POSIX shells, PowerShell, and `cmd`
- `gui_start.bat`, `gui_start.ps1`, `gui_start.sh` — open the host streaming window from this folder's `.venv`
- `.env.example` — local SSH and quilt-export settings. Copy it to `.env` and fill in the Go values.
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
python -m pip install -e "..[weave]"
python -m pip install -e .
```

The parent package supplies `godepthv2`. `..[weave]` installs Cython and Numba. Cython compiles `godepthv2.cy_views` from `../src/godepthv2/cy_views.pyx` at that install. Without Cython the parent package still installs, and the crop and flip path stays in Python. The default checkpoint is `../weights/godepth-v2.pt`. Keep `.venv/` local; Git already ignores it.

If PowerShell blocks `Activate.ps1`, run the same commands with `.venv\Scripts\python.exe`. After activation, `go-realtime-streaming`, `go-realtime-streaming-gui`, and `godepth-export` are on `PATH`. `godepth-export photo.jpg --output quilt.png` writes one quilt. `godepth-export clip.mp4 --output quilt.mp4` writes a 1440×2304 quilt video at H.264 CRF 23 and copies the source audio when the file has a track. `--crf` changes that quality. Lower is sharper. A still stays at 1440×2560, the same size as the live JPEG stream.

The host also needs `ffmpeg` and `ffprobe` on `PATH`. The window checks for them at startup and stops with a message if either one is missing. A plain `pip install torch` on Windows installs the CPU build.

Depth uses CUDA when that GPU is present, and Apple MPS on a Mac. The stats table shows `CUDA`, `MPS`, or `Off`. The weave path stays on OpenGL through `moderngl`.

Optional Numba splat acceleration, installed into this package. Cython is part of the parent `weave` extra above, not this extra.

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

The listener waits. It does not take the panel until a video connection arrives. `go/config.json` holds the listen ports, so those values can be changed from the SD card or USB stick. Playback opens the USB 3.5 mm adapter by its card id, `Device`. When the adapter is unplugged, playback opens the HDMI headphone output, `ahubhdmi`. Set `audio_device` in that file only when neither card is present.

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
- `--zoom` crop scale. `1.00` fits the entire video. The default is `1.00`.
- `--focus` 0–1 plane. Omit it to use the upper-middle median.
- `--depth` 0–200, default 150. Gain is `depth / 200`. Depth 200 is the full Go shift.
- `--depth-ease` 0–100, default 80. Zero keeps a straight line. Higher values keep the shift at the focus and reduce it in front of and behind the focus.
- `--volume-db` default `-18`
- `--min-jpeg-quality` lowest JPEG quality up to the current maximum. Omit for Auto.
- `--source-percent` view resolution from 50 to 100 (default 100).
- `--transmission-percent` JPEG resolution preset of 50, 53, 62, 80, 89 or 100 (default 100).
- `--max-video-mbps` adaptive video target from 1 to 120 Mbps (default 38.4).
- `--max-jpeg-quality` highest JPEG quality from 1 to 100 (default 80).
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

### Browser Cast

1. [Install the streamer](#install), [upload the Go listener](#upload-the-go-listener), and [start it](#start-and-stop-the-listener). Load the [unpacked extension](browser-extension/README.md) in Chrome or Edge on the same computer as the GUI.
2. Select the Go and its [calibration file](#calibration). Check **Browser Cast**. The **Cast ready** button is a status indicator. The app listens locally and connects to the Go when it receives the first video frame.
3. Play a video in the foreground tab. Click the extension's cube icon or right-click the page and select **Cast to Looking Glass Go**. On YouTube, right-click outside the player to see the browser menu.
4. Click the icon again or press **Stop** in the GUI. The app returns to **Cast ready** automatically. Leave **Browser Cast** checked to accept another cast at any time. Uncheck it to stop listening and return to local files.

The Go's 30-second last-frame hold is independent of browser readiness. After the hold, the stock player resumes and you can still start another cast. No local video file is required. The preview shows the last local file, if any. Browser video starts centered. Use **X Position** to pan once zooming crops the sides. The default zoom of **1.00** shows the whole video.

If the icon shows **!**, click it for troubleshooting steps and **Retry on this tab**. See the [extension guide](browser-extension/README.md#troubleshooting) for capture limits and diagnostics.

### Go side buttons

During a stream, press **Play/Pause** to pause or resume. **Next** and **Back** change videos without seeking. In the desktop GUI, local files follow filename order in the same folder and stop at either end. The single-file CLI supports pause and resume only.

For browser controls, reload the [extension](browser-extension/README.md) and restart the GUI after updating both. YouTube and TikTok navigation depends on the page offering a matching control or adjacent feed item. A full page reload ends the cast. The Go also needs the updated listener. See [listener setup](go/README.md#side-buttons).

### Local files

With **Browser Cast** unchecked, select or drop a video. The preview shows the first frame with the current **Zoom** and **X Position**. Choose **Send to Go** to start or **Stop** to finish. Dropping another video during playback switches clips after shutdown. The button shows **Waiting...** during discovery and shutdown.

The host does not need to keep sending frames between clips. When a stream ends, the Go keeps the last frame and leaves the stock player stopped for 30 seconds. In local file mode the status bar counts that hold down. During the hold, **Send to Go** can start the same clip or a different clip. If no new stream arrives, the listener restores the stock player.

The calibration row shows the selected file, a file button, and **Clear**. Clear returns to the built-in placeholder. A calibration change is used the next time a clip is sent. The window remembers the last video and the last calibration file, including a file that was dropped in. Clear forgets the calibration file. A remembered file is loaded again the next time the window opens, if that file is still there.

Zoom and X Position are under **Live**. At `1.00`, the entire source fits the 9:16 panel. Wider videos have bars above and below, and narrower videos have bars at the sides. New files default to `1.00`. Click **Fit to height** beside **Zoom** to fill the panel vertically with the current video. This crops the sides of wide videos. For browser casts, the button becomes available after the first frame arrives. Zoom and X Position apply on the next frame. Zoom keeps the current X center. Click **Center** beside **X Position** to recenter the video without changing zoom. Auto Focus, Depth, Depth Ease, and Volume are also under **Live**. Those apply on the next frame or audio packet. **Min JPEG Quality** is under Volume and starts on Auto. Auto uses 15 for Standard JPEG and 1 for custom profiles. A set value is the lowest quality the encoder may use, and it applies on the next frame. **Max JPEG Quality** starts at 80 and can be raised to 100 during playback. The controller only raises quality when bandwidth permits. Lowering the maximum also caps the minimum, including Auto. Set both sliders to the same value to test fixed quality. High fixed values can cause dropped frames. **Max Video Bandwidth** sets the live video target in 0.1 Mbps increments. The encoder adjusts JPEG quality to approach the target. Individual frames and a high JPEG minimum can exceed it. Allow extra bandwidth for audio and network overhead. **Loop** is below the resolution sliders and starts enabled. When the clip finishes, it starts again from the beginning. Stop still ends the stream.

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

1. Frame the visible 140×256 tile for the 9:16 display, then add 18 pixels of parallax context on each side for the 176×256 depth input.
2. Run GoDepthV2 depth.
3. Splat the 66 views on the CPU.
4. Flip the original 140×256 views and upload them as a texture array.
5. Sample that array with `sampler2DArray` linear filtering onto the 1440×2560 weave.
6. Encode one adaptive 4:2:0 JPEG per frame.

Restart the host app after updating. The streamer defaults to passive OpenMP waiting, zero Intel OpenMP block time, and half the logical CPU count (at least one and at most six Numba workers). Set `OMP_WAIT_POLICY`, `KMP_BLOCKTIME`, or `NUMBA_NUM_THREADS` before launch to override these defaults. CUDA inference also caps Torch CPU threads at two.

Update and restart the Go listener to enable receiver diagnostics and event-driven painting. Older listeners still work with host-side FPS estimates. The updated listener measures receive, decode and paint rates over the last five seconds using event timestamps. Decode time is per JPEG across four parallel workers. Paint time measures the framebuffer copy. Pending counts queued, decoding and decoded frames awaiting display. Received minus painted also includes failed frames. Late counts gaps between paints longer than 62.5 ms since the stream began. A gap can originate anywhere in the stream.

Both resolution sliders start at 100% and apply during playback. **Source Resolution** downsamples each of the 66 views independently after depth estimation and splatting. Try 75% with transmission at 100% to soften detail while keeping the weave aligned to the panel.

**Transmission Resolution** downsamples the finished weave before JPEG compression. The slider shows the rounded percentage and exact JPEG dimensions. Its six presets correspond to TurboJPEG scaling factors that fill the existing 1440 x 2560 framebuffer during decode. Start at 89% or 80% with source at 100%. Reduced transmission can cause ghosting or weaken depth. Restore 100% if that happens or if the decoder on your Go does not scale correctly. Check Painted FPS as scaled decode can cost more CPU.

Realtime streaming targets 24 FPS. **Async GPU readback** defaults to on for CUDA and Apple MPS and off for CPU. The streamer tests buffered OpenGL transfers at startup and falls back to direct readback if the test fails. Override the checkbox before streaming or pass `--async-readback` or `--no-async-readback` on the command line. Async readback adds one frame of video delay (about 42 ms) and uses two extra GPU buffers (about 21 MiB total at 1440 x 2560). Leave it off if memory is tight or audio sync suffers.

The live timings average up to 120 recent samples per stage. Read wait measures time waiting for prefetched video. Depth includes disparity shaping, Views includes packing, and Weave includes upload, drawing, readback and flipping. In async mode the weave time includes collecting the previous frame. JPEG and network sends run on separate threads, so their times overlap rendering. Queue counts show current occupancy out of two slots each. Compare skipped and dropped frames and Painted FPS on the Go when testing both modes.

The encoder optimizes JPEG Huffman tables per frame. Those tables are about a fifth smaller than the JPEG standard tables at the same pixels, and building them costs a few milliseconds. A frame already waiting does not turn that off. The encoder uses the standard tables for one second only after a single encode takes longer than a whole frame. Higher depth can still lower the adaptive quality because adjacent woven pixels sample more widely displaced views, even where the splat has no holes.

The adaptive controller uses a default video target of 38.4 Mbps (200,000 bytes per frame at 24 FPS), default quality 15–80, a standard start quality of 35, and a three-frame JPEG size average. **Sent** measures JPEG payloads accepted by the host TCP socket over the same five-second window as Sender FPS. Socket buffering can temporarily make this differ from the rate received on the Go. **Need at 24 FPS** projects the current JPEG sizes to full speed. **Budget** shows the lower of the slider target and the temporary limit learned during sustained slow sends. The controller gradually probes for more capacity after congestion. All three values exclude audio and protocol overhead. A forced JPEG minimum can exceed the budget and reduce FPS. The controller allows a 2% tolerance around the target and samples queue occupancy before enqueueing the current JPEG. Slow sends can still force immediate reductions.

Video uses TCP port 8766. Audio uses TCP port 8767. The listener status port is 8768. During playback the Go tolerates brief timing jitter. Moderate drift must persist for three consecutive 40 ms chunks before correction. The listener only skips a moderately late chunk when another is queued. Clock errors of 240 ms or more trigger immediate correction. The status field `audio_dropped` counts skipped chunks for the session.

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

For browser capture, audio sync, and receiver tests, install the development dependencies in the streamer environment. Run these commands from this folder with Node.js available for the JavaScript tests.

```bash
python -m pip install -e ".[dev]"
python -m pytest tests/test_cast.py tests/test_audio_sync.py tests/test_receiver.py
node tests/cast_buttons.test.js
node tests/cast_audio.test.js
node tests/cast_help.test.js
node tests/cast_pacing.test.js
```

The checks cover packet framing, DISC reply parsing, default calibration, depth/ease math, and `.env` loading. Repository hygiene still rejects private addresses, local user paths, camera clip names, and sample videos. A local gitignored `.env` stays out of that scan.

## License

Apache License, Version 2.0. Keep the Apache-2.0 attribution for Depth Anything V2 Small. The released GoDepthV2 checkpoint in `../weights/godepth-v2.pt` was trained from random initialization.
