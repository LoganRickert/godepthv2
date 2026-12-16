(() => {
  // Runs in the extension's isolated world on the user-selected page.
  function findPlayer() {
    const players = [...document.querySelectorAll("video")].filter(v =>
      v.readyState >= 2 && v.videoWidth && v.videoHeight && v.clientWidth && v.clientHeight);
    const area = v => {
      const rect = v.getBoundingClientRect();
      const width = Math.max(0, Math.min(innerWidth, rect.right) - Math.max(0, rect.left));
      const height = Math.max(0, Math.min(innerHeight, rect.bottom) - Math.max(0, rect.top));
      return width * height;
    };
    return players.sort((a, b) => Number(a.paused) - Number(b.paused) || area(b) - area(a))[0];
  }

  let player = findPlayer();
  if (!player) return "Play a video in the active tab first.";
  const port = chrome.runtime.connect({name: "go-video"});
  const canvas = document.createElement("canvas");
  const ctx = canvas.getContext("2d", {alpha: false});
  let pending = 0, stopped = false, callback;
  let lastTime, due;
  const fps = 24;

  // Read only the audio tracks belonging to the same element as the JPEGs.
  let releaseAudio, context, moduleReady, audioHealthy;
  let source, shortPath, reload = false, retries = 0, retryAt = 0;
  const currentShort = () => location.pathname.startsWith("/shorts/") ? location.pathname : "";
  function sourceLoaded() { reload = true; }

  function followSource() {
    source = player.currentSrc;
    shortPath = currentShort();
    reload = false;
    retries = 0;
    startAudio(player);
  }
  async function startAudio(video) {
    releaseAudio?.();
    audioHealthy = null;
    if (!video.captureStream) {
      port.postMessage({videoOnly: true});
      return;
    }
    let stream, node, input, track, closed = false;
    retryAt = performance.now() + 1000;
    audioHealthy = () => !closed && track?.readyState === "live" && !track.muted &&
      context?.state === "running";
    let sending = false;
    let previousMute;
    // Shorts can reset muted after the first PCM packet or during a swipe.
    function keepMuted() {
      if (previousMute !== undefined && !video.muted) video.muted = true;
    }
    function restoreLocalAudio() {
      if (previousMute === undefined) return;
      video.removeEventListener("volumechange", keepMuted);
      video.muted = previousMute;
      previousMute = undefined;
    }
    releaseAudio = () => {
      if (closed) return;
      closed = true;
      restoreLocalAudio();
      if (stream) stream.onaddtrack = stream.onremovetrack = null;
      if (context) context.onstatechange = null;
      if (node) node.port.onmessage = null;
      input?.disconnect();
      node?.disconnect();
      stream?.getTracks().forEach(track => track.stop());
    };
    try {
      stream = video.captureStream();
      // Video frames already come from the canvas. Release the redundant track.
      for (const track of stream.getVideoTracks()) track.stop();
      // Keep the already running audio context across Shorts transitions.
      if (!context) {
        context = new AudioContext({sampleRate: 48000});
        moduleReady = context.audioWorklet.addModule(chrome.runtime.getURL("pcm.js"));
      }
      await moduleReady;
      if (closed) return;
      node = new AudioWorkletNode(context, "pcm", {channelCount: 2, channelCountMode: "explicit"});
      node.connect(context.destination);
      node.port.onmessage = ({data}) => {
        if (!closed && sending && !video.paused && !video.ended) {
          port.postMessage({pcm: btoa(String.fromCharCode(...new Uint8Array(data)))});
          // Element mute leaves captureStream audio intact.
          if (previousMute === undefined) {
            previousMute = video.muted;
            video.addEventListener("volumechange", keepMuted);
          }
          keepMuted();
        }
      };
      function attach() {
        if (closed) return;
        input?.disconnect();
        track = stream.getAudioTracks().find(t => t.readyState === "live");
        if (track) {
          input = context.createMediaStreamSource(new MediaStream([track]));
          input.connect(node);
        }
        sending = !!track && context.state === "running";
        if (!sending) restoreLocalAudio();
        port.postMessage({videoOnly: !sending});
      }
      stream.onaddtrack = stream.onremovetrack = attach;
      context.onstatechange = attach;
      attach();
      await context.resume();
    } catch {
      if (!closed) {
        releaseAudio();
        port.postMessage({videoOnly: true});
      }
    }
  }

  function send(_now, metadata) {
    if (stopped) return;
    callback = player.requestVideoFrameCallback(send);
    if (player.readyState < 2) return;

    // Browser callbacks can arrive a display refresh early or late. Sample
    // the video's presentation timeline instead, allowing for timestamp rounding.
    const time = metadata?.mediaTime ?? player.currentTime;
    const step = (player.playbackRate || 1) / fps;
    if (lastTime === undefined || time < lastTime || time - lastTime > 0.25) {
      due = time;
    }
    lastTime = time;
    if (pending >= 2 || time + 0.001 < due) return;
    const scale = Math.min(1, 960 / Math.max(player.videoWidth, player.videoHeight));
    const w = Math.max(1, Math.round(player.videoWidth * scale));
    const h = Math.max(1, Math.round(player.videoHeight * scale));
    if (canvas.width !== w || canvas.height !== h) {
      canvas.width = w;
      canvas.height = h;
    }
    try {
      ctx.drawImage(player, 0, 0, w, h);
      // Chrome extension ports use JSON. Bound in-flight JPEGs while allowing a delayed acknowledgement.
      port.postMessage({jpeg: canvas.toDataURL("image/jpeg", 0.85).split(",")[1]});
      pending++;
      // Skip missed slots without sending a burst after a stall.
      if (time - due >= step) due = time;
      due += step;
    } catch (error) {
      stop();
      const errorText = "Cannot read this video. It may be cross-origin or protected.";
      // Return startup failures to executeScript before the worker marks the cast active.
      if (metadata) port.postMessage({error: errorText});
      return errorText;
    }
  }

  function stop() {
    if (stopped) return;
    stopped = true;
    player.removeEventListener("loadedmetadata", sourceLoaded);
    releaseAudio?.();
    context?.close();
    clearInterval(heartbeat);
    player.cancelVideoFrameCallback(callback);
    clearInterval(watch);
  }

  // Keep the extension worker alive during pauses, even for silent videos.
  const heartbeat = setInterval(() => port.postMessage({heartbeat: true}), 20000);
  const watch = setInterval(() => {
    if (stopped) return;
    const next = findPlayer();
    if (!next || next.paused || next.ended) return;
    if (next === player) {
      // A new Short may reuse both the element and its blob URL.
      if (reload || source !== player.currentSrc || shortPath !== currentShort()) {
        lastTime = undefined;
        followSource();
      } else if (audioHealthy && performance.now() >= retryAt) {
        if (audioHealthy()) retries = 0;
        else if (retries < 3) {
          retries++;
          startAudio(player);
        }
      }
      return;
    }
    player.removeEventListener("loadedmetadata", sourceLoaded);
    player.cancelVideoFrameCallback(callback);
    player = next;
    player.addEventListener("loadedmetadata", sourceLoaded);
    lastTime = undefined;
    const error = send(performance.now());
    if (error) port.postMessage({error});
    else followSource();
  }, 250);
  player.addEventListener("loadedmetadata", sourceLoaded);
  port.onDisconnect.addListener(stop);
  function changeVideo(forward) {
    const youtube = /(^|\.)youtube\.com$/.test(location.hostname);
    const tiktok = /(^|\.)tiktok\.com$/.test(location.hostname);
    let selector;
    if (youtube && currentShort()) {
      selector = forward ? "#navigation-button-down button, #navigation-button-down" :
                           "#navigation-button-up button, #navigation-button-up";
    } else if (tiktok) {
      selector = forward ? '[data-e2e="arrow-right"], [data-e2e="arrow-down"], button[aria-label="Go to next video"]' :
                           '[data-e2e="arrow-left"], [data-e2e="arrow-up"], button[aria-label="Go to previous video"]';
    } else if (youtube) {
      selector = forward ? ".ytp-next-button" : ".ytp-prev-button";
    } else {
      return;
    }
    const button = [...document.querySelectorAll(selector)].find(el =>
      el.getClientRects().length && !el.disabled && el.getAttribute("aria-disabled") !== "true");
    if (button) {
      (button.querySelector("button") || button).click();
    } else if (tiktok || currentShort()) {
      // Feed layouts without arrow buttons often use a vertical snap scroller.
      const item = player.closest("ytd-reel-video-renderer, [data-e2e=\"recommend-list-item-container\"], article");
      const neighbor = forward ? item?.nextElementSibling : item?.previousElementSibling;
      neighbor?.scrollIntoView({block: "center"});
    }
  }

  port.onMessage.addListener(message => {
    if (message === "ack") {
      pending--;
      return;
    }
    if (stopped) return;
    const command = message?.control;
    if (command === "toggle" || command === "play" || command === "pause") {
      if (command === "play" || (command === "toggle" && player.paused)) {
        player.play().catch(() => {}); // A page can require a local user gesture.
      } else {
        player.pause();
      }
    } else if (command === "next" || command === "previous") {
      changeVideo(command === "next");
    }
  });
  const error = send(performance.now());
  if (!error) followSource();
  return error || null;
})();
