const startTitle = "Cast to Looking Glass Go";
chrome.runtime.onInstalled.addListener(() => {
  chrome.contextMenus.create({id: "cast", title: startTitle, contexts: ["all"]});
});

async function status(active, error = "") {
  const title = active ? "Stop casting to Looking Glass Go" : startTitle;
  await chrome.action.setTitle({title: error || title});
  await chrome.action.setPopup({popup: error ? "help.html" : ""});
  await chrome.action.setBadgeText({text: error ? "!" : active ? "ON" : ""});
  await chrome.contextMenus.update("cast", {title});
}

// Chrome 116+ keeps the worker alive while the WebSocket exchanges data.
let current;
let busy = false;
let closing = Promise.resolve();

function finish(session, error = "") {
  if (current !== session) return;
  current = null;
  // Release the local streamer's single client slot before another cast.
  const socket = session.socket;
  const released = new Promise(resolve => {
    if (socket.readyState === WebSocket.CLOSED) return resolve();
    const timeout = setTimeout(resolve, 1200);
    socket.addEventListener("close", () => {
      clearTimeout(timeout);
      resolve();
    }, {once: true});
    socket.close();
  });
  closing = Promise.all([released, status(false, error)]);
  session.port?.disconnect();
  return closing;
}

// Tab teardown can race both the player port and an in-flight frame.
chrome.tabs.onRemoved.addListener(tabId => {
  if (current?.tabId === tabId) finish(current);
});

function sendPacket(socket, text, video) {
  if (socket.readyState !== WebSocket.OPEN || socket.bufferedAmount >= (video ? 256000 : 512000)) return;
  // Audio already includes its packet type. Prefix JPEGs with ASCII V.
  const offset = video ? 1 : 0;
  const packet = new Uint8Array(offset + Math.floor(text.replace(/=+$/, "").length * 3 / 4));
  if (video) packet[0] = 86;
  if (packet.setFromBase64) {
    packet.subarray(offset).setFromBase64(text);
  } else {
    const bytes = atob(text);
    for (let i = 0; i < bytes.length; i++) packet[i + offset] = bytes.charCodeAt(i);
  }
  socket.send(packet);
}

chrome.runtime.onConnect.addListener(port => {
  const session = current;
  if (!session || session.port || port.name !== "go-video" ||
      port.sender.tab?.id !== session.tabId || port.sender.frameId !== 0) {
    port.disconnect();
    return;
  }
  session.port = port;
  port.onDisconnect.addListener(() => {
    // Chrome can report a closed document through lastError on normal tab exit.
    void chrome.runtime.lastError;
    session.port = null;
    finish(session);
  });
  port.onMessage.addListener(({jpeg, pcm, error, videoOnly}) => {
    if (session !== current) return;
    if (error) return finish(session, error);
    if (videoOnly !== undefined) {
      session.videoOnly = videoOnly;
      chrome.action.setTitle({title: videoOnly ? "Casting video only: player audio unavailable" : "Stop casting to Looking Glass Go"});
    }
    if (pcm) sendPacket(session.socket, pcm, false);
    if (jpeg) {
      sendPacket(session.socket, jpeg, true);
      try {
        port.postMessage("ack");
      } catch {
        // The page disappeared between delivery and acknowledgement.
        finish(session);
      }
    }
  });
});

async function toggle(tab) {
  if (busy) return {error: "A cast is already starting."};
  busy = true;
  let session;
  try {
    if (current) {
      await finish(current);
      return {ok: true};
    }
    await closing;
    const socket = new WebSocket("ws://127.0.0.1:18765");
    current = session = {socket, tabId: tab.id};
    await new Promise((resolve, reject) => {
      socket.onopen = resolve;
      socket.onerror = () => reject(new Error("Enable Browser Cast in the Go streamer first."));
    });
    if (current !== session) return {error: "Cast disconnected."};
    socket.onclose = () => finish(session);
    socket.onmessage = ({data}) => {
      if (session !== current || !session.port) return;
      if (!["toggle", "play", "pause", "next", "previous"].includes(data)) return;
      try {
        session.port.postMessage({control: data});
      } catch {
        finish(session);
      }
    };
    const [injection] = await chrome.scripting.executeScript({
      target: {tabId: tab.id}, files: ["player.js"]
    });
    if (injection.result) throw new Error(injection.result);
    if (current !== session) return {error: "Cast disconnected."};
    await status(true);
    if (current !== session) {
      await status(false);
      return {error: "Cast disconnected."};
    }
    if (session.videoOnly) await chrome.action.setTitle({title: "Casting video only: player audio unavailable"});
    return {ok: true};
  } catch (error) {
    if (session) await finish(session, error.message);
    else await status(false, error.message);
    return {error: error.message};
  } finally {
    busy = false;
  }
}

chrome.action.onClicked.addListener(toggle);
chrome.contextMenus.onClicked.addListener((_, tab) => toggle(tab));
chrome.runtime.onMessage.addListener((message, sender, reply) => {
  if (sender.url === chrome.runtime.getURL("help.html")) {
    if (message.action === "retry") {
      toggle({id: message.tabId}).then(reply);
      return true;
    }
    if (message.action === "dismiss") {
      status(false).then(() => reply({ok: true}));
      return true;
    }
  }
});
