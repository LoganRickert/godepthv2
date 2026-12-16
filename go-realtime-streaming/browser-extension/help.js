const retry = document.querySelector("#retry");
const dismiss = document.querySelector("#dismiss");

function showError(error) {
  let heading = "Cast couldn’t start";
  let steps;
  if (/Wait for Cast|streamer first/i.test(error)) {
    heading = "Can’t reach the Go streamer";
    steps = [
      "Start the listener on your Go. Open Go Realtime Streamer on this computer and select your Go.",
      "Check Browser Cast. The button should say “Cast ready”. Leave it checked between videos.",
      "Play the video here and click Retry. You can skip Chrome’s Cast device list."
    ];
  } else if (/Play a video|Cannot read this video/i.test(error)) {
    heading = /Cannot read/i.test(error) ? "Can’t read this video" : "No playing video found";
    steps = [
      "Open the video on its own page and press Play. Keep the tab visible. Protected or embedded videos may be unavailable.",
      "Make sure Browser Cast is checked in the streamer. Retry from the video tab."
    ];
  } else {
    steps = [
      "Open a regular video page in Chrome or Edge and start playback.",
      "Check that the extension has access to this tab. See Error details below.",
      "In Go Realtime Streamer, keep Browser Cast checked. Retry from the video tab."
    ];
  }
  document.querySelector("#heading").textContent = heading;
  document.querySelector("#reason").textContent = error;
  document.querySelector("#steps").replaceChildren(...steps.map(text => {
    const item = document.createElement("li");
    item.textContent = text;
    return item;
  }));
}

// The toolbar title retains the last failure even when the service worker sleeps.
chrome.action.getTitle({}).then(showError);
dismiss.onclick = async () => {
  await chrome.runtime.sendMessage({action: "dismiss"});
  window.close();
};
retry.onclick = async () => {
  retry.disabled = dismiss.disabled = true;
  retry.textContent = "Connecting…";
  try {
    const [tab] = await chrome.tabs.query({active: true, currentWindow: true});
    const result = await chrome.runtime.sendMessage({action: "retry", tabId: tab.id});
    if (result?.ok) return window.close();
    showError(result?.error || "Could not reconnect. Try again.");
  } catch (error) {
    showError(error.message);
  } finally {
    retry.disabled = dismiss.disabled = false;
    retry.textContent = "Retry on this tab";
  }
};
