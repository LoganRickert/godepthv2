const test = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const vm = require("node:vm");
const read = name => fs.readFileSync(__dirname + "/../browser-extension/" + name, "utf8");

test("receiver failure, failed retry, successful retry and dismissal", async () => {
  const state = {};
  const listener = name => ({addListener(fn) { state[name] = fn; }});
  const chrome = {
    runtime: {
      onInstalled: listener("installed"), onMessage: listener("message"),
      getURL: path => "chrome-extension://test/" + path,
      onConnect: listener("connect")
    },
    action: {
      onClicked: listener("click"),
      setTitle({title}) { state.title = title; },
      setPopup({popup}) { state.popup = popup; },
      setBadgeText({text}) { state.badge = text; }
    },
    tabs: {onRemoved: listener("remove")},
    contextMenus: {onClicked: listener("menu"), update() {}},
    scripting: {executeScript: async () => [{result:null}]}
  };
  class WebSocket {
    constructor() {
      state.open = true;
      queueMicrotask(() => state.ready ? this.onopen() : this.onerror());
    }
    static CLOSED = 3;
    addEventListener(name, fn) { this.closed = fn; }
    close() {
      state.open = false;
      queueMicrotask(() => this.closed());
    }
  }
  vm.runInNewContext(read("worker.js"), {chrome, WebSocket, setTimeout, clearTimeout});
  const fromPopup = action => new Promise(resolve => {
    state.message({action, tabId:42}, {url:chrome.runtime.getURL("help.html")}, resolve);
  });
  await state.click({id:42});
  assert.equal(state.badge, "!");
  assert.equal(state.popup, "help.html");
  assert.match((await fromPopup("retry")).error, /Browser Cast/);
  assert.equal(state.popup, "help.html");
  state.ready = true;
  assert.ok((await fromPopup("retry")).ok);
  assert.equal(state.popup, "");
  assert.equal(state.badge, "ON");
  await state.click({id:42});
  assert.equal(state.open, false);
  state.ready = false;
  await state.click({id:42});
  await fromPopup("dismiss");
  assert.equal(state.popup, "");
  assert.equal(state.badge, "");
});

test("popup shows error-specific guidance and retries the active tab", async () => {
  const elements = {};
  const document = {
    querySelector: key => elements[key] ??= {replaceChildren(...items) { this.items = items; }},
    createElement: () => ({})
  };
  let closed = false;
  const chrome = {
    action: {getTitle: async () => "Enable Browser Cast in the Go streamer first."},
    tabs: {query: async () => [{id:42}]},
    runtime: {sendMessage: async message => {
      assert.equal(message.tabId, 42);
      return {error:"Play a video in the active tab first."};
    }}
  };
  vm.runInNewContext(read("help.js"), {chrome, document, window:{close(){closed = true;}}});
  await new Promise(setImmediate);
  assert.match(elements["#steps"].items[1].textContent, /Browser Cast/);
  await elements["#retry"].onclick();
  assert.equal(closed, false);
  assert.match(elements["#heading"].textContent, /No playing video/);
  assert.equal(elements["#retry"].disabled, false);
  chrome.runtime.sendMessage = async () => ({ok:true});
  await elements["#retry"].onclick();
  assert.equal(closed, true);
});

test("closing a source tab and immediately casting another waits for socket release", async () => {
  const events = {}, sockets = [], ports = [];
  const listen = key => ({addListener(fn) { events[key] = fn; }});
  let badge;
  const chrome = {
    runtime: {onInstalled: listen("install"), onConnect: listen("connect"), onMessage: listen("message")},
    tabs: {onRemoved: listen("remove")},
    action: {
      onClicked: listen("click"), setTitle() {}, setPopup() {},
      setBadgeText({text}) { badge = text; }
    },
    contextMenus: {onClicked: listen("menu"), update() {}},
    scripting: {async executeScript({target}) {
      const port = {
        postMessage(message) { port.lastControl = message.control; },
        name:"go-video", sender:{tab:{id:target.tabId},frameId:0},
        onDisconnect:{addListener(fn) { port.lateDisconnect = fn; }},
        onMessage:{addListener(fn) { port.message = fn; }},
        disconnect() { port.disconnected = true; }
      };
      ports.push(port);
      events.connect(port);
      return [{result:null}];
    }}
  };
  class WebSocket {
    static CLOSED = 3;
    constructor() { sockets.push(this); queueMicrotask(() => this.onopen()); }
    addEventListener(name, fn) { this.release = fn; }
    close() { this.closing = true; }
  }
  vm.runInNewContext(read("worker.js"), {chrome, WebSocket, setTimeout, clearTimeout});
  await events.click({id:1});
  sockets[0].onmessage({data:"toggle"});
  assert.equal(ports[0].lastControl, "toggle");
  sockets[0].onmessage({data:"unknown"});
  assert.equal(ports[0].lastControl, "toggle");
  events.remove(99);
  assert.equal(badge, "ON");
  events.remove(1);
  const next = events.click({id:2});
  await new Promise(setImmediate);
  assert.equal(badge, "");
  assert.ok(ports[0].disconnected);
  assert.ok(sockets[0].closing);
  assert.equal(sockets.length, 1);
  sockets[0].release();
  assert.ok((await next).ok);
  sockets[0].onmessage({data:"next"});
  assert.equal(ports[1].lastControl, undefined);
  ports[0].lateDisconnect();
  sockets[0].onclose();
  assert.equal(badge, "ON");
  assert.equal(sockets.length, 2);
  assert.ok(!sockets[1].closing);
  ports[1].lateDisconnect();
  events.remove(2);
  sockets[1].release();
  await new Promise(setImmediate);
  assert.equal(badge, "");
});
