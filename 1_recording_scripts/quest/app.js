// Hand recorder for the Quest 3 browser (WebXR hand tracking). Served by quest_server.py.
// One hand slides the object; the other hand pinches to calibrate, start and stop.
"use strict";

const PINCH_ON = 0.02;    // m between thumb and index tips: pinched
const PINCH_OFF = 0.04;   // m: released (hysteresis, so one pinch is one press)
const PINCH_GAP_MS = 600; // ignore a second pinch this soon
const SEND_MS = 250;      // send recorded frames in batches this often
const TINT = { calibrating: [0.1, 0.3, 1.0, 0.25], idle: [0.1, 0.8, 0.2, 0.08], recording: [1.0, 0.1, 0.1, 0.18] };

const $ = (id) => document.getElementById(id);
let audio = null, state = "calibrating", busy = false, pending = [];
let pinched = false, lastPinch = -1e9;

function show(id, text, cls) { $(id).textContent = text; $(id).className = cls; }

function log(msg) {
  console.log(msg);
  $("log").textContent = msg + "\n" + $("log").textContent;
  post("/api/log", { msg }).catch(() => {});
}

async function post(path, body) {
  const r = await fetch(path, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
  return r.json();
}

// ---- sound and speech: the only feedback inside the headset besides the tint
function beep(freqs, dur = 0.12) {
  if (!audio) return;
  freqs.forEach((f, i) => {
    const o = audio.createOscillator(), g = audio.createGain(), t = audio.currentTime + i * (dur + 0.05);
    o.frequency.value = f; g.gain.setValueAtTime(0.25, t); g.gain.exponentialRampToValueAtTime(0.001, t + dur);
    o.connect(g).connect(audio.destination); o.start(t); o.stop(t + dur);
  });
}
const sounds = { ok: () => beep([880]), done: () => beep([660, 990]), start: () => beep([990, 1320]),
                 good: () => beep([660, 880, 1320]), bad: () => beep([220, 180], 0.25), error: () => beep([200], 0.3) };

function say(text) {
  try {
    speechSynthesis.cancel();
    speechSynthesis.speak(new SpeechSynthesisUtterance(text));
  } catch (e) { /* no speech in this browser: the beeps still tell good from bad */ }
}

// ---- 2D page: connection check
async function check() {
  try {
    const s = await (await fetch("/api/status")).json();
    show("server", "connected", "ok"); show("kind", s.kind, "ok");
  } catch (e) { show("server", "not reachable: is quest_server.py running, and adb reverse set?", "bad"); }
  const caps = { userAgent: navigator.userAgent, webxr: !!navigator.xr, ar: false, vr: false };
  if (navigator.xr) {
    caps.ar = await navigator.xr.isSessionSupported("immersive-ar").catch(() => false);
    caps.vr = await navigator.xr.isSessionSupported("immersive-vr").catch(() => false);
  }
  show("xr", caps.webxr ? "yes" : "no: open this page in the Quest browser", caps.webxr ? "ok" : "bad");
  show("ar", caps.ar ? "yes" : caps.vr ? "no, VR only (no passthrough)" : "no", caps.ar ? "ok" : "bad");
  $("start").disabled = !(caps.ar || caps.vr);
  post("/api/hello", { msg: `page loaded: webxr=${caps.webxr} ar=${caps.ar} vr=${caps.vr} | ${caps.userAgent}` }).catch(() => {});
  return caps;
}

// ---- the XR session
async function enter(caps) {
  audio = new AudioContext();
  const mode = caps.ar ? "immersive-ar" : "immersive-vr";
  let session;
  try {
    session = await navigator.xr.requestSession(mode, { requiredFeatures: ["hand-tracking"], optionalFeatures: ["local-floor"] });
  } catch (e) {
    log(`could not start ${mode} with hand tracking: ${e.message}. Is hand tracking on in the headset settings?`);
    return;
  }
  const canvas = document.createElement("canvas");
  const gl = canvas.getContext("webgl", { xrCompatible: true, alpha: true });
  session.updateRenderState({ baseLayer: new XRWebGLLayer(session, gl) });
  let space;
  try { space = await session.requestReferenceSpace("local-floor"); }
  catch (e) { space = await session.requestReferenceSpace("local"); log("local-floor not available, using local"); }
  // The headset re-centred: old positions no longer match the desk.
  space.addEventListener("reset", () => event("recalibrate").then(() => { say("Re-centred. Calibrate again."); }));
  session.addEventListener("end", () => { state = "calibrating"; pending = []; event("exit"); });
  await event("session_start");
  say("Calibrate. Touch mark one and pinch.");
  log(`session started (${mode})`);

  const control = $("control").value;
  const sender = setInterval(flush, SEND_MS);
  session.addEventListener("end", () => clearInterval(sender));

  session.requestAnimationFrame(function onFrame(time, frame) {
    session.requestAnimationFrame(onFrame);
    const hands = {};
    for (const src of session.inputSources) if (src.hand) hands[src.handedness] = src.hand;
    const mover = hands[control === "left" ? "right" : "left"], button = hands[control];
    const pos = (hand, name) => {
      const p = hand && hand.get(name) && frame.getJointPose(hand.get(name), space);
      return p ? p.transform : null;
    };
    const wrist = pos(mover, "wrist"), palm = pos(mover, "middle-finger-metacarpal");
    const index = pos(mover, "index-finger-tip"), thumb = pos(mover, "thumb-tip");
    const xyz = (tf) => tf ? [tf.position.x, tf.position.y, tf.position.z] : null;

    if (state === "recording") {
      const o = wrist && wrist.orientation;
      pending.push({ t: time / 1000, tracked: !!wrist,
                     wrist: wrist ? [...xyz(wrist), o.x, o.y, o.z, o.w] : null,
                     palm: xyz(palm), index: xyz(index), thumb: xyz(thumb) });
    }

    const bt = pos(button, "thumb-tip"), bi = pos(button, "index-finger-tip");
    if (bt && bi) {
      const d = Math.hypot(bt.position.x - bi.position.x, bt.position.y - bi.position.y, bt.position.z - bi.position.z);
      if (!pinched && d < PINCH_ON && time - lastPinch > PINCH_GAP_MS) { pinched = true; lastPinch = time; onPinch(xyz(index)); }
      else if (pinched && d > PINCH_OFF) pinched = false;
    }

    const layer = session.renderState.baseLayer;
    const [r, g, b, a] = TINT[state] || TINT.idle;
    gl.bindFramebuffer(gl.FRAMEBUFFER, layer.framebuffer);
    gl.clearColor(r * a, g * a, b * a, a);  // premultiplied alpha over the passthrough
    gl.clear(gl.COLOR_BUFFER_BIT);
  });
}

async function event(type, body = {}) {
  const s = await post("/api/event", { type, ...body });
  state = s.state;
  return s;
}

async function flush() {
  if (!pending.length) return;
  const frames = pending; pending = [];
  try { await post("/api/frames", { frames }); } catch (e) { log("sending frames failed: " + e.message); }
}

async function onPinch(fingertip) {
  if (busy) return;
  busy = true;
  try {
    if (state === "calibrating") {
      const s = await event("calib_point", { p: fingertip });
      if (!s.ok) { sounds.error(); say(s.error); log(s.error); }
      else if (s.state === "idle") { sounds.done(); say("Calibrated. Pinch to start."); }
      else { sounds.ok(); say(`Mark ${s.calib_points + 1}.`); }
    } else if (state === "idle") {
      const s = await event("start");
      if (s.ok) sounds.start(); else { sounds.error(); log(s.error); }
    } else if (state === "recording") {
      state = "stopping";                 // stop collecting frames, then send the rest before stopping
      await flush();
      const s = await event("stop");
      if (!s.ok) { sounds.error(); log(s.error); return; }
      const rep = s.report;
      (rep.good ? sounds.good : sounds.bad)();
      say(`Take ${rep.take}. ${rep.summary}`);
      log(`take ${rep.take}: ${rep.summary}`);
    }
  } catch (e) {
    sounds.error(); log("error: " + e.message);
  } finally {
    busy = false;
  }
}

check().then((caps) => { $("start").onclick = () => enter(caps); });
