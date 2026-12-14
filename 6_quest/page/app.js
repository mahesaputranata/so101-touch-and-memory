// Quest 3 browser page (WebXR hand tracking) for quest_arm.py: streams the pointer fingertip,
// turns the other hand's pinch into a button, and speaks what the server says.
"use strict";

const PINCH_ON = 0.02;    // m between thumb and index tips: pinched
const PINCH_OFF = 0.04;   // m: released (hysteresis, so one pinch is one press)
const PINCH_GAP_MS = 600; // ignore a second pinch this soon
const SEND_MS = 100;      // stream the pointer this often
const TINT = { connecting: [0.5, 0.5, 0.5, 0.15], register: [0.1, 0.3, 1.0, 0.25],
               ready: [0.1, 0.8, 0.2, 0.08], moving: [1.0, 0.5, 0.0, 0.2], holding: [0.6, 0.2, 0.9, 0.2],
               locked: [1.0, 0.85, 0.0, 0.2] };
// pointer-hand joints sent with every update (for the palm: centre, which way it faces, how still)
const PALM_JOINTS = { wrist: "wrist", index_prox: "index-finger-phalanx-proximal",
                      middle_meta: "middle-finger-metacarpal", middle_prox: "middle-finger-phalanx-proximal",
                      pinky_prox: "pinky-finger-phalanx-proximal",
                      thumb_tip: "thumb-tip", index_tip: "index-finger-tip" };  // pinch handover: what is held, how wide

const $ = (id) => document.getElementById(id);
let audio = null, state = "connecting", lastSaid = 0, latest = null, latestHand = null, latestProbe = null;
let pinched = false, lastPinch = -1e9;

function show(id, text, cls) { $(id).textContent = text; $(id).className = cls; }
function log(msg) { console.log(msg); $("log").textContent = msg + "\n" + $("log").textContent; }

async function post(path, body) {
  const r = await fetch(path, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
  return r.json();
}

function beep(freqs, dur = 0.12) {
  if (!audio) return;
  freqs.forEach((f, i) => {
    const o = audio.createOscillator(), g = audio.createGain(), t = audio.currentTime + i * (dur + 0.05);
    o.frequency.value = f; g.gain.setValueAtTime(0.25, t); g.gain.exponentialRampToValueAtTime(0.001, t + dur);
    o.connect(g).connect(audio.destination); o.start(t); o.stop(t + dur);
  });
}
function say(text) {
  try { speechSynthesis.cancel(); speechSynthesis.speak(new SpeechSynthesisUtterance(text)); } catch (e) {}
}

// Every server answer carries the state and the newest message; speak each message once.
function heard(s) {
  if (!s) return;
  state = s.state || state;
  if (s.msg_id && s.msg_id !== lastSaid) {
    lastSaid = s.msg_id;
    if (s.beep === "ok") beep([880]); else if (s.beep === "done") beep([660, 990]);
    else if (s.beep === "error") beep([220, 180], 0.25);
    say(s.msg); log(s.msg);
  }
}

async function check() {
  try { heard(await (await fetch("/api/status")).json()); show("server", "connected", "ok"); }
  catch (e) { show("server", "not reachable: is quest_arm.py running, and adb reverse set?", "bad"); }
  const caps = { webxr: !!navigator.xr, ar: false, vr: false };
  if (navigator.xr) {
    caps.ar = await navigator.xr.isSessionSupported("immersive-ar").catch(() => false);
    caps.vr = await navigator.xr.isSessionSupported("immersive-vr").catch(() => false);
  }
  show("xr", caps.webxr ? "yes" : "no: open this page in the Quest browser", caps.webxr ? "ok" : "bad");
  show("ar", caps.ar ? "yes" : caps.vr ? "no, VR only (no passthrough)" : "no", caps.ar ? "ok" : "bad");
  $("start").disabled = !(caps.ar || caps.vr);
  return caps;
}

async function enter(caps) {
  audio = new AudioContext();
  const mode = caps.ar ? "immersive-ar" : "immersive-vr";
  let session;
  try {
    session = await navigator.xr.requestSession(mode, { requiredFeatures: ["hand-tracking"], optionalFeatures: ["local-floor"] });
  } catch (e) { log(`could not start ${mode} with hand tracking: ${e.message}`); return; }
  const canvas = document.createElement("canvas");
  const gl = canvas.getContext("webgl", { xrCompatible: true, alpha: true });
  session.updateRenderState({ baseLayer: new XRWebGLLayer(session, gl) });
  let space;
  try { space = await session.requestReferenceSpace("local-floor"); }
  catch (e) { space = await session.requestReferenceSpace("local"); }
  // Re-centring moves the Quest's origin: the registration no longer fits.
  space.addEventListener("reset", () => post("/api/event", { type: "recentred" }).then(heard));
  session.addEventListener("end", () => post("/api/event", { type: "exit" }).then(heard));
  heard(await post("/api/event", { type: "session_start" }));

  const control = $("control").value;
  const sender = setInterval(async () => {
    try { heard(await post("/api/pointer", { p: latest, hand: latestHand, probe: latestProbe })); } catch (e) {}
  }, SEND_MS);
  session.addEventListener("end", () => clearInterval(sender));

  session.requestAnimationFrame(function onFrame(time, frame) {
    session.requestAnimationFrame(onFrame);
    const hands = {};
    for (const src of session.inputSources) if (src.hand) hands[src.handedness] = src.hand;
    const pointer = hands[control === "left" ? "right" : "left"], button = hands[control];
    const pos = (hand, name) => {
      const p = hand && hand.get(name) && frame.getJointPose(hand.get(name), space);
      return p ? [p.transform.position.x, p.transform.position.y, p.transform.position.z] : null;
    };
    latest = pos(pointer, "index-finger-tip");
    latestHand = null;
    if (latest) {
      const h = { side: control === "left" ? "right" : "left" };
      for (const [key, name] of Object.entries(PALM_JOINTS)) h[key] = pos(pointer, name);
      latestHand = Object.keys(PALM_JOINTS).every((k) => h[k]) ? h : null;
    }

    const bt = pos(button, "thumb-tip"), bi = pos(button, "index-finger-tip");
    latestProbe = bi;  // the pinch hand's index fingertip doubles as a probe (handover: touch the ball's top)
    if (bt && bi) {
      const d = Math.hypot(bt[0] - bi[0], bt[1] - bi[1], bt[2] - bi[2]);
      if (!pinched && d < PINCH_ON && time - lastPinch > PINCH_GAP_MS) {
        pinched = true; lastPinch = time;
        post("/api/event", { type: "pinch", p: latest, hand: latestHand }).then(heard).catch((e) => log("pinch failed: " + e.message));
      } else if (pinched && d > PINCH_OFF) pinched = false;
    }

    const layer = session.renderState.baseLayer;
    const [r, g, b, a] = TINT[state] || TINT.ready;
    gl.bindFramebuffer(gl.FRAMEBUFFER, layer.framebuffer);
    gl.clearColor(r * a, g * a, b * a, a);  // premultiplied alpha over the passthrough
    gl.clear(gl.COLOR_BUFFER_BIT);
  });
}

check().then((caps) => { $("start").onclick = () => enter(caps); });
