# SO-101 Touch & Memory

**A low-cost robot arm that feels contact through its own joints, remembers what worked and what failed,
and uses that record to take objects from a person's hand more reliably.**

> **Status: active research, measurement phase.** This repository is an experimental workbench, not a
> finished product. Each folder is one experiment with its own script and measured results. The pieces
> are not yet combined into one orchestrated system (for example a ROS 2 stack). That comes once the
> measurements show which pieces hold up. Updated regularly.

<p align="center">
  <img src="0_assets/readme/hero_pinch_handover.gif" width="640" alt="The arm takes a paper ball from a pinching hand">
  <br><sub>Taking a ball from my hand, guided by Quest 3 hand tracking (2.5x speed).
  <a href="0_assets/readme/02_pinch_handover_realtime.mp4">Real-time video</a> ·
  <a href="0_assets/readme/01_pinch_handover_realtime.mp4">another take</a></sub>
</p>

---

## The idea

Teleoperation and imitation learning teach a robot what to do. This project asks what a cheap arm can learn from its own 
sensing and its own record of attempts, and where it still needs a camera.

**How far can a cheap arm get with sensing it already has (servo position and load) plus a memory of its
own attempts? And where exactly does it need a camera?**

- **Feel:** it detects contact with no force sensor and no camera, from how its joints lag and load.
- **Remember:** it logs every attempt with the context, the outcome and the reason for any failure.
  Before acting, it looks up similar past attempts.
- **Measure honestly:** every capability has a measured number, a blind test where possible, and a
  stated operating envelope (where it works and where it doesn't).

Hardware: SO-101 arm (5 DOF + gripper, Feetech STS3215 servos), LeRobot 0.7.0, a Meta Quest 3 for 3D
hand tracking, and a tripod webcam for the desk.

---

## Main results so far

| Capability | Result | How it was measured |
|---|---|---|
| **Taking a ball from a person's hand** | Success rate **53 % → 74 % → 94 %** over three test sessions; **29/31** inside the working range | Real handovers, every attempt logged |
| **Contact detection (no force sensor, no camera)** | **10/10** correct in a blind test; 12/12 contacts felt, 1/20 false alarms on held-out data | The tester secretly chose hand, object or nothing at new positions |
| **Positioning accuracy** | Real tip error **13.5 → 6.8 mm** RMS | Touch test on a printed grid, not the encoders' own reading |
| **Learning from its own record** | Learned the object's width from its own touches (**39 mm** vs 40 mm true); picks the grasp direction from its success counts | Episodic memory, 100+ logged episodes |
| **Desk camera calibration** (in progress) | **1.4 mm** mean fit, 3.4 mm on unused points | Arm visits 9 points; you click the tip |

**Operating envelope of the handover** (from the data): ball 4.5–9 cm above the desk, 14–34 cm in front
of the base, −7 to +13 cm to the side. Outside it, grabs fail for known reasons: too low (the safety
guard stops the jaws before the desk), too high (out of reach from above), too far to the side.

---

## How it works

```
┌──────────────────────────────┐
│   Quest 3 Hand Tracking      │──► 3D target position (thumb-index pinch)
└──────────────┬───────────────┘
               ▼
┌──────────────────────────────┐
│   Episodic Memory            │◄── ┐  Lookup grasp direction & learned object width
└──────────────┬───────────────┘    │
               ▼                    │
┌──────────────────────────────┐    │
│   Planner (IK + Sag Comp.)   │──► │   Approach trajectory from above
└──────────────┬───────────────┘    │
               ▼                    │
┌──────────────────────────────┐    │
│   Collision Guard            │──► │   2 cm/s descent; check joint lag & wrist load
└──────────────┬───────────────┘    │   (on anomaly: stop → back off → rotate → retry)
               ▼                    │
┌──────────────────────────────┐    │
│   Gripper Touch              │──► │   Confirm jaw closure & object retention
└──────────────┬───────────────┘    │
               ▼                    │
┌──────────────────────────────┐    │
│   Outcome & Failure Log      │────┘   Record: held / aim off / edge grip / bumped
└──────────────────────────────┘
```

### Highlights

**1. A collision guard from joint signals (`9_collision/`).**
- The first version (watching load change in a fast move) **failed** on real data: free-air motion and
  friction looked like contact. That failure is documented.
- Version 2 slows the final approach to 2 cm/s and compares the commanded and measured tip position
  (forward kinematics). It learns what "free air" looks like (a one-class anomaly model on the tip-lag
  residual and the wrist load) and stops on anything that pushes back.
- Checked with leave-one-position-out validation and a blind test.

**2. Handover that improves from its own record (`8_handover/`).**
- Every attempt is stored with its context and failure reason.
- The improvements from 53 % to 94 % each came from a measured cause, for example:
  - planning ran under a lock, so it judged the hand on 7-second-old data;
  - the gripper tilt angle mattered (80–85° held 0/6, 70–75° held 6/8);
  - the object's real width, taken from past touches, beat a noisy estimate from hand tracking.

**3. Validate against the world, not the encoders (`4_ik/`).**
- The encoders said the tip was within 2.4 mm. A ruler said 13.5 mm.
- A printed-grid touch test found per-joint offsets and halved the real error.

**4. Now: desk memory with a fixed camera (`10_desk_memory/`, in progress).**
- The arm puts objects at desk places, checks with the camera and the gripper that they are where it
  believes, and asks when its belief and what it sees disagree.

### Earlier stages on video

| Following my hand (Quest 3 → IK) | Palm handover (first version) | Put down at A, pick up, move to B |
|---|---|---|
| <img src="0_assets/readme/hand_follow.gif" width="260"> | <img src="0_assets/readme/palm_handover.gif" width="260"> | <img src="0_assets/readme/early_memory.gif" width="150"> |
| real speed | 3x speed | 3x speed |

---

## Repository layout

Each numbered folder is one experiment, in the order they were built.

| Folder | Experiment |
|---|---|
| `1_recording_scripts/` | Quest 3 WebXR hand-tracking recorder |
| `2_fk/` | URDF and forward kinematics |
| `3_wrist_pose/` | whole-arm pose test, supply-voltage check |
| `4_ik/` | IK solver, gravity-sag correction, grid accuracy test |
| `5_webcam/` | desk camera calibration (homography) and finger pointing |
| `6_quest/` | Quest 3 registration to the robot frame |
| `7_grasp/` | gripper contact sensing and desk grasp |
| `8_handover/` | handover from the hand, with retries and memory |
| `9_collision/` | collision guard, anomaly model, probes and blind tests |
| `10_desk_memory/` | desk camera ball detection and place/pick checks (in progress) |
| `memory/` | episodic memory store and pattern review |

## Roadmap

- [x] Kinematics, accuracy and power fixes
- [x] Contact sensing in the gripper
- [x] Handover from the hand + episodic memory
- [x] Collision guard from joint signals (blind-tested)
- [ ] **Desk memory:** places, a belief of where each object is, checked by touch and camera,
      and asking when unsure
- [ ] Reliability for continuous operation (voltage and temperature monitoring, recovery)
- [ ] Depth or wrist camera: hand-free handover without the headset
- [ ] Integration into one system (ROS 2) once the pieces are proven
- [ ] Voice requests through an LLM agent that calls the arm's skills and reads its memory

## Running

Python 3.12, LeRobot 0.7.0, numpy, OpenCV, MediaPipe. From the project folder, arm folded, 7.5 V on:

```powershell
.venv-lerobot\Scripts\python.exe 4_ik\grid_test.py run --quick                   # accuracy check
.venv-lerobot\Scripts\python.exe 8_handover\pinch_handover.py --adb               # handover (Quest 3)
.venv-lerobot\Scripts\python.exe 9_collision\blind_test.py                        # contact blind test
.venv-lerobot\Scripts\python.exe memory\review.py                                 # patterns in the memory
```

The MediaPipe hand model (`5_webcam/hand_landmarker.task`) is not included. Download it from Google's
MediaPipe model page.

---

**How this was built:** I designed the system, built and debugged the hardware, ran and judged every
experiment, and made the decisions at each step. Most of the code was written with an AI coding agent
(Claude Code) under my direction.
