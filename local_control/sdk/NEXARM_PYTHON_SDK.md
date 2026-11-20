# NexArm Python SDK

`nexarm_sdk.py` is a small, standard-library-only client for the NexArm USB
binary protocol. It uses the CH340 serial device at `1,000,000 8N1` and does
not send anything when imported or when `NexArm` is constructed.

## Read-only verification

```python
from nexarm_sdk import NexArm

with NexArm() as arm:
    print(arm.get_pose().as_dict())
    print(arm.get_feedback().as_dict())   # same packet: pose + optional raw servo counts
    print(arm.get_battery())              # volts
    print(arm.get_firmware_version().as_dict())

    # Calculate IK only; this does not move the physical arm.
    result = arm.solve_ik(200, 0, 200, 0, 0)
    print(result.as_dict())
```

`get_feedback()` retains the six raw servo counts following the 12 pose bytes
(tutorial pp.25/28), the response ID and raw argument bytes. Pose-only replies
return `servo_positions=None`; partial servo blocks are rejected. Counts are
not calibrated joint angles. `solve_fk(j1,j2,j3,j4,roll=0,claw=0)` is also
calculate-only (tutorial pp.24/27); it never commands the returned pose.
Remote clients expose these via authenticated `/v1/feedback` (GET) and
`/v1/fk` (POST). Update the local Python bridge to enable the new routes;
no firmware flashing is required.

The default port selection prefers `/dev/serial/by-id/...` and falls back to
`/dev/ttyUSB*`. A port can be supplied explicitly:

```python
arm = NexArm("/dev/ttyUSB0")
```

## Motion

`move_pose` is the only method that can move the robot. The SDK applies the
conservative coordinate limits from `Robot_Arm.h` by default (`x=100..400`,
`y=-450..450`, `z=20..500`). These rectangular limits do not guarantee that a
pose is reachable: pitch and joint limits also matter. Every `move_pose` call
therefore performs a mandatory calculate-only IK preflight. If the controller
returns six zero servo positions (its invalid/unreachable result), the SDK
raises `NexArmIKError` and does not send a motion command.

```python
with NexArm() as arm:
    # Check reachability first; no movement.
    arm.solve_ik(200, 0, 200, 0, 0)

    # Explicit physical motion. `wait=True` checks measured feedback.
    final_pose = arm.move_pose(
        200, 0, 200,
        pitch=0, roll=0, claw=0,
        duration_ms=2000,
        wait=True,
    )
    print(final_pose)
```

Before calling `move_pose`, verify that the arm is powered, mechanically clear,
and that the requested coordinate is safe. The controller has no explicit
motion-complete acknowledgement, so `wait=True` polls the current-pose
feedback. By default, completion requires three consecutive samples within
5 mm on every position axis and 2 degrees on every angle. `NexArmTimeout`
includes the final measured pose and its errors when those limits are not met.

## Interactive terminal program

For a command-line session with confirmation prompts and JSONL recording:

```bash
conda activate nexarm
cd /path/to/RoboShoes/local_control/sdk
python nexarm_cli.py
```

The program creates `nexarm_logs/session-YYYYMMDD-HHMMSS.jsonl` and supports:

```text
pose
battery
version
ik 200 0 200 0 0
move 200 0 200 0 0 0 3000
reset
stop
quit
```

`ik` only calculates. `move` and `reset` require typing the uppercase
confirmation token. `stop` is a best-effort soft stop because the supplied
protocol does not document a safety-rated arm emergency-stop command; use the
physical power/emergency switch for a real hazard.
