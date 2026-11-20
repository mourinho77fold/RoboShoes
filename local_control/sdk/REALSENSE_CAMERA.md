# Intel RealSense RGB and depth capture

The `realsense_capture.py` program receives colour and depth frames from an
Intel RealSense camera. It does not connect to or command the robot arm.

## Run

```bash
conda activate nexarm
cd /path/to/RoboShoes/local_control/sdk
python realsense_capture.py
```

Two windows are displayed:

- `RealSense RGB`: the colour image and centre measurement point.
- `RealSense depth aligned to RGB`: depth registered into the colour image.

Press `S` to save the current frame. Press `Q` or `Esc` to quit. Saved frames
are placed under `realsense_data/TIMESTAMP/` and contain:

- `rgb.png`: original BGR colour image without preview overlays.
- `depth_raw.png`: lossless 16-bit depth image.
- `depth_raw.npy`: the same raw depth values as a NumPy array.
- `depth_color.png`: visualised depth image, not suitable for measurement.
- `metadata.json`: depth scale, intrinsics, shapes, centre distance and the
  centre point in the camera coordinate system.

Convert any raw depth pixel to metres with:

```python
distance_m = depth_raw[y, x] * metadata["depth_scale_metres_per_unit"]
```

The `center_point_camera_metres` field uses the RealSense optical convention:
positive X points right in the image, positive Y points down, and positive Z
points forward from the camera. These camera coordinates must be transformed
by a hand-eye calibration before they can be used as robot-arm coordinates.

## Non-interactive capture

Receive 100 frames without opening windows and save the final frame:

```bash
python realsense_capture.py --no-display --frames 100 --save-every 100
```

Choose a supported mode explicitly:

```bash
python realsense_capture.py --width 640 --height 480 --fps 15
```

When the camera is connected through USB 2.x, the program starts at
`640x480@15fps` and automatically retries `640x480@5fps` if needed. USB 3.x
is still recommended for higher frame rates and more reliable simultaneous
RGB/depth streaming.
