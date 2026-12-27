"""Read only the calibration and raw gyroscope streams of the pinned rosbag."""

import sqlite3
import struct

import cv2
import numpy as np


def header(data):
    if data[:4] != b"\0\1\0\0":
        raise ValueError("Expected little-endian CDR")
    sec, ns, size = struct.unpack_from("<iII", data, 4)
    end = 16 + size
    if ns >= 1_000_000_000 or not 1 <= size < 256 or data[end - 1] != 0:
        raise ValueError("Invalid header")
    return 1_000_000_000 * sec + ns, data[16 : end - 1].decode(), end


def camera(data):
    _, frame, end = header(data)
    if frame != "camera_infra1_optical_frame":
        raise ValueError("Unexpected stereo frame")
    pos = (end + 3) // 4 * 4
    h, w, length = struct.unpack_from("<III", data, pos)
    model = data[pos + 12 : pos + 12 + length - 1]
    pos = (pos + 12 + length + 3) // 4 * 4
    (n,) = struct.unpack_from("<I", data, pos)
    if (h, w) != (480, 848) or model != b"plumb_bob" or n != 5:
        raise ValueError("Expected pinned stereo format")
    # CDR aligns doubles relative to the end of the four-byte encapsulation.
    start = 4 + ((pos + 7) // 8 + n) * 8
    values = np.frombuffer(data, dtype="<f8", count=30, offset=start)
    return values[:9].copy().reshape(3, 3), values[18:].copy().reshape(3, 4)


def parse_gyro(data):
    stamp, frame, end = header(data)
    start = 4 + ((end - 4 + 7) // 8) * 8
    if frame != "camera_gyro_optical_frame" or len(data) != start + 37 * 8:
        raise ValueError("Unexpected IMU layout")
    return stamp, struct.unpack_from("<ddd", data, start + 13 * 8)


def read_sensors(bag):
    def stream(topic, type_name):
        sql = "SELECT id FROM topics WHERE name=? AND type=? AND serialization_format='cdr'"
        (idx,) = db.execute(
            sql, ("/camera/camera/" + topic, "sensor_msgs/msg/" + type_name)
        ).fetchone()
        rows = db.execute(
            "SELECT data FROM messages WHERE topic_id=? ORDER BY timestamp", (idx,)
        )
        for (msg,) in rows:
            yield msg

    with sqlite3.connect(
        bag.resolve().as_uri() + "?mode=ro&immutable=1", uri=True
    ) as db:
        K, left = camera(next(stream("infra1/camera_info", "CameraInfo")))
        K2, right = camera(next(stream("infra2/camera_info", "CameraInfo")))
        if not (
            np.array_equal(K, K2)
            and np.array_equal(K, left[:, :3])
            and np.array_equal(K, right[:, :3])
            and np.isfinite(K).all()
            and left[0, 3] == 0
            and K[0, 0] > 0
            and right[0, 3] < 0
        ):
            raise ValueError("Expected rectified horizontal stereo")
        baseline = -right[0, 3] / K[0, 0]
        gyros = sorted(parse_gyro(x) for x in stream("gyro/sample", "Imu"))
    t, velocity = map(np.asarray, zip(*gyros))
    if (
        np.min(np.diff(t)) <= 0
        or np.max(np.diff(t)) > 11_000_000
        or not np.isfinite(velocity).all()
    ):
        raise ValueError("Missing or malformed gyro samples")
    return K, baseline, t, velocity


def integrated(t, velocity, start, end):
    """Return the rotation from the later optical frame to the earlier one."""
    if not t[0] <= start < end <= t[-1]:
        raise ValueError("Missing IMU coverage")
    i = int(np.searchsorted(t, start, side="right"))
    j = int(np.searchsorted(t, end, side="left"))
    steps = np.r_[start, t[i:j], end].astype(np.int64)
    s = t[i - 1 : j + 1] - start
    vectors = np.array(
        [np.interp(steps - start, s, w) for w in velocity[i - 1 : j + 1].T]
    ).T
    rotation = np.eye(3)
    for dr in (vectors[1:] + vectors[:-1]) * (np.diff(steps)[:, None] * 0.5e-9):
        rotation = rotation @ cv2.Rodrigues(dr)[0]
    return rotation


def angle(R):
    return float(np.degrees(np.arccos(np.clip((np.trace(R) - 1) * 0.5, -1, 1))))
