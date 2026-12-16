"""15-joint canonical skeleton shared by CP3D and MediaPipe.

Canonical coordinate frame: right-handed, +Y is up (against gravity).
Joint arrays are shaped [..., 15, 3].
"""
import numpy as np

NUM_JOINTS = 15
WINDOW = 30

JOINT_NAMES = [
    "Nose", "Mid_Shoulder", "R_Shoulder", "R_Elbow", "R_Wrist",
    "L_Shoulder", "L_Elbow", "L_Wrist", "Mid_Hip", "R_Hip",
    "R_Knee", "R_Ankle", "L_Hip", "L_Knee", "L_Ankle",
]
(NOSE, NECK, R_SHO, R_ELB, R_WRI, L_SHO, L_ELB, L_WRI,
 MID_HIP, R_HIP, R_KNEE, R_ANK, L_HIP, L_KNEE, L_ANK) = range(15)

# (parent, child), directed away from the root (Mid_Hip).
BONES = [
    (MID_HIP, NECK), (NECK, NOSE),
    (NECK, R_SHO), (R_SHO, R_ELB), (R_ELB, R_WRI),
    (NECK, L_SHO), (L_SHO, L_ELB), (L_ELB, L_WRI),
    (MID_HIP, R_HIP), (R_HIP, R_KNEE), (R_KNEE, R_ANK),
    (MID_HIP, L_HIP), (L_HIP, L_KNEE), (L_KNEE, L_ANK),
]

# CP3D has 21 joints. Order verified from bone lengths, midpoints and the
# direction the knees bend (see README). None = computed midpoint.
CP3D_INDEX = [0, 1, 2, 3, 4, 5, 6, 7, 14, 8, 9, 10, 11, 12, 13]
# Measured "up" direction in the CP3D camera frame (x right, y down, z forward).
CP3D_UP_CAMERA = np.array([-0.03, -0.95, -0.31])

# MediaPipe Pose 33-landmark indices (None = midpoint of two landmarks).
MEDIAPIPE_INDEX = [0, (11, 12), 12, 14, 16, 11, 13, 15, (23, 24), 24, 26, 28, 23, 25, 27]


def _rotation_to_y(up):
    """Rotation matrix taking unit vector `up` onto +Y (Rodrigues)."""
    up = up / np.linalg.norm(up)
    y = np.array([0.0, 1.0, 0.0])
    v = np.cross(up, y)
    c = float(up @ y)
    k = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + k + k @ k / (1.0 + c)


def cp3d_to_canonical(raw):
    """[..., 21, 3] CP3D camera-frame millimetres -> [..., 15, 3] Y-up."""
    joints = np.asarray(raw, dtype=np.float64)[..., CP3D_INDEX, :]
    flip = np.array([1.0, -1.0, -1.0])  # 180 deg about X: y-down -> y-up
    rot = _rotation_to_y(CP3D_UP_CAMERA * flip)
    return (joints * flip) @ rot.T


def mediapipe_to_canonical(landmarks):
    """[33, 3] MediaPipe world landmarks (y down) -> [15, 3] Y-up.

    Assumes the camera is mounted roughly level.
    """
    lm = np.asarray(landmarks, dtype=np.float64)
    out = np.stack([
        (lm[i[0]] + lm[i[1]]) / 2 if isinstance(i, tuple) else lm[i]
        for i in MEDIAPIPE_INDEX
    ])
    return out * np.array([1.0, -1.0, -1.0])


def normalize(joints, eps=1e-6):
    """Root at Mid_Hip and scale each frame by torso length ||Neck - Mid_Hip||."""
    joints = np.asarray(joints, dtype=np.float64)
    centred = joints - joints[..., MID_HIP:MID_HIP + 1, :]
    torso = np.linalg.norm(centred[..., NECK, :], axis=-1)
    return (centred / np.maximum(torso, eps)[..., None, None]).astype(np.float32)


def assume_upright_trunk(window):
    """Move the hips straight below the neck (for seated work behind a table)."""
    out = np.array(window, dtype=np.float32)
    neck = out[:, NECK]
    length = np.linalg.norm(neck - out[:, MID_HIP], axis=1, keepdims=True)
    mid = neck - length * np.array([0.0, 1.0, 0.0], dtype=np.float32)
    shoulders = out[:, R_SHO] - out[:, L_SHO]
    shoulders[:, 1] = 0.0
    shoulders /= np.maximum(np.linalg.norm(shoulders, axis=1, keepdims=True), 1e-6)
    out[:, MID_HIP] = mid
    out[:, R_HIP] = mid + 0.2 * shoulders
    out[:, L_HIP] = mid - 0.2 * shoulders
    return out
