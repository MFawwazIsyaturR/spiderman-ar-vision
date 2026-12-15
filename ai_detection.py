import os
import urllib.request
import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

# Daftar model resmi MediaPipe Tasks
MODELS = {
    "face_landmarker.task": "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task",
    "hand_landmarker.task": "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task",
    "pose_landmarker_lite.task": "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task",
}

for filename, url in MODELS.items():
    if not os.path.exists(filename):
        print(f"Mengunduh model {filename}...")
        urllib.request.urlretrieve(url, filename)

face_detector = vision.FaceLandmarker.create_from_options(
    vision.FaceLandmarkerOptions(
        base_options=python.BaseOptions(model_asset_path="face_landmarker.task"),
        running_mode=vision.RunningMode.VIDEO,
        num_faces=1,
    )
)

hand_detector = vision.HandLandmarker.create_from_options(
    vision.HandLandmarkerOptions(
        base_options=python.BaseOptions(model_asset_path="hand_landmarker.task"),
        running_mode=vision.RunningMode.VIDEO,
        num_hands=2,
    )
)

pose_detector = vision.PoseLandmarker.create_from_options(
    vision.PoseLandmarkerOptions(
        base_options=python.BaseOptions(model_asset_path="pose_landmarker_lite.task"),
        running_mode=vision.RunningMode.VIDEO,
    )
)

HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (0, 17), (17, 18), (18, 19), (19, 20)
]

POSE_CONNECTIONS = [
    (11, 12), (11, 13), (13, 15), (12, 14), (14, 16),
    (11, 23), (12, 24), (23, 24),
    (23, 25), (25, 27), (24, 26), (26, 28)
]

def create_base_spiderman_mask(size=700):
    """Membuat tekstur dasar topeng Spider-Man (merah + jaring) tanpa lensa mata statis."""
    img = np.zeros((size, size, 4), dtype=np.uint8)
    cx = size // 2
    cy_dome = 285
    cy_center = 340

    rx_top = 172
    ry_top = 185

    theta_top = np.linspace(np.pi, 2 * np.pi, 140)
    top_x = cx + rx_top * np.cos(theta_top)
    top_y = cy_dome + ry_top * np.sin(theta_top)

    theta_bot = np.linspace(0, np.pi, 160)
    bot_x = cx + rx_top * np.sign(np.cos(theta_bot)) * (np.abs(np.cos(theta_bot)) ** 0.72)
    bot_y = cy_dome + 285 * (np.sin(theta_bot) ** 0.92)

    head_pts = np.vstack([
        np.column_stack([top_x, top_y]),
        np.column_stack([bot_x, bot_y])
    ]).astype(np.int32)

    head_mask = np.zeros((size, size), dtype=np.uint8)
    cv2.fillPoly(head_mask, [head_pts], 255)

    mask_canvas = np.zeros((size, size, 3), dtype=np.uint8)
    cv2.fillPoly(mask_canvas, [head_pts], (12, 22, 230))

    num_rays = 12
    angles = np.linspace(-np.pi / 2, 3 * np.pi / 2, num_rays, endpoint=False)
    ray_dirs = np.column_stack([np.cos(angles), np.sin(angles)])

    ring_distances = [55, 110, 168, 230, 295]
    for r in ring_distances:
        for i in range(num_rays):
            d1 = ray_dirs[i]
            d2 = ray_dirs[(i + 1) % num_rays]

            p1 = np.array([cx + r * d1[0], cy_center + r * 1.08 * d1[1]])
            p2 = np.array([cx + r * d2[0], cy_center + r * 1.08 * d2[1]])

            mid_dir = (d1 + d2) / np.linalg.norm(d1 + d2)
            ctrl = np.array([cx + (r * 0.82) * mid_dir[0], cy_center + (r * 0.82 * 1.08) * mid_dir[1]])

            t_bez = np.linspace(0, 1, 25)[:, None]
            curve_pts = ((1 - t_bez) ** 2 * p1 + 2 * (1 - t_bez) * t_bez * ctrl + (t_bez ** 2) * p2).astype(np.int32)
            cv2.polylines(mask_canvas, [curve_pts.reshape((-1, 1, 2))], False, (15, 15, 18), 3, cv2.LINE_AA)

    for d in ray_dirs:
        end_pt = (int(cx + 420 * d[0]), int(cy_center + 420 * d[1]))
        cv2.line(mask_canvas, (cx, cy_center), end_pt, (15, 15, 18), 3, cv2.LINE_AA)

    img[:, :, :3] = mask_canvas
    img[:, :, 3] = head_mask

    cv2.polylines(img, [head_pts.reshape((-1, 1, 2))], True, (12, 12, 110, 255), 5, cv2.LINE_AA)
    return img

def draw_dynamic_lens(canvas, side, openness, size=700):
    """
    Menggambar lensa mata Spider-Man yang kelopaknya menyipit/melebar dinamis.
    side: -1 (mata kiri), +1 (mata kanan)
    openness: float (0.25 = sangat menyipit, 1.0 = normal, 1.45 = mata melotot/lebar)
    """
    cx = size // 2
    cy_center = 340

    # Titik sudut tetap (sudut dalam hidung & sudut luar pipi)
    p_in = np.array([cx + side * 16, cy_center + 20], dtype=np.float32)
    p_tip = np.array([cx + side * 148, cy_center - 74], dtype=np.float32)
    p_out_low = np.array([cx + side * 126, cy_center + 26], dtype=np.float32)

    # Titik kontrol kelopak ATAS & BAWAH yang bergerak sesuai bukaan mata (openness)
    # Posisi netral saat openness = 1.0: top_y = -54, bot_y = +48
    # Saat menyipit (openness -> 0.25): kelopak atas turun tajam, kelopak bawah ikut naik sedikit
    squint_offset = (1.0 - openness)
    top_y_offset = -54 + squint_offset * 52
    bot_y_offset = 48 - squint_offset * 18

    # Ujung atas luar juga ikut sedikit turun saat menyipit tajam
    p_tip_dyn = np.array([cx + side * 148, cy_center - 74 + squint_offset * 22], dtype=np.float32)

    p_top_ctrl = np.array([cx + side * 82, cy_center + top_y_offset], dtype=np.float32)
    p_side_ctrl = np.array([cx + side * 156, cy_center - 12 + squint_offset * 10], dtype=np.float32)
    p_bot_ctrl = np.array([cx + side * 68, cy_center + bot_y_offset], dtype=np.float32)

    t = np.linspace(0, 1, 30)[:, None]
    c_top = (1 - t) ** 2 * p_in + 2 * (1 - t) * t * p_top_ctrl + (t ** 2) * p_tip_dyn
    c_side = (1 - t) ** 2 * p_tip_dyn + 2 * (1 - t) * t * p_side_ctrl + (t ** 2) * p_out_low
    c_bot = (1 - t) ** 2 * p_out_low + 2 * (1 - t) * t * p_bot_ctrl + (t ** 2) * p_in

    outer_lens = np.vstack([c_top, c_side, c_bot]).astype(np.int32)

    # Gambar bingkai hitam tebal
    cv2.fillPoly(canvas, [outer_lens], (12, 12, 15, 255))
    cv2.polylines(canvas, [outer_lens.reshape((-1, 1, 2))], True, (12, 12, 15, 255), 3, cv2.LINE_AA)

    # Gambar lensa putih di dalam (proporsi ketebalan bingkai tetap terjaga saat menyipit)
    lens_center = np.mean(outer_lens, axis=0)
    scale_y = max(0.35, min(0.72, 0.68 * (0.75 + 0.25 * openness)))
    inner_lens = ((outer_lens - lens_center) * np.array([0.74, scale_y]) + lens_center).astype(np.int32)
    cv2.fillPoly(canvas, [inner_lens], (250, 252, 255, 255))

BASE_SPIDERMAN_TEXTURE = create_base_spiderman_mask(700)

SRC_POINTS = np.array([
    [350, 100],
    [178, 285],
    [522, 285],
    [350, 570],
], dtype=np.float32)

# Variabel smoothing agar animasi kedipan mata mulus dan tidak bergetar
smooth_left_open = 1.0
smooth_right_open = 1.0

def compute_eye_openness(pts):
    """Menghitung rasio bukaan kelopak mata kiri & kanan (normalized EAR)."""
    # Mata kiri (sudah di-flip horizontal): sudut 33 & 133, kelopak atas 159 & bawah 145
    left_width = np.linalg.norm(pts[33] - pts[133]) + 1e-6
    left_height = np.linalg.norm(pts[159] - pts[145])
    left_ear = left_height / left_width

    # Mata kanan: sudut 362 & 263, kelopak atas 386 & bawah 374
    right_width = np.linalg.norm(pts[362] - pts[263]) + 1e-6
    right_height = np.linalg.norm(pts[386] - pts[374])
    right_ear = right_height / right_width

    # Kalibrasi: EAR normal manusia sekitar 0.28 - 0.32
    # Dipetakan ke skala 0.22 (menyipit/merem) sampai 1.45 (melotot lebar)
    left_norm = np.clip((left_ear - 0.12) / 0.18, 0.22, 1.45)
    right_norm = np.clip((right_ear - 0.12) / 0.18, 0.22, 1.45)
    return float(left_norm), float(right_norm)

def overlay_spiderman_mask(frame, face_landmarks, w, h):
    global smooth_left_open, smooth_right_open
    pts = np.array([(lm.x * w, lm.y * h) for lm in face_landmarks], dtype=np.float32)

    # Hitung bukaan mata & terapkan smoothing (70% nilai baru, 30% nilai sebelumnya)
    raw_left, raw_right = compute_eye_openness(pts)
    smooth_left_open = 0.70 * raw_left + 0.30 * smooth_left_open
    smooth_right_open = 0.70 * raw_right + 0.30 * smooth_right_open

    # Salin tekstur dasar lalu gambar lensa dinamis sesuai bukaan mata kiri & kanan
    dynamic_texture = BASE_SPIDERMAN_TEXTURE.copy()
    draw_dynamic_lens(dynamic_texture, side=-1, openness=smooth_left_open)
    draw_dynamic_lens(dynamic_texture, side=1, openness=smooth_right_open)

    forehead = pts[10]
    left_temple = pts[234]
    right_temple = pts[454]
    chin = pts[152]

    head_vec = forehead - chin
    top_head = forehead + head_vec * 0.18
    bottom_chin = chin - head_vec * 0.03

    width_vec = right_temple - left_temple
    left_edge = left_temple - width_vec * 0.07
    right_edge = right_temple + width_vec * 0.07

    dst_points = np.array([
        top_head,
        left_edge,
        right_edge,
        bottom_chin
    ], dtype=np.float32)

    matrix = cv2.getPerspectiveTransform(SRC_POINTS, dst_points)
    warped_mask = cv2.warpPerspective(
        dynamic_texture,
        matrix,
        (w, h),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(0, 0, 0, 0)
    )

    alpha = warped_mask[:, :, 3:4] / 255.0
    frame[:] = (warped_mask[:, :, :3] * alpha + frame * (1.0 - alpha)).astype(np.uint8)

cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

print("Menjalankan Dynamic Spider-Man Mask + AI Hand & Body Detection... Tekan 'q' untuk keluar.")
timestamp_ms = 0

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)
    h, w, _ = frame.shape

    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
    timestamp_ms += 33

    face_result = face_detector.detect_for_video(mp_image, timestamp_ms)
    hand_result = hand_detector.detect_for_video(mp_image, timestamp_ms)
    pose_result = pose_detector.detect_for_video(mp_image, timestamp_ms)

    # 1. Gambar Rangka Tubuh
    for pose_landmarks in pose_result.pose_landmarks:
        for start_idx, end_idx in POSE_CONNECTIONS:
            p1, p2 = pose_landmarks[start_idx], pose_landmarks[end_idx]
            if p1.visibility > 0.5 and p2.visibility > 0.5:
                cv2.line(frame, (int(p1.x * w), int(p1.y * h)), (int(p2.x * w), int(p2.y * h)), (0, 215, 255), 3)
        for lm in pose_landmarks[11:]:
            if lm.visibility > 0.5:
                cv2.circle(frame, (int(lm.x * w), int(lm.y * h)), 5, (0, 100, 255), -1)

    # 2. Tempelkan Topeng Spider-Man Dinamis di Wajah
    for face_landmarks in face_result.face_landmarks:
        overlay_spiderman_mask(frame, face_landmarks, w, h)

    # 3. Gambar Rangka & Sendi Tangan
    for hand_landmarks in hand_result.hand_landmarks:
        for start_idx, end_idx in HAND_CONNECTIONS:
            p1, p2 = hand_landmarks[start_idx], hand_landmarks[end_idx]
            cv2.line(frame, (int(p1.x * w), int(p1.y * h)), (int(p2.x * w), int(p2.y * h)), (121, 44, 250), 2)
        for lm in hand_landmarks:
            x, y = int(lm.x * w), int(lm.y * h)
            cv2.circle(frame, (x, y), 5, (80, 22, 10), -1)
            cv2.circle(frame, (x, y), 3, (255, 180, 255), -1)

    cv2.imshow("Spider-Man Mask + AI Hand & Body Detection", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()