import streamlit as st
import cv2
import numpy as np
import mediapipe as mp

# アプリのタイトル
st.title("🪑 AI姿勢チェックアプリ")
st.write("画像をアップロードするか、カメラで撮影するとAIが姿勢を判定します。")

# モデルの読み込み
model_path = "pose_landmarker.task"

BaseOptions = mp.tasks.BaseOptions
PoseLandmarker = mp.tasks.vision.PoseLandmarker
PoseLandmarkerOptions = mp.tasks.vision.PoseLandmarkerOptions
VisionRunningMode = mp.tasks.vision.RunningMode

options = PoseLandmarkerOptions(
    base_options=BaseOptions(model_asset_path=model_path),
    running_mode=VisionRunningMode.IMAGE
)

# 角度を計算する関数
def calculate_angle(a, b, c):
    a = np.array(a)
    b = np.array(b)
    c = np.array(c)

    ba = a - b
    bc = c - b

    denominator = np.linalg.norm(ba) * np.linalg.norm(bc)

    if denominator == 0:
        return None

    cosine = np.dot(ba, bc) / denominator
    cosine = np.clip(cosine, -1.0, 1.0)

    angle = np.degrees(np.arccos(cosine))

    return angle


# 骨格の接続順序
POSE_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 7), (0, 4),
    (4, 5), (5, 6), (6, 8), (9, 10),
    (11, 12), (11, 13), (13, 15), (15, 17),
    (15, 19), (15, 21), (17, 19), (12, 14),
    (14, 16), (16, 18), (16, 20), (16, 22),
    (18, 20), (11, 23), (12, 24), (23, 24),
    (23, 25), (24, 26), (25, 27), (26, 28),
    (27, 29), (28, 30), (29, 31), (30, 32),
    (27, 31), (28, 32)
]


# 姿勢を判定する関数
def check_posture(upload_img):

    # 画像を読み込む
    bytes_data = upload_img.getvalue()

    img = cv2.imdecode(
        np.frombuffer(bytes_data, np.uint8),
        cv2.IMREAD_COLOR
    )

    if img is None:
        st.error("画像を読み込めませんでした。")
        return

    # BGRからRGBに変換
    image_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    # MediaPipeのImage形式に変換
    mp_image = mp.Image(
        image_format=mp.ImageFormat.SRGB,
        data=image_rgb
    )

    # 骨格推定を実行
    with PoseLandmarker.create_from_options(options) as landmarker:
        result = landmarker.detect(mp_image)

    # 人物が検出されたか確認
    if not result.pose_landmarks:
        st.error("人物を検出できませんでした。別の画像を使用してください。")
        return

    pose_landmarks = result.pose_landmarks[0]

    height, width, _ = image_rgb.shape

    # 骨格描画用の画像
    annotated_image = np.copy(image_rgb)

    # 骨格の線を描画
    for start_idx, end_idx in POSE_CONNECTIONS:

        start_point = (
            int(pose_landmarks[start_idx].x * width),
            int(pose_landmarks[start_idx].y * height)
        )

        end_point = (
            int(pose_landmarks[end_idx].x * width),
            int(pose_landmarks[end_idx].y * height)
        )

        cv2.line(
            annotated_image,
            start_point,
            end_point,
            (255, 255, 255),
            2
        )

    # 関節の点を描画
    for landmark in pose_landmarks:

        x = int(landmark.x * width)
        y = int(landmark.y * height)

        cv2.circle(
            annotated_image,
            (x, y),
            4,
            (255, 0, 0),
            -1
        )

    # 左右の耳・肩・腰
    sides = [
        (7, 11, 23, "左側"),
        (8, 12, 24, "右側")
    ]

    best_side = None
    best_visibility = -1

    # 検出状態が良い側を選択
    for ear_idx, shoulder_idx, hip_idx, side_name in sides:

        visibility = min(
            getattr(pose_landmarks[ear_idx], "visibility", 0),
            getattr(pose_landmarks[shoulder_idx], "visibility", 0),
            getattr(pose_landmarks[hip_idx], "visibility", 0)
        )

        if visibility > best_visibility:
            best_visibility = visibility
            best_side = (ear_idx, shoulder_idx, hip_idx, side_name)

    st.subheader("姿勢判定結果")

    # 検出状態を確認
    if best_visibility < 0.5:

        st.warning(
            "耳・肩・腰を検出できませんでした。"
            "横から撮影した画像を使用してください。"
        )

    else:

        ear_idx, shoulder_idx, hip_idx, side_name = best_side

        # 耳・肩・腰の座標
        ear = (
            pose_landmarks[ear_idx].x * width,
            pose_landmarks[ear_idx].y * height
        )

        shoulder = (
            pose_landmarks[shoulder_idx].x * width,
            pose_landmarks[shoulder_idx].y * height
        )

        hip = (
            pose_landmarks[hip_idx].x * width,
            pose_landmarks[hip_idx].y * height
        )

        # 角度を計算
        angle = calculate_angle(ear, shoulder, hip)

        if angle is None:
            st.error("角度を計算できませんでした。")

        else:

            st.write(f"検出した側：{side_name}")
            st.metric("耳・肩・腰の角度", f"{angle:.1f}度")

            # 姿勢判定
            threshold = 160

            if angle >= threshold:
                st.success("判定：良い姿勢")
            else:
                st.warning("判定：悪い姿勢")

    # 骨格画像を表示
    st.subheader("骨格検出結果")

    st.image(
        annotated_image,
        channels="RGB",
        caption="MediaPipeによる骨格検出"
    )


# 入力方法を選択
st.subheader("画像の入力方法")

input_method = st.radio(
    "どちらの方法で判定しますか？",
    ["画像をアップロード", "カメラで撮影"]
)

# 画像アップロード
if input_method == "画像をアップロード":

    upload_img = st.file_uploader(
        "画像ファイルを選択してください",
        type=["png", "jpg", "jpeg"]
    )

# カメラ撮影
else:

    upload_img = st.camera_input(
        "カメラで姿勢を撮影してください"
    )

# 画像が入力されたら判定
if upload_img is not None:

    check_posture(upload_img)
