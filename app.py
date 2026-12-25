import tempfile
import hashlib
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import streamlit as st


# ==================================================
# 1. 웹앱 기본 설정
# ==================================================

st.set_page_config(
    page_title="B-HVI AI 8.6",
    page_icon="🏀",
    layout="wide"
)

st.title("🏀 B-HVI AI 8.6 | 고정밀 농구 공간 분석")

st.caption(
    "고정밀 YOLO 탐지 · 선수 후보 ID 검증 · "
    "공격 공간 개방도 · 수비 영향력"
)

st.info(
    "본 프로그램은 농구 공간 구조를 분석하기 위한 "
    "실험용 모델입니다. 실제 경기력이나 정확한 "
    "코트 면적을 측정하지 않습니다."
)


# ==================================================
# 2. YOLO 모델
# ==================================================

@st.cache_resource(show_spinner=False)
def load_model(model_name):

    from ultralytics import YOLO

    return YOLO(model_name)


# ==================================================
# 3. 영상 정보
# ==================================================

@st.cache_data(show_spinner=False)
def get_video_info(video_bytes, suffix):

    with tempfile.NamedTemporaryFile(
        suffix=suffix,
        delete=False
    ) as temp_file:

        temp_file.write(video_bytes)
        video_path = temp_file.name

    cap = None

    try:

        cap = cv2.VideoCapture(video_path)

        if not cap.isOpened():
            raise ValueError("영상을 열 수 없습니다.")

        fps = cap.get(cv2.CAP_PROP_FPS)

        frame_count = cap.get(
            cv2.CAP_PROP_FRAME_COUNT
        )

        if fps <= 0:
            raise ValueError("영상 FPS를 확인할 수 없습니다.")

        duration = frame_count / fps

        return duration, fps, frame_count

    finally:

        if cap is not None:
            cap.release()

        Path(video_path).unlink(missing_ok=True)


# ==================================================
# 4. 영상 프레임 추출
# ==================================================

@st.cache_data(show_spinner=False)
def extract_frame(video_bytes, seconds, suffix):

    with tempfile.NamedTemporaryFile(
        suffix=suffix,
        delete=False
    ) as temp_file:

        temp_file.write(video_bytes)
        video_path = temp_file.name

    cap = None

    try:

        cap = cv2.VideoCapture(video_path)

        if not cap.isOpened():
            raise ValueError("영상을 열 수 없습니다.")

        cap.set(
            cv2.CAP_PROP_POS_MSEC,
            seconds * 1000
        )

        success, frame = cap.read()

        if not success:
            raise ValueError(
                "선택한 장면을 읽지 못했습니다."
            )

        return frame

    finally:

        if cap is not None:
            cap.release()

        Path(video_path).unlink(missing_ok=True)


# ==================================================
# 5. 유니폼 색상 분석
# ==================================================

def classify_uniform(
    frame,
    x1,
    y1,
    x2,
    y2,
    blue_threshold,
    white_threshold
):

    height, width = frame.shape[:2]

    box_width = x2 - x1
    box_height = y2 - y1

    crop_x1 = int(x1 + box_width * 0.25)
    crop_x2 = int(x1 + box_width * 0.75)

    crop_y1 = int(y1 + box_height * 0.20)
    crop_y2 = int(y1 + box_height * 0.52)

    crop_x1 = max(0, min(crop_x1, width))
    crop_x2 = max(0, min(crop_x2, width))

    crop_y1 = max(0, min(crop_y1, height))
    crop_y2 = max(0, min(crop_y2, height))

    if crop_x2 <= crop_x1 or crop_y2 <= crop_y1:
        return "EXCLUDE", 0.0, 0.0

    crop = frame[
        crop_y1:crop_y2,
        crop_x1:crop_x2
    ]

    if crop.size == 0:
        return "EXCLUDE", 0.0, 0.0

    hsv = cv2.cvtColor(
        crop,
        cv2.COLOR_BGR2HSV
    )

    hue = hsv[:, :, 0]
    saturation = hsv[:, :, 1]
    value = hsv[:, :, 2]

    blue_mask = (
        (hue >= 90)
        & (hue <= 135)
        & (saturation >= 65)
        & (value >= 35)
    )

    white_mask = (
        (saturation <= 65)
        & (value >= 155)
    )

    blue_ratio = float(np.mean(blue_mask))
    white_ratio = float(np.mean(white_mask))

    if (
        blue_ratio >= blue_threshold
        and blue_ratio > white_ratio
    ):
        team = "GSW"

    elif (
        white_ratio >= white_threshold
        and white_ratio > blue_ratio
    ):
        team = "NYK"

    else:
        team = "EXCLUDE"

    return (
        team,
        round(blue_ratio, 3),
        round(white_ratio, 3)
    )


# ==================================================
# 6. YOLO 사람 후보 탐지
# ==================================================

def detect_candidates(
    frame,
    model_name,
    confidence,
    image_size,
    auto_confidence,
    blue_threshold,
    white_threshold
):

    model = load_model(model_name)

    result = model.predict(
        source=frame,
        classes=[0],
        conf=confidence,
        imgsz=image_size,
        iou=0.55,
        max_det=100,
        verbose=False
    )[0]

    boxes = result.boxes.xyxy.cpu().numpy()

    scores = result.boxes.conf.cpu().numpy()

    detections = []

    frame_height, frame_width = frame.shape[:2]

    for box, score in zip(boxes, scores):

        x1, y1, x2, y2 = map(float, box)

        box_width = x2 - x1
        box_height = y2 - y1

        # 너무 작은 탐지 영역 제외
        if box_width < 6 or box_height < 12:
            continue

        # 비정상적인 형태의 탐지 영역 제외
        aspect_ratio = box_width / box_height

        if aspect_ratio > 2.0:
            continue

        foot_x = (x1 + x2) / 2
        foot_y = y2

        team, blue_ratio, white_ratio = (
            classify_uniform(
                frame,
                x1,
                y1,
                x2,
                y2,
                blue_threshold,
                white_threshold
            )
        )

        # 신뢰도가 충분하고 색상도 확인된 경우에만
        # 자동으로 선수 후보를 추천
        if (
            score >= auto_confidence
            and team in ["GSW", "NYK"]
        ):
            selected_team = team
            status = "AUTO"

        else:
            selected_team = "EXCLUDE"
            status = "REVIEW"

        detections.append({
            "confidence": float(score),
            "team": selected_team,
            "suggested_team": team,
            "status": status,
            "foot_x": round(foot_x, 1),
            "foot_y": round(foot_y, 1),
            "x1": round(x1, 1),
            "y1": round(y1, 1),
            "x2": round(x2, 1),
            "y2": round(y2, 1),
            "blue_ratio": blue_ratio,
            "white_ratio": white_ratio
        })

    # 신뢰도가 높은 사람부터 ID 부여
    detections.sort(
        key=lambda item: item["confidence"],
        reverse=True
    )

    rows = []

    for number, detection in enumerate(
        detections,
        start=1
    ):

        detection["id"] = number

        detection["confidence"] = round(
            detection["confidence"],
            3
        )

        rows.append(detection)

    columns = [
        "id",
        "team",
        "suggested_team",
        "status",
        "confidence",
        "foot_x",
        "foot_y",
        "x1",
        "y1",
        "x2",
        "y2",
        "blue_ratio",
        "white_ratio"
    ]

    return pd.DataFrame(
        rows,
        columns=columns
    )


# ==================================================
# 7. 선수 데이터 검증
# ==================================================

def validate_players(df):

    required = [
        "id",
        "team",
        "foot_x",
        "foot_y"
    ]

    for column in required:

        if column not in df.columns:
            raise ValueError(
                f"필수 열이 없습니다: {column}"
            )

    data = df.copy()

    for column in [
        "id",
        "foot_x",
        "foot_y"
    ]:

        data[column] = pd.to_numeric(
            data[column],
            errors="raise"
        )

    if data[required].isna().any().any():
        raise ValueError(
            "선수 데이터에 빈칸이 있습니다."
        )

    values = data[
        ["id", "foot_x", "foot_y"]
    ].to_numpy(dtype=float)

    if not np.isfinite(values).all():
        raise ValueError(
            "ID와 좌표는 유효한 숫자여야 합니다."
        )

    if (data["id"] % 1 != 0).any():
        raise ValueError(
            "ID는 정수여야 합니다."
        )

    data["id"] = data["id"].astype(int)

    if data["id"].duplicated().any():
        raise ValueError(
            "ID가 중복됐습니다."
        )

    valid_teams = [
        "GSW",
        "NYK",
        "EXCLUDE"
    ]

    if not data["team"].isin(valid_teams).all():
        raise ValueError(
            "팀 지정이 올바르지 않습니다."
        )

    return data


# ==================================================
# 8. 후보 ID로 선수 추가
# ==================================================

def promote_candidate(df, candidate_id, team):

    data = df.copy()

    mask = data["id"] == candidate_id

    if not mask.any():
        raise ValueError(
            "선택한 후보 ID를 찾을 수 없습니다."
        )

    data.loc[mask, "team"] = team

    if "status" in data.columns:
        data.loc[mask, "status"] = "MANUAL"

    return data


# ==================================================
# 9. 후보 제외
# ==================================================

def exclude_candidate(df, candidate_id):

    data = df.copy()

    mask = data["id"] == candidate_id

    if not mask.any():
        raise ValueError(
            "선택한 후보 ID를 찾을 수 없습니다."
        )

    data.loc[mask, "team"] = "EXCLUDE"

    if "status" in data.columns:
        data.loc[mask, "status"] = "REVIEW"

    return data


# ==================================================
# 10. B-HVI 점수 계산
# ==================================================

def analyze(
    df,
    attack_team,
    handler,
    meters_per_pixel,
    radius
):

    valid = df[
        df["team"].isin(["GSW", "NYK"])
    ].copy()

    attackers = valid[
        valid["team"] == attack_team
    ]

    defenders = valid[
        valid["team"] != attack_team
    ]

    if attackers.empty:
        raise ValueError(
            "공격팀 선수가 없습니다."
        )

    if defenders.empty:
        raise ValueError(
            "수비팀 선수가 없습니다."
        )

    if handler not in attackers["id"].values:
        raise ValueError(
            "온볼 공격수 ID가 올바르지 않습니다."
        )

    pairs = []

    for attacker_index, attacker in attackers.iterrows():

        for defender_index, defender in defenders.iterrows():

            dx = (
                attacker["foot_x"]
                - defender["foot_x"]
            )

            dy = (
                attacker["foot_y"]
                - defender["foot_y"]
            )

            pixel_distance = np.hypot(
                dx,
                dy
            )

            distance = float(
                pixel_distance * meters_per_pixel
            )

            influence = radius / (
                distance + radius
            )

            pairs.append({
                "attacker": int(attacker["id"]),
                "defender": int(defender["id"]),
                "distance_m_proxy": distance,
                "influence": influence
            })

    pair_df = pd.DataFrame(pairs)

    # 공격 공간 점수

    attack_df = pair_df.groupby(
        "attacker",
        as_index=False
    )["influence"].sum()

    attack_df = attack_df.rename(
        columns={
            "influence": "pressure"
        }
    )

    attack_df["space_score"] = (
        1 / (1 + attack_df["pressure"])
    )

    maximum_space = attack_df[
        "space_score"
    ].max()

    attack_df["BHVI_attack"] = (
        100
        * attack_df["space_score"]
        / maximum_space
    )

    attack_df["openness"] = (
        100 * attack_df["space_score"]
    )

    attack_df["pressure_percent"] = (
        100 - attack_df["openness"]
    )

    # 전체 수비 영향력

    defense_df = pair_df.groupby(
        "defender",
        as_index=False
    )["influence"].sum()

    defense_df = defense_df.rename(
        columns={
            "influence": "defensive_influence"
        }
    )

    # 오프볼 수비 영향력

    offball_pairs = pair_df[
        pair_df["attacker"] != handler
    ]

    offball_scores = offball_pairs.groupby(
        "defender"
    )["influence"].sum()

    defense_df["offball_influence"] = (
        defense_df["defender"]
        .map(offball_scores)
        .fillna(0)
    )

    for raw_column, score_column in [
        (
            "defensive_influence",
            "BHVI_defense"
        ),
        (
            "offball_influence",
            "BHVI_offball"
        )
    ]:

        maximum = defense_df[
            raw_column
        ].max()

        if maximum > 0:

            defense_df[score_column] = (
                100
                * defense_df[raw_column]
                / maximum
            )

        else:

            defense_df[score_column] = 0.0

    return (
        attack_df.round(2),
        defense_df.round(2),
        pair_df.round(3)
    )


# ==================================================
# 11. 공격 공간 설명
# ==================================================

def explain_openness(score):

    if score >= 70:

        return (
            "🟢 상대적으로 자유로운 공간입니다. "
            "수비수의 위치 기반 영향력이 낮습니다."
        )

    elif score >= 45:

        return (
            "🟡 어느 정도 공간이 확보되어 있지만 "
            "수비수의 영향도 존재합니다."
        )

    else:

        return (
            "🔴 수비 압박이 큰 공간입니다. "
            "상대적으로 활용하기 어려운 위치입니다."
        )


# ==================================================
# 12. 후보 ID 시각화
# ==================================================

def draw_candidates(frame, candidates):

    image = frame.copy()

    height, width = image.shape[:2]

    for row_number, player in candidates.iterrows():

        player_id = int(player["id"])

        team = player["team"]

        x = int(player["foot_x"])
        y = int(player["foot_y"])

        if team == "GSW":

            color = (255, 120, 0)
            prefix = "P"

        elif team == "NYK":

            color = (255, 255, 255)
            prefix = "P"

        else:

            color = (0, 220, 255)
            prefix = "C"

        label = f"{prefix}{player_id}"

        # 후보 탐지 박스 표시
        if all(
            column in candidates.columns
            for column in ["x1", "y1", "x2", "y2"]
        ):

            x1 = int(player["x1"])
            y1 = int(player["y1"])
            x2 = int(player["x2"])
            y2 = int(player["y2"])

            cv2.rectangle(
                image,
                (x1, y1),
                (x2, y2),
                color,
                1
            )

        # 발 위치 표시
        cv2.circle(
            image,
            (x, y),
            6,
            color,
            -1
        )

        font = cv2.FONT_HERSHEY_SIMPLEX

        text_size, baseline = cv2.getTextSize(
            label,
            font,
            0.55,
            2
        )

        text_width = text_size[0]
        text_height = text_size[1]

        text_x = max(
            2,
            min(
                x + 7,
                width - text_width - 2
            )
        )

        text_y = max(
            text_height + 3,
            min(
                y - 8,
                height - 3
            )
        )

        # 검은색 테두리
        cv2.putText(
            image,
            label,
            (text_x, text_y),
            font,
            0.55,
            (0, 0, 0),
            4,
            cv2.LINE_AA
        )

        # 실제 ID
        cv2.putText(
            image,
            label,
            (text_x, text_y),
            font,
            0.55,
            color,
            2,
            cv2.LINE_AA
        )

    return image


# ==================================================
# 13. 공간 시각화
# ==================================================

def draw_analysis(
    frame,
    players,
    attack_team,
    attack_df=None,
    defense_df=None,
    show_ids=True,
    show_attack_space=True,
    show_defense_zones=True,
    show_scores=True,
    zone_radius_m=1.05,
    meters_per_pixel=0.02,
    zone_opacity=0.35
):

    image = frame.copy()
    overlay = image.copy()

    image_height, image_width = image.shape[:2]

    openness_scores = {}
    defense_scores = {}

    if attack_df is not None:

        openness_scores = dict(
            zip(
                attack_df["attacker"],
                attack_df["openness"]
            )
        )

    if defense_df is not None:

        defense_scores = dict(
            zip(
                defense_df["defender"],
                defense_df["BHVI_defense"]
            )
        )

    radius_px = max(
        1,
        int(zone_radius_m / meters_per_pixel)
    )

    radius_y = max(
        1,
        int(radius_px * 0.45)
    )

    # 공격 공간 및 수비 영역

    for row_number, player in players.iterrows():

        team = player["team"]

        if team == "EXCLUDE":
            continue

        player_id = int(player["id"])

        x = int(player["foot_x"])
        y = int(player["foot_y"])

        is_attacker = team == attack_team

        if (
            is_attacker
            and show_attack_space
            and player_id in openness_scores
        ):

            openness = openness_scores[player_id]

            attack_radius = max(
                8,
                int(
                    radius_px
                    * (0.35 + openness / 100)
                )
            )

            cv2.ellipse(
                overlay,
                (x, y),
                (
                    attack_radius,
                    max(
                        1,
                        int(attack_radius * 0.45)
                    )
                ),
                0,
                0,
                360,
                (60, 210, 60),
                -1
            )

        if (
            not is_attacker
            and show_defense_zones
        ):

            cv2.ellipse(
                overlay,
                (x, y),
                (radius_px, radius_y),
                0,
                0,
                360,
                (50, 70, 255),
                -1
            )

    image = cv2.addWeighted(
        overlay,
        zone_opacity,
        image,
        1 - zone_opacity,
        0
    )

    # 선수 ID와 점수

    for row_number, player in players.iterrows():

        team = player["team"]

        if team == "EXCLUDE":
            continue

        player_id = int(player["id"])

        x = int(player["foot_x"])
        y = int(player["foot_y"])

        is_attacker = team == attack_team

        if is_attacker:

            color = (50, 255, 50)
            prefix = "A"

        else:

            color = (50, 100, 255)
            prefix = "D"

        cv2.circle(
            image,
            (x, y),
            6,
            color,
            -1
        )

        if show_ids:

            label = f"{prefix}{player_id}"

            font = cv2.FONT_HERSHEY_SIMPLEX

            text_size, baseline = cv2.getTextSize(
                label,
                font,
                0.55,
                2
            )

            text_width = text_size[0]
            text_height = text_size[1]

            text_x = max(
                2,
                min(
                    x + 7,
                    image_width - text_width - 2
                )
            )

            text_y = max(
                text_height + 3,
                min(
                    y - 8,
                    image_height - 3
                )
            )

            cv2.putText(
                image,
                label,
                (text_x, text_y),
                font,
                0.55,
                (0, 0, 0),
                4,
                cv2.LINE_AA
            )

            cv2.putText(
                image,
                label,
                (text_x, text_y),
                font,
                0.55,
                color,
                2,
                cv2.LINE_AA
            )

        if show_scores:

            if is_attacker:

                score = openness_scores.get(player_id)

                if score is None:
                    continue

                score_text = f"OPEN {score:.0f}"

            else:

                score = defense_scores.get(player_id)

                if score is None:
                    continue

                score_text = f"DEF {score:.0f}"

            font = cv2.FONT_HERSHEY_SIMPLEX

            text_size, baseline = cv2.getTextSize(
                score_text,
                font,
                0.43,
                1
            )

            text_width = text_size[0]
            text_height = text_size[1]

            text_x = max(
                2,
                min(
                    x + 8,
                    image_width - text_width - 3
                )
            )

            text_y = max(
                text_height + 5,
                min(
                    y + 22,
                    image_height - 5
                )
            )

            cv2.rectangle(
                image,
                (
                    text_x - 3,
                    text_y - text_height - 4
                ),
                (
                    text_x + text_width + 3,
                    text_y + 4
                ),
                (20, 20, 20),
                -1
            )

            cv2.putText(
                image,
                score_text,
                (text_x, text_y),
                font,
                0.43,
                (255, 255, 255),
                1,
                cv2.LINE_AA
            )

    return image


# ==================================================
# 14. 사이드바
# ==================================================

with st.sidebar:

    st.header("🤖 AI 탐지 설정")

    model_choice = st.selectbox(
        "YOLO 모델",
        [
            "YOLO11s (권장)",
            "YOLO11n (빠른 모드)",
            "YOLO11m (정밀 모드)"
        ]
    )

    model_map = {
        "YOLO11n (빠른 모드)": "yolo11n.pt",
        "YOLO11s (권장)": "yolo11s.pt",
        "YOLO11m (정밀 모드)": "yolo11m.pt"
    }

    model_name = model_map[model_choice]

    confidence = st.slider(
        "후보 탐지 최소 신뢰도",
        min_value=0.05,
        max_value=0.50,
        value=0.10,
        step=0.05
    )

    auto_confidence = st.slider(
        "자동 추천 최소 신뢰도",
        min_value=0.30,
        max_value=0.95,
        value=0.60,
        step=0.05
    )

    image_size = st.select_slider(
        "AI 입력 이미지 크기",
        options=[640, 768, 960, 1280],
        value=960
    )

    st.caption(
        "낮은 신뢰도의 사람도 후보로 표시하지만, "
        "자동 추천은 더 높은 기준을 사용합니다."
    )

    st.divider()

    st.header("🏀 경기 설정")

    attack_team = st.selectbox(
        "공격팀",
        ["GSW", "NYK"]
    )

    meters_per_pixel = st.number_input(
        "실험용 픽셀→미터 비율",
        min_value=0.0001,
        max_value=1.0,
        value=0.02,
        step=0.005,
        format="%.4f"
    )

    radius = st.number_input(
        "B-HVI 영향력 상수 r",
        min_value=0.1,
        value=1.05,
        step=0.05
    )

    st.divider()

    st.header("🎨 공간 시각화")

    show_ids = st.toggle(
        "선수 ID 표시",
        value=True
    )

    show_attack_space = st.toggle(
        "🟢 공격 공간 표시",
        value=True
    )

    show_defense_zones = st.toggle(
        "🔴 수비 영역 표시",
        value=True
    )

    show_scores = st.toggle(
        "점수 표시",
        value=True
    )

    zone_radius_m = st.slider(
        "수비 영역 반경 (실험용 m)",
        min_value=0.3,
        max_value=3.0,
        value=1.05,
        step=0.05
    )

    zone_opacity = st.slider(
        "영역 투명도",
        min_value=0.1,
        max_value=0.8,
        value=0.35,
        step=0.05
    )

    st.divider()

    st.header("🎨 팀 자동 분류")

    blue_threshold = st.slider(
        "파란색 판정 최소 비율",
        min_value=0.05,
        max_value=0.70,
        value=0.18,
        step=0.01
    )

    white_threshold = st.slider(
        "흰색 판정 최소 비율",
        min_value=0.05,
        max_value=0.70,
        value=0.25,
        step=0.01
    )

    st.caption(
        "파란색 = GSW | 흰색 = NYK\n\n"
        "자동 추천 결과는 직접 검증해야 합니다."
    )


# ==================================================
# 15. 영상 업로드
# ==================================================

uploaded_video = st.file_uploader(
    "🏀 NBA 경기 영상 업로드",
    type=["mp4", "mov", "m4v"]
)

if uploaded_video is None:

    st.info(
        "분석할 NBA 경기 영상을 업로드하세요."
    )

    st.stop()


video_bytes = uploaded_video.getvalue()

video_hash = hashlib.sha256(
    video_bytes
).hexdigest()

video_key = (
    uploaded_video.name,
    video_hash
)

suffix = Path(
    uploaded_video.name
).suffix.lower()

if st.session_state.get("video_key") != video_key:

    st.session_state["video_key"] = video_key

    st.session_state.pop("candidates", None)
    st.session_state.pop("result", None)
    st.session_state.pop("result_signature", None)

    st.session_state["candidate_version"] = (
        st.session_state.get("candidate_version", 0) + 1
    )


# ==================================================
# 16. 영상 정보
# ==================================================

try:

    duration, fps, frame_count = get_video_info(
        video_bytes,
        suffix
    )

except Exception as error:

    st.error(str(error))
    st.stop()


# ==================================================
# 17. 영상 재생
# ==================================================

st.subheader("1. 경기 영상 재생")

st.video(video_bytes)

st.caption(
    "영상을 재생하거나 일시정지하면서 "
    "분석할 장면을 확인하세요."
)


# ==================================================
# 18. 분석 시점 선택
# ==================================================

st.subheader("2. 분석할 장면 선택")

maximum_time = max(
    0.0,
    (frame_count - 1) / fps
)

if maximum_time <= 0:

    st.error("분석 가능한 영상 길이가 없습니다.")
    st.stop()

analysis_seconds = st.slider(
    "⏩ 분석 시점 이동",
    min_value=0.0,
    max_value=float(maximum_time),
    value=min(3.0, float(maximum_time)),
    step=0.1
)

st.caption(
    f"전체 영상: {duration:.1f}초 | "
    f"선택 시점: {analysis_seconds:.1f}초"
)


# ==================================================
# 19. 프레임 추출
# ==================================================

try:

    frame = extract_frame(
        video_bytes,
        analysis_seconds,
        suffix
    )

except Exception as error:

    st.error(str(error))
    st.stop()


st.image(
    cv2.cvtColor(
        frame,
        cv2.COLOR_BGR2RGB
    ),
    caption=f"{analysis_seconds:.1f}초 분석 장면",
    use_container_width=True
)


# ==================================================
# 20. 장면 변경 확인
# ==================================================

frame_key = (
    video_key,
    round(analysis_seconds, 2)
)

if st.session_state.get("frame_key") != frame_key:

    st.session_state["frame_key"] = frame_key

    st.session_state.pop("candidates", None)
    st.session_state.pop("result", None)
    st.session_state.pop("result_signature", None)

    st.session_state["candidate_version"] = (
        st.session_state.get("candidate_version", 0) + 1
    )


# ==================================================
# 21. AI 후보 탐지
# ==================================================

st.subheader("3. AI 사람 후보 탐지")

if st.button(
    "🤖 모든 사람 후보 탐지",
    type="primary"
):

    try:

        with st.spinner(
            "YOLO가 사람 후보를 탐지하고 있습니다..."
        ):

            candidates = detect_candidates(
                frame,
                model_name,
                confidence,
                image_size,
                auto_confidence,
                blue_threshold,
                white_threshold
            )

        st.session_state["candidates"] = candidates

        st.session_state.pop("result", None)
        st.session_state.pop("result_signature", None)

        st.session_state["candidate_version"] = (
            st.session_state.get("candidate_version", 0) + 1
        )

        auto_count = int(
            (candidates["status"] == "AUTO").sum()
        )

        st.success(
            f"총 {len(candidates)}명 후보 탐지 완료! "
            f"자동 추천: {auto_count}명"
        )

    except Exception as error:

        st.error(
            f"탐지 오류: {error}"
        )


# ==================================================
# 22. CSV 불러오기
# ==================================================

uploaded_csv = st.file_uploader(
    "또는 선수 좌표 CSV 불러오기",
    type=["csv"]
)

if uploaded_csv is not None:

    if st.button("CSV 불러오기"):

        try:

            csv_data = pd.read_csv(uploaded_csv)

            if (
                "id" not in csv_data.columns
                and "detection_id" in csv_data.columns
            ):

                csv_data = csv_data.rename(
                    columns={"detection_id": "id"}
                )

            csv_data = validate_players(csv_data)

            st.session_state["candidates"] = csv_data

            st.session_state.pop("result", None)
            st.session_state.pop("result_signature", None)

            st.session_state["candidate_version"] = (
                st.session_state.get("candidate_version", 0) + 1
            )

            st.success("CSV를 불러왔습니다.")

        except Exception as error:

            st.error(str(error))


# ==================================================
# 23. 후보 데이터 확인
# ==================================================

if "candidates" not in st.session_state:

    st.info(
        "모든 사람 후보 탐지 버튼을 누르면 "
        "후보 ID가 경기 화면에 표시됩니다."
    )

    st.stop()


st.subheader("4. 모든 후보 ID 확인")

st.markdown(
    """
    화면 표시 안내

    🟡 C번호: 아직 선택하지 않은 사람 후보

    🔵 P번호: GSW로 지정된 선수 후보

    ⚪ P번호: NYK로 지정된 선수 후보

    후보 ID는 실제 선수 등번호가 아닙니다.
    """
)


# ==================================================
# 24. 선수 검증 표
# ==================================================

candidate_version = st.session_state.get(
    "candidate_version",
    0
)

editor_key = f"candidate_editor_{candidate_version}"

edited_candidates = st.data_editor(
    st.session_state["candidates"],
    num_rows="fixed",
    hide_index=True,
    use_container_width=True,
    key=editor_key,
    disabled=[
        "id",
        "confidence",
        "suggested_team",
        "status",
        "x1",
        "y1",
        "x2",
        "y2",
        "blue_ratio",
        "white_ratio"
    ],
    column_config={
        "team": st.column_config.SelectboxColumn(
            "팀",
            options=["GSW", "NYK", "EXCLUDE"],
            required=True
        ),
        "confidence": st.column_config.NumberColumn(
            "AI 신뢰도",
            format="%.3f"
        )
    }
)

try:

    edited_candidates = validate_players(
        edited_candidates
    )

except Exception as error:

    st.error(
        f"후보 데이터 오류: {error}"
    )

    st.stop()


# ==================================================
# 25. 모든 후보 ID 시각화
# ==================================================

candidate_image = draw_candidates(
    frame,
    edited_candidates
)

st.image(
    cv2.cvtColor(
        candidate_image,
        cv2.COLOR_BGR2RGB
    ),
    caption="모든 사람 후보 ID",
    use_container_width=True
)

st.caption(
    "AI가 탐지한 모든 후보를 표시합니다. "
    "EXCLUDE 상태의 후보도 C번호로 확인할 수 있습니다."
)


# ==================================================
# 26. 낮은 신뢰도 후보 직접 추가
# ==================================================

st.subheader("5. 후보 ID로 선수 추가")

st.info(
    "AI가 자동 추천하지 않은 실제 선수가 있다면 "
    "화면에 표시된 C번호를 선택해서 추가하세요. "
    "좌표를 직접 입력할 필요가 없습니다."
)

excluded_candidates = edited_candidates[
    edited_candidates["team"] == "EXCLUDE"
]

if not excluded_candidates.empty:

    candidate_ids = excluded_candidates[
        "id"
    ].astype(int).tolist()

    with st.form("promote_candidate_form"):

        selected_id = st.selectbox(
            "추가할 후보 ID",
            candidate_ids
        )

        selected_team = st.selectbox(
            "선수 팀",
            ["GSW", "NYK"]
        )

        promote_button = st.form_submit_button(
            "➕ 선택한 후보를 선수로 추가",
            type="primary"
        )

    if promote_button:

        updated = promote_candidate(
            edited_candidates,
            selected_id,
            selected_team
        )

        st.session_state["candidates"] = updated

        st.session_state.pop("result", None)
        st.session_state.pop("result_signature", None)

        st.session_state["candidate_version"] = (
            st.session_state.get("candidate_version", 0) + 1
        )

        st.rerun()

else:

    st.success(
        "현재 모든 후보가 팀에 지정되어 있습니다."
    )


# ==================================================
# 27. 잘못 선택된 후보 제외
# ==================================================

st.subheader("6. 잘못 선택된 사람 제외")

selected_players = edited_candidates[
    edited_candidates["team"].isin(["GSW", "NYK"])
]

if not selected_players.empty:

    selected_ids = selected_players[
        "id"
    ].astype(int).tolist()

    with st.form("exclude_candidate_form"):

        exclude_id = st.selectbox(
            "제외할 후보 ID",
            selected_ids
        )

        exclude_button = st.form_submit_button(
            "❌ 선택한 후보 제외"
        )

    if exclude_button:

        updated = exclude_candidate(
            edited_candidates,
            exclude_id
        )

        st.session_state["candidates"] = updated

        st.session_state.pop("result", None)
        st.session_state.pop("result_signature", None)

        st.session_state["candidate_version"] = (
            st.session_state.get("candidate_version", 0) + 1
        )

        st.rerun()


# ==================================================
# 28. 팀별 선수 수
# ==================================================

st.subheader("7. 최종 선수 확인")

gsw_count = int(
    (edited_candidates["team"] == "GSW").sum()
)

nyk_count = int(
    (edited_candidates["team"] == "NYK").sum()
)

exclude_count = int(
    (edited_candidates["team"] == "EXCLUDE").sum()
)

col1, col2, col3 = st.columns(3)

with col1:
    st.metric("GSW", gsw_count)

with col2:
    st.metric("NYK", nyk_count)

with col3:
    st.metric("미선택 후보", exclude_count)

if gsw_count == 5 and nyk_count == 5:

    st.success(
        "양 팀 선수 5명씩 지정되었습니다. "
        "실제 경기 화면과 일치하는지 확인하세요."
    )

else:

    st.warning(
        "현재 선택된 선수 수가 5대5와 다릅니다. "
        "실제 선수를 확인하고 누락된 후보를 추가하세요. "
        "프로그램이 임의로 10명을 채우지는 않습니다."
    )


# ==================================================
# 29. 최종 선수 ID 미리보기
# ==================================================

st.subheader("8. 공격수·수비수 위치 확인")

preview_image = draw_analysis(
    frame=frame,
    players=edited_candidates,
    attack_team=attack_team,
    show_ids=True,
    show_attack_space=False,
    show_defense_zones=show_defense_zones,
    show_scores=False,
    zone_radius_m=zone_radius_m,
    meters_per_pixel=meters_per_pixel,
    zone_opacity=zone_opacity
)

st.image(
    cv2.cvtColor(
        preview_image,
        cv2.COLOR_BGR2RGB
    ),
    caption="최종 선택된 공격수와 수비수",
    use_container_width=True
)


# ==================================================
# 30. 온볼 공격수 선택
# ==================================================

attack_ids = edited_candidates.loc[
    edited_candidates["team"] == attack_team,
    "id"
].astype(int).tolist()

if attack_ids:

    handler = st.selectbox(
        "🏀 공을 가진 공격수 ID",
        attack_ids
    )

else:

    handler = None

    st.warning(
        "공격팀 선수를 지정하세요."
    )


# ==================================================
# 31. 분석 입력 변경 확인
# ==================================================

analysis_signature = (
    edited_candidates.to_json(orient="records"),
    attack_team,
    handler,
    meters_per_pixel,
    radius,
    frame_key
)

if (
    st.session_state.get("result_signature")
    != analysis_signature
):

    st.session_state.pop("result", None)


# ==================================================
# 32. B-HVI 분석 실행
# ==================================================

if st.button(
    "📊 현재 장면 B-HVI 분석",
    type="primary"
):

    if handler is None:

        st.error(
            "온볼 공격수를 선택하세요."
        )

    else:

        try:

            attack_result, defense_result, pair_result = analyze(
                edited_candidates,
                attack_team,
                handler,
                meters_per_pixel,
                radius
            )

            st.session_state["result"] = (
                attack_result,
                defense_result,
                pair_result,
                edited_candidates.copy(),
                frame.copy(),
                attack_team,
                meters_per_pixel
            )

            st.session_state[
                "result_signature"
            ] = analysis_signature

            st.success(
                "B-HVI 분석이 완료되었습니다!"
            )

        except Exception as error:

            st.error(
                f"분석 오류: {error}"
            )


# ==================================================
# 33. 분석 결과
# ==================================================

if "result" in st.session_state:

    (
        attack_result,
        defense_result,
        pair_result,
        used_players,
        source_frame,
        used_attack_team,
        used_meters_per_pixel
    ) = st.session_state["result"]

    st.divider()

    st.subheader(
        "9. 공격 공간 및 수비 압박 분석"
    )

    st.markdown(
        """
        ### 🎨 화면 해석

        🟢 초록색: 공격 공간 개방도

        🔴 빨간색: 수비수의 실험용 영향 영역

        OPEN: 공격 공간 개방도

        DEF: 수비 영향력

        점수는 실제 코트 면적의 비율이 아닌
        위치 기반 실험용 지표입니다.
        """
    )

    # ==================================================
    # 34. 최종 시각화
    # ==================================================

    final_image = draw_analysis(
        frame=source_frame,
        players=used_players,
        attack_team=used_attack_team,
        attack_df=attack_result,
        defense_df=defense_result,
        show_ids=show_ids,
        show_attack_space=show_attack_space,
        show_defense_zones=show_defense_zones,
        show_scores=show_scores,
        zone_radius_m=zone_radius_m,
        meters_per_pixel=used_meters_per_pixel,
        zone_opacity=zone_opacity
    )

    st.image(
        cv2.cvtColor(
            final_image,
            cv2.COLOR_BGR2RGB
        ),
        caption="B-HVI AI 8.6 분석 결과",
        use_container_width=True
    )

    # ==================================================
    # 35. 공격 공간 그래프
    # ==================================================

    st.subheader("10. 공격 공간 개방도")

    openness_chart = attack_result.set_index(
        "attacker"
    )[
        ["openness", "pressure_percent"]
    ]

    st.bar_chart(openness_chart)

    # ==================================================
    # 36. 선수별 쉬운 해석
    # ==================================================

    st.subheader("11. 선수별 공간 해석")

    for row_number, player in attack_result.iterrows():

        player_id = int(player["attacker"])

        openness = float(player["openness"])

        pressure = float(
            player["pressure_percent"]
        )

        st.markdown(
            f"### 🏀 공격수 A{player_id}"
        )

        left, right = st.columns(2)

        with left:

            st.metric(
                "🟢 공격 공간 개방도",
                f"{openness:.1f}점"
            )

        with right:

            st.metric(
                "🔴 수비 압박도",
                f"{pressure:.1f}점"
            )

        st.progress(
            min(100, max(0, int(openness)))
        )

        st.info(
            explain_openness(openness)
        )

    # ==================================================
    # 37. 수비 영향력 그래프
    # ==================================================

    st.subheader("12. 수비수별 영향력")

    defense_chart = defense_result.set_index(
        "defender"
    )[
        ["BHVI_defense", "BHVI_offball"]
    ]

    st.bar_chart(defense_chart)

    st.dataframe(
        defense_result,
        hide_index=True,
        use_container_width=True
    )

    # ==================================================
    # 38. 공격 데이터
    # ==================================================

    st.subheader("13. 공격 공간 데이터")

    st.dataframe(
        attack_result,
        hide_index=True,
        use_container_width=True
    )

    # ==================================================
    # 39. 선수 간 거리
    # ==================================================

    st.subheader("14. 선수 간 거리 분석")

    st.dataframe(
        pair_result,
        hide_index=True,
        use_container_width=True
    )

    # ==================================================
    # 40. 이미지 다운로드
    # ==================================================

    success, image_buffer = cv2.imencode(
        ".png",
        final_image
    )

    if success:

        st.download_button(
            label="📥 분석 이미지 다운로드",
            data=image_buffer.tobytes(),
            file_name="BHVI_8_6_result.png",
            mime="image/png"
        )

    # ==================================================
    # 41. CSV 다운로드
    # ==================================================

    download_tables = [
        (
            "공격 공간 CSV",
            attack_result,
            "BHVI_attack.csv"
        ),
        (
            "수비 영향력 CSV",
            defense_result,
            "BHVI_defense.csv"
        ),
        (
            "선수 간 거리 CSV",
            pair_result,
            "BHVI_distances.csv"
        ),
        (
            "선수 후보 CSV",
            used_players,
            "BHVI_candidates.csv"
        )
    ]

    for title, table, filename in download_tables:

        csv_bytes = table.to_csv(
            index=False
        ).encode("utf-8-sig")

        st.download_button(
            label="📥 " + title,
            data=csv_bytes,
            file_name=filename,
            mime="text/csv"
        )


# ==================================================
# 42. 분석 원리 설명
# ==================================================

st.divider()

st.markdown(
    "### 📘 B-HVI AI 8.6 분석 원리"
)

st.markdown(
    """
    1. 사람 후보 탐지

    YOLO11 모델을 사용해 사람 후보를 탐지합니다.

    낮은 신뢰도의 후보도 별도로 보관합니다.

    2. 자동 선수 추천

    사람 탐지 신뢰도와 유니폼 색상을 이용합니다.

    높은 신뢰도의 후보라도 실제 선수인지
    사용자가 검증해야 합니다.

    3. 후보 ID 검증

    모든 사람 후보에게 ID를 부여합니다.

    EXCLUDE 상태의 후보도 화면에서 확인할 수 있습니다.

    4. 수동 선수 추가

    사용자가 후보 ID를 선택하고 팀을 지정합니다.

    좌표를 직접 입력할 필요가 없습니다.

    5. 수비 영향력

    I(d) = r / (d + r)

    6. 공격 공간 점수

    space_score = 1 / (1 + pressure)

    7. 공격 공간 개방도

    openness = 100 × space_score

    8. 수비 압박도

    pressure_percent = 100 - openness

    9. 공간 시각화

    초록색은 공격 공간 개방도를,
    빨간색은 수비수의 실험용 영향 영역을 나타냅니다.

    실제 코트 면적이나 정확한 수비 가능 거리를
    측정한 것은 아닙니다.
    """
)

st.caption(
    "B-HVI AI 8.6 | "
    "Basketball Spatial & Defensive Influence Analysis"
)
