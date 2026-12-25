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
    page_title="B-HVI AI 8.5",
    page_icon="🏀",
    layout="wide"
)

st.title("🏀 B-HVI AI 8.5 | 농구 공간 분석")

st.caption(
    "YOLO11s 선수 탐지 · 선수 수동 추가 · "
    "공격 공간 개방도 · 수비 영향력 분석"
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
# 3. 영상 프레임 추출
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

            raise ValueError(
                "영상 파일을 열 수 없습니다."
            )

        fps = cap.get(cv2.CAP_PROP_FPS)

        frame_count = cap.get(
            cv2.CAP_PROP_FRAME_COUNT
        )

        if fps <= 0:

            raise ValueError(
                "영상 FPS를 확인할 수 없습니다."
            )

        duration = frame_count / fps

        maximum_time = max(
            0.0,
            (frame_count - 1) / fps
        )

        selected_time = min(
            max(0.0, seconds),
            maximum_time
        )

        cap.set(
            cv2.CAP_PROP_POS_MSEC,
            selected_time * 1000
        )

        success, frame = cap.read()

        if not success:

            raise ValueError(
                "선택한 장면을 읽지 못했습니다."
            )

        return frame, duration, fps

    finally:

        if cap is not None:

            cap.release()

        Path(video_path).unlink(
            missing_ok=True
        )


# ==================================================
# 4. 영상 길이 확인
# ==================================================

@st.cache_data(show_spinner=False)
def get_video_duration(video_bytes, suffix):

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

            raise ValueError(
                "영상을 열 수 없습니다."
            )

        fps = cap.get(cv2.CAP_PROP_FPS)

        frame_count = cap.get(
            cv2.CAP_PROP_FRAME_COUNT
        )

        if fps <= 0:

            raise ValueError(
                "영상 FPS를 확인할 수 없습니다."
            )

        return frame_count / fps, fps

    finally:

        if cap is not None:

            cap.release()

        Path(video_path).unlink(
            missing_ok=True
        )


# ==================================================
# 5. 유니폼 색상 자동 분류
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

    crop_x1 = int(
        x1 + box_width * 0.25
    )

    crop_x2 = int(
        x1 + box_width * 0.75
    )

    crop_y1 = int(
        y1 + box_height * 0.20
    )

    crop_y2 = int(
        y1 + box_height * 0.52
    )

    crop_x1 = max(
        0,
        min(crop_x1, width)
    )

    crop_x2 = max(
        0,
        min(crop_x2, width)
    )

    crop_y1 = max(
        0,
        min(crop_y1, height)
    )

    crop_y2 = max(
        0,
        min(crop_y2, height)
    )

    if (
        crop_x2 <= crop_x1
        or crop_y2 <= crop_y1
    ):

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

    blue_ratio = float(
        np.mean(blue_mask)
    )

    white_ratio = float(
        np.mean(white_mask)
    )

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
# 6. YOLO 선수 자동 탐지
# ==================================================

def detect_players(
    frame,
    model_name,
    confidence,
    image_size,
    blue_threshold,
    white_threshold
):

    model = load_model(model_name)

    result = model.predict(
        source=frame,
        classes=[0],
        conf=confidence,
        imgsz=image_size,
        verbose=False
    )[0]

    rows = []

    boxes = result.boxes.xyxy.cpu().numpy()

    for player_number, box in enumerate(
        boxes,
        start=1
    ):

        x1, y1, x2, y2 = map(
            float,
            box
        )

        foot_x = (
            x1 + x2
        ) / 2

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

        rows.append({
            "id": player_number,
            "team": team,
            "foot_x": round(foot_x, 1),
            "foot_y": round(foot_y, 1),
            "blue_ratio": blue_ratio,
            "white_ratio": white_ratio,
            "source": "YOLO"
        })

    return pd.DataFrame(
        rows,
        columns=[
            "id",
            "team",
            "foot_x",
            "foot_y",
            "blue_ratio",
            "white_ratio",
            "source"
        ]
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

    numeric_values = data[
        ["id", "foot_x", "foot_y"]
    ].to_numpy(dtype=float)

    if not np.isfinite(numeric_values).all():

        raise ValueError(
            "ID와 좌표는 유효한 숫자여야 합니다."
        )

    if (data["id"] % 1 != 0).any():

        raise ValueError(
            "선수 ID는 정수여야 합니다."
        )

    data["id"] = data["id"].astype(int)

    if data["id"].duplicated().any():

        raise ValueError(
            "선수 ID가 중복됐습니다."
        )

    valid_teams = [
        "GSW",
        "NYK",
        "EXCLUDE"
    ]

    if not data["team"].isin(valid_teams).all():

        raise ValueError(
            "팀은 GSW, NYK, EXCLUDE 중 하나여야 합니다."
        )

    return data


# ==================================================
# 8. 선수 수동 추가
# ==================================================

def add_manual_player(
    df,
    team,
    foot_x,
    foot_y
):

    data = df.copy()

    if data.empty:

        new_id = 1

    else:

        new_id = int(
            data["id"].max()
        ) + 1

    new_player = {
        "id": new_id,
        "team": team,
        "foot_x": float(foot_x),
        "foot_y": float(foot_y),
        "blue_ratio": 0.0,
        "white_ratio": 0.0,
        "source": "MANUAL"
    }

    new_row = pd.DataFrame(
        [new_player]
    )

    data = pd.concat(
        [data, new_row],
        ignore_index=True
    )

    return data, new_id


# ==================================================
# 9. B-HVI 점수 계산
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
                pixel_distance
                * meters_per_pixel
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

    # ==================================================
    # 공격 공간 점수
    # ==================================================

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

    # ==================================================
    # 공격 공간 개방도
    # ==================================================

    attack_df["openness"] = (
        100
        * attack_df["space_score"]
    )

    attack_df["pressure_percent"] = (
        100
        - attack_df["openness"]
    )

    # ==================================================
    # 수비 영향력
    # ==================================================

    defense_df = pair_df.groupby(
        "defender",
        as_index=False
    )["influence"].sum()

    defense_df = defense_df.rename(
        columns={
            "influence": "defensive_influence"
        }
    )

    # ==================================================
    # 오프볼 수비 영향력
    # ==================================================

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

    # ==================================================
    # 수비 점수 정규화
    # ==================================================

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
# 10. 공격 공간 해석
# ==================================================

def explain_openness(score):

    if score >= 70:

        return (
            "🟢 상대적으로 자유로운 공간입니다. "
            "주변 수비수의 위치 기반 영향력이 낮습니다."
        )

    elif score >= 45:

        return (
            "🟡 어느 정도 공간이 확보되어 있지만 "
            "수비수의 영향도 존재합니다."
        )

    else:

        return (
            "🔴 수비 압박이 큰 공간입니다. "
            "공격수가 상대적으로 자유롭지 못한 위치입니다."
        )


# ==================================================
# 11. 선수 및 공간 시각화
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
        int(
            zone_radius_m
            / meters_per_pixel
        )
    )

    radius_y = max(
        1,
        int(radius_px * 0.45)
    )

    # ==================================================
    # 공격 공간과 수비 영역
    # ==================================================

    for row_number, player in players.iterrows():

        team = player["team"]

        if team == "EXCLUDE":

            continue

        player_id = int(
            player["id"]
        )

        x = int(
            player["foot_x"]
        )

        y = int(
            player["foot_y"]
        )

        is_attacker = (
            team == attack_team
        )

        if (
            is_attacker
            and show_attack_space
            and player_id in openness_scores
        ):

            openness = openness_scores[
                player_id
            ]

            attack_radius = max(
                8,
                int(
                    radius_px
                    * (
                        0.35
                        + openness / 100
                    )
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
                (
                    radius_px,
                    radius_y
                ),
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

    # ==================================================
    # 선수 ID 및 점수
    # ==================================================

    for row_number, player in players.iterrows():

        team = player["team"]

        if team == "EXCLUDE":

            continue

        player_id = int(
            player["id"]
        )

        x = int(
            player["foot_x"]
        )

        y = int(
            player["foot_y"]
        )

        is_attacker = (
            team == attack_team
        )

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

        # ==================================================
        # 선수 ID
        # ==================================================

        if show_ids:

            label = (
                f"{prefix}{player_id}"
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

        # ==================================================
        # 점수 표시
        # ==================================================

        if show_scores:

            if is_attacker:

                score = openness_scores.get(
                    player_id
                )

                if score is None:

                    continue

                score_text = (
                    f"OPEN {score:.0f}"
                )

            else:

                score = defense_scores.get(
                    player_id
                )

                if score is None:

                    continue

                score_text = (
                    f"DEF {score:.0f}"
                )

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
# 12. 사이드바 설정
# ==================================================

with st.sidebar:

    st.header("🤖 AI 탐지 설정")

    model_choice = st.selectbox(
        "YOLO 모델",
        [
            "YOLO11s (권장)",
            "YOLO11n (빠른 모드)"
        ]
    )

    if model_choice == "YOLO11s (권장)":

        model_name = "yolo11s.pt"

    else:

        model_name = "yolo11n.pt"

    confidence = st.slider(
        "탐지 신뢰도",
        min_value=0.10,
        max_value=0.90,
        value=0.20,
        step=0.05
    )

    image_size = st.select_slider(
        "AI 입력 이미지 크기",
        options=[
            640,
            768,
            960
        ],
        value=960
    )

    st.caption(
        "960은 작은 선수 탐지에 도움이 될 수 있지만 "
        "분석 시간이 늘어날 수 있습니다."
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
        "자동 분류 결과는 반드시 확인하세요."
    )


# ==================================================
# 13. 영상 업로드
# ==================================================

uploaded_video = st.file_uploader(
    "🏀 NBA 경기 영상 업로드",
    type=[
        "mp4",
        "mov",
        "m4v"
    ]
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

    st.session_state.pop(
        "candidates",
        None
    )

    st.session_state.pop(
        "result",
        None
    )

    st.session_state["candidate_version"] = (
        st.session_state.get(
            "candidate_version",
            0
        ) + 1
    )


# ==================================================
# 14. 영상 정보
# ==================================================

try:

    duration, fps = get_video_duration(
        video_bytes,
        suffix
    )

except Exception as error:

    st.error(str(error))

    st.stop()


# ==================================================
# 15. 영상 재생
# ==================================================

st.subheader(
    "1. 경기 영상 재생"
)

st.video(
    video_bytes
)

st.caption(
    "영상을 재생하거나 일시정지하면서 "
    "분석할 장면을 확인하세요."
)


# ==================================================
# 16. 분석 시점 선택
# ==================================================

st.subheader(
    "2. 분석할 장면 선택"
)

maximum_time = max(
    0.0,
    duration - 1 / fps
)

if maximum_time <= 0:

    st.error(
        "분석 가능한 영상 길이가 없습니다."
    )

    st.stop()

analysis_seconds = st.slider(
    "⏩ 분석 시점 이동",
    min_value=0.0,
    max_value=float(maximum_time),
    value=min(
        3.0,
        float(maximum_time)
    ),
    step=0.1
)

st.caption(
    f"전체 영상: {duration:.1f}초 | "
    f"선택 시점: {analysis_seconds:.1f}초"
)


# ==================================================
# 17. 프레임 추출
# ==================================================

try:

    frame, duration, fps = extract_frame(
        video_bytes,
        analysis_seconds,
        suffix
    )

except Exception as error:

    st.error(str(error))

    st.stop()


frame_height, frame_width = frame.shape[:2]

st.image(
    cv2.cvtColor(
        frame,
        cv2.COLOR_BGR2RGB
    ),
    caption=(
        f"{analysis_seconds:.1f}초 분석 장면"
    ),
    use_container_width=True
)


# ==================================================
# 18. 장면 변경 확인
# ==================================================

frame_key = (
    video_key,
    round(analysis_seconds, 2)
)

if st.session_state.get("frame_key") != frame_key:

    st.session_state["frame_key"] = frame_key

    st.session_state.pop(
        "candidates",
        None
    )

    st.session_state.pop(
        "result",
        None
    )

    st.session_state["candidate_version"] = (
        st.session_state.get(
            "candidate_version",
            0
        ) + 1
    )


# ==================================================
# 19. YOLO 자동 탐지
# ==================================================

st.subheader(
    "3. AI 선수 자동 탐지"
)

if st.button(
    "🤖 YOLO 선수 자동 탐지",
    type="primary"
):

    try:

        with st.spinner(
            "AI가 선수 후보를 탐지하고 있습니다..."
        ):

            candidates = detect_players(
                frame,
                model_name,
                confidence,
                image_size,
                blue_threshold,
                white_threshold
            )

        st.session_state[
            "candidates"
        ] = candidates

        st.session_state.pop(
            "result",
            None
        )

        st.session_state["candidate_version"] = (
            st.session_state.get(
                "candidate_version",
                0
            ) + 1
        )

        st.success(
            f"{len(candidates)}명의 사람 후보를 탐지했습니다."
        )

    except Exception as error:

        st.error(
            f"YOLO 탐지 오류: {error}"
        )


# ==================================================
# 20. CSV 불러오기
# ==================================================

uploaded_csv = st.file_uploader(
    "또는 선수 좌표 CSV 불러오기",
    type=["csv"]
)

if uploaded_csv is not None:

    if st.button("CSV 불러오기"):

        try:

            csv_data = pd.read_csv(
                uploaded_csv
            )

            if (
                "id" not in csv_data.columns
                and "detection_id" in csv_data.columns
            ):

                csv_data = csv_data.rename(
                    columns={
                        "detection_id": "id"
                    }
                )

            csv_data = validate_players(
                csv_data
            )

            st.session_state[
                "candidates"
            ] = csv_data

            st.session_state.pop(
                "result",
                None
            )

            st.session_state["candidate_version"] = (
                st.session_state.get(
                    "candidate_version",
                    0
                ) + 1
            )

            st.success(
                "CSV를 불러왔습니다."
            )

        except Exception as error:

            st.error(str(error))


# ==================================================
# 21. 선수 데이터 확인
# ==================================================

if "candidates" not in st.session_state:

    st.info(
        "YOLO 선수 자동 탐지를 실행하면 "
        "선수 ID와 팀 분류 결과가 나타납니다."
    )

    st.stop()


st.subheader(
    "4. 선수 검증"
)

st.write(
    "AI가 탐지한 선수의 팀과 위치를 확인하세요. "
    "잘못된 값은 표에서 직접 수정할 수 있습니다."
)

candidate_version = st.session_state.get(
    "candidate_version",
    0
)

editor_key = (
    f"player_editor_{candidate_version}"
)

edited_players = st.data_editor(
    st.session_state["candidates"],
    num_rows="dynamic",
    hide_index=True,
    use_container_width=True,
    key=editor_key,
    column_config={
        "team": st.column_config.SelectboxColumn(
            "team",
            options=[
                "GSW",
                "NYK",
                "EXCLUDE"
            ],
            required=True
        )
    }
)


# ==================================================
# 22. 선수 데이터 검증
# ==================================================

try:

    edited_players = validate_players(
        edited_players
    )

except Exception as error:

    st.error(
        f"선수 데이터 오류: {error}"
    )

    st.stop()


# ==================================================
# 23. 선수 수동 추가 기능
# ==================================================

st.subheader(
    "5. 누락된 선수 수동 추가"
)

st.info(
    "AI가 놓친 선수가 있다면 직접 추가하세요. "
    "선수의 발 위치를 기준으로 X, Y 좌표를 입력합니다."
)

st.caption(
    f"현재 영상 크기: "
    f"가로 {frame_width}px × "
    f"세로 {frame_height}px"
)

st.caption(
    "X는 왼쪽에서 오른쪽으로 증가하고, "
    "Y는 위에서 아래로 증가합니다."
)

with st.form("manual_player_form"):

    manual_team = st.selectbox(
        "추가할 선수의 팀",
        ["GSW", "NYK"]
    )

    manual_x = st.number_input(
        "선수 발 위치 X",
        min_value=0,
        max_value=max(
            0,
            frame_width - 1
        ),
        value=int(frame_width / 2),
        step=1
    )

    manual_y = st.number_input(
        "선수 발 위치 Y",
        min_value=0,
        max_value=max(
            0,
            frame_height - 1
        ),
        value=int(frame_height / 2),
        step=1
    )

    add_button = st.form_submit_button(
        "➕ 선수 수동 추가",
        type="primary"
    )

if add_button:

    updated_players, new_id = add_manual_player(
        edited_players,
        manual_team,
        manual_x,
        manual_y
    )

    st.session_state[
        "candidates"
    ] = updated_players

    st.session_state.pop(
        "result",
        None
    )

    st.session_state["candidate_version"] = (
        st.session_state.get(
            "candidate_version",
            0
        ) + 1
    )

    st.success(
        f"선수 ID {new_id}번을 추가했습니다!"
    )

    st.rerun()


# ==================================================
# 24. 팀별 선수 수
# ==================================================

st.subheader(
    "6. 선수 인식 결과"
)

gsw_count = int(
    (edited_players["team"] == "GSW").sum()
)

nyk_count = int(
    (edited_players["team"] == "NYK").sum()
)

exclude_count = int(
    (edited_players["team"] == "EXCLUDE").sum()
)

manual_count = 0

if "source" in edited_players.columns:

    manual_count = int(
        (
            edited_players["source"] == "MANUAL"
        ).sum()
    )

col1, col2, col3, col4 = st.columns(4)

with col1:

    st.metric(
        "GSW",
        gsw_count
    )

with col2:

    st.metric(
        "NYK",
        nyk_count
    )

with col3:

    st.metric(
        "제외",
        exclude_count
    )

with col4:

    st.metric(
        "수동 추가",
        manual_count
    )

if gsw_count != 5 or nyk_count != 5:

    st.warning(
        "일반적인 5대5 경기에서는 "
        "양 팀 선수 5명씩 확인하는 것이 좋습니다. "
        "누락된 선수가 있다면 수동으로 추가하세요."
    )

else:

    st.success(
        "양 팀 선수 5명씩 지정되었습니다."
    )


# ==================================================
# 25. 선수 ID 미리보기
# ==================================================

st.subheader(
    "7. 선수 위치 확인"
)

preview_image = draw_analysis(
    frame=frame,
    players=edited_players,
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
    caption="선수 ID 및 위치 확인",
    use_container_width=True
)

st.caption(
    "A = 공격수 | D = 수비수 | "
    "ID는 실제 선수 등번호가 아닙니다."
)


# ==================================================
# 26. 온볼 공격수 선택
# ==================================================

attack_ids = edited_players.loc[
    edited_players["team"] == attack_team,
    "id"
].tolist()

if len(attack_ids) > 0:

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
# 27. 분석 입력 상태 확인
# ==================================================

analysis_signature = (
    edited_players.to_json(
        orient="records"
    ),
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

    st.session_state.pop(
        "result",
        None
    )


# ==================================================
# 28. B-HVI 분석 실행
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
                edited_players,
                attack_team,
                handler,
                meters_per_pixel,
                radius
            )

            st.session_state["result"] = (
                attack_result,
                defense_result,
                pair_result,
                edited_players.copy(),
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
# 29. 분석 결과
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
        "8. 공격 공간과 수비 압박 분석"
    )

    st.markdown(
        """
        ### 🎨 화면 해석

        🟢 초록색: 공격 공간 개방도

        🔴 빨간색: 수비수의 실험용 영향 영역

        OPEN: 공격 공간 개방도 점수

        DEF: 수비 영향력 점수

        점수는 실제 코트 면적의 비율이 아닌
        위치 기반 실험용 지표입니다.
        """
    )

    # ==================================================
    # 30. 최종 시각화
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
        caption="B-HVI AI 8.5 분석 결과",
        use_container_width=True
    )

    # ==================================================
    # 31. 공격 공간 그래프
    # ==================================================

    st.subheader(
        "9. 공격 공간 개방도"
    )

    openness_chart = attack_result.set_index(
        "attacker"
    )[
        [
            "openness",
            "pressure_percent"
        ]
    ]

    st.bar_chart(
        openness_chart
    )

    # ==================================================
    # 32. 선수별 쉬운 해석
    # ==================================================

    st.subheader(
        "10. 선수별 공간 해석"
    )

    for row_number, player in attack_result.iterrows():

        player_id = int(
            player["attacker"]
        )

        openness = float(
            player["openness"]
        )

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
            min(
                100,
                max(
                    0,
                    int(openness)
                )
            )
        )

        st.info(
            explain_openness(openness)
        )

    # ==================================================
    # 33. 수비 영향력 그래프
    # ==================================================

    st.subheader(
        "11. 수비수별 영향력"
    )

    defense_chart = defense_result.set_index(
        "defender"
    )[
        [
            "BHVI_defense",
            "BHVI_offball"
        ]
    ]

    st.bar_chart(
        defense_chart
    )

    st.dataframe(
        defense_result,
        hide_index=True,
        use_container_width=True
    )

    # ==================================================
    # 34. 공격 점수 데이터
    # ==================================================

    st.subheader(
        "12. 공격 공간 데이터"
    )

    st.dataframe(
        attack_result,
        hide_index=True,
        use_container_width=True
    )

    # ==================================================
    # 35. 선수 간 거리
    # ==================================================

    st.subheader(
        "13. 선수 간 거리 분석"
    )

    st.dataframe(
        pair_result,
        hide_index=True,
        use_container_width=True
    )

    # ==================================================
    # 36. 이미지 다운로드
    # ==================================================

    success, image_buffer = cv2.imencode(
        ".png",
        final_image
    )

    if success:

        st.download_button(
            label="📥 분석 이미지 다운로드",
            data=image_buffer.tobytes(),
            file_name="BHVI_8_5_result.png",
            mime="image/png"
        )

    # ==================================================
    # 37. CSV 다운로드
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
            "선수 좌표 CSV",
            used_players,
            "BHVI_players.csv"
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
# 38. 분석 원리 설명
# ==================================================

st.divider()

st.markdown(
    "### 📘 B-HVI AI 8.5 분석 원리"
)

st.markdown(
    """
    1. 선수 탐지

    YOLO11s를 기본 모델로 사용합니다.

    입력 이미지 크기와 탐지 신뢰도를 조절할 수 있습니다.

    2. 선수 수동 추가

    AI가 놓친 선수를 X, Y 좌표로 직접 추가할 수 있습니다.

    3. 팀 자동 분류

    선수 상체의 HSV 색상을 이용합니다.

    - 파란색: GSW
    - 흰색: NYK
    - 불확실한 경우: EXCLUDE

    4. 수비 영향력

    I(d) = r / (d + r)

    5. 공격 공간 점수

    space_score = 1 / (1 + pressure)

    6. 공격 공간 개방도

    openness = 100 × space_score

    7. 수비 압박도

    pressure_percent = 100 - openness

    8. 공간 시각화

    초록색은 공격 공간 개방도를,
    빨간색은 수비수의 실험용 영향 영역을 나타냅니다.

    실제 코트 면적이나 정확한 수비 가능 거리를
    측정한 것은 아닙니다.
    """
)

st.caption(
    "B-HVI AI 8.5 | "
    "Basketball Spatial & Defensive Influence Analysis"
)
