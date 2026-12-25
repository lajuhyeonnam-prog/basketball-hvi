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
    page_title="B-HVI AI 8.3",
    page_icon="🏀",
    layout="wide"
)

st.title("🏀 B-HVI AI 8.3 | 농구 공간·수비 영향력 분석")

st.caption(
    "YOLO 선수 탐지 · 유니폼 색상 자동 분류 · "
    "수비 영역 시각화 · B-HVI 점수 분석"
)

st.warning(
    "본 프로그램은 연구 및 세특용 실험 모델입니다. "
    "단일 영상 프레임의 픽셀 좌표를 사용하므로 "
    "실제 선수의 경기력이나 정확한 수비 가능 범위를 "
    "평가하지 않습니다."
)


# ==================================================
# 2. YOLO 모델
# ==================================================

@st.cache_resource(show_spinner=False)
def load_model():

    from ultralytics import YOLO

    model = YOLO("yolo11n.pt")

    return model


# ==================================================
# 3. 영상 프레임 추출
# ==================================================

def extract_frame(
    video_bytes,
    seconds,
    suffix=".mp4"
):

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
                "영상을 열 수 없습니다. "
                "MP4/H.264 형식을 확인하세요."
            )

        fps = cap.get(cv2.CAP_PROP_FPS)

        frame_count = cap.get(
            cv2.CAP_PROP_FRAME_COUNT
        )

        duration = (
            frame_count / fps
            if fps > 0
            else 0.0
        )

        if duration > 0 and seconds >= duration:

            raise ValueError(
                f"선택한 시점 {seconds:.1f}초가 "
                f"영상 길이 {duration:.1f}초를 벗어났습니다."
            )

        cap.set(
            cv2.CAP_PROP_POS_MSEC,
            max(0.0, seconds) * 1000
        )

        success, frame = cap.read()

        if not success:

            raise ValueError(
                "선택한 시점에서 프레임을 읽지 못했습니다."
            )

        return frame, duration

    finally:

        if cap is not None:

            cap.release()

        Path(video_path).unlink(
            missing_ok=True
        )


# ==================================================
# 4. 유니폼 색상 자동 분석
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

    # 선수 상체 중심 영역만 분석
    # 머리, 다리, 바닥의 영향을 줄이기 위한 설정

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

    # HSV 색상 채널

    hue = hsv[:, :, 0]

    saturation = hsv[:, :, 1]

    value = hsv[:, :, 2]

    # 파란색 유니폼 탐지
    # OpenCV Hue 범위: 0~179

    blue_mask = (
        (hue >= 90)
        & (hue <= 135)
        & (saturation >= 65)
        & (value >= 35)
    )

    # 흰색 유니폼 탐지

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

    # 파란색 = GSW
    # 흰색 = NYK
    # 불확실한 경우 자동 제외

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
# 5. YOLO 선수 자동 탐지
# ==================================================

def detect_players(
    frame,
    confidence,
    blue_threshold,
    white_threshold
):

    model = load_model()

    result = model.predict(
        source=frame,
        classes=[0],
        conf=confidence,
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
            "x1": round(x1, 1),
            "y1": round(y1, 1),
            "x2": round(x2, 1),
            "y2": round(y2, 1),
            "blue_ratio": blue_ratio,
            "white_ratio": white_ratio
        })

    columns = [
        "id",
        "team",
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
# 6. 선수 데이터 검증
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

    numeric_columns = [
        "id",
        "foot_x",
        "foot_y"
    ]

    for column in numeric_columns:

        data[column] = pd.to_numeric(
            data[column],
            errors="raise"
        )

    if data[required].isna().any().any():

        raise ValueError(
            "선수 ID, 팀, 좌표에 빈칸이 있습니다."
        )

    numeric_values = data[
        numeric_columns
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
# 7. B-HVI 점수 계산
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
            "공격팀 선수를 한 명 이상 지정하세요."
        )

    if defenders.empty:

        raise ValueError(
            "수비팀 선수를 한 명 이상 지정하세요."
        )

    if handler not in attackers["id"].values:

        raise ValueError(
            "온볼 공격수는 공격팀 선수여야 합니다."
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
    # 점수 정규화
    # ==================================================

    score_columns = [
        (
            "defensive_influence",
            "BHVI_defense"
        ),
        (
            "offball_influence",
            "BHVI_offball"
        )
    ]

    for raw_column, score_column in score_columns:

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
# 8. 선수 ID 및 수비 영역 시각화
# ==================================================

def draw_players(
    frame,
    df,
    attack_team,
    show_ids=True,
    show_zones=True,
    zone_radius_m=1.05,
    meters_per_pixel=0.02,
    zone_opacity=0.35,
    zone_scale=1.0,
    attack_df=None,
    defense_df=None,
    show_scores=False
):

    image = frame.copy()

    overlay = image.copy()

    image_height, image_width = image.shape[:2]

    # ==================================================
    # 수비 영역 크기 계산
    # ==================================================

    radius_px = int(
        zone_radius_m
        / meters_per_pixel
        * zone_scale
    )

    radius_px = max(
        1,
        radius_px
    )

    # 원근감을 간이 표현하는 타원 비율
    # 실제 호모그래피 보정은 아님

    radius_x = radius_px

    radius_y = max(
        1,
        int(radius_px * 0.45)
    )

    # ==================================================
    # 공격·수비 점수 매핑
    # ==================================================

    attack_scores = {}

    defense_scores = {}

    offball_scores = {}

    if attack_df is not None:

        attack_scores = dict(
            zip(
                attack_df["attacker"],
                attack_df["BHVI_attack"]
            )
        )

    if defense_df is not None:

        defense_scores = dict(
            zip(
                defense_df["defender"],
                defense_df["BHVI_defense"]
            )
        )

        offball_scores = dict(
            zip(
                defense_df["defender"],
                defense_df["BHVI_offball"]
            )
        )

    # ==================================================
    # 1차: 수비 영역 그리기
    # ==================================================

    if show_zones:

        for row_number, player in df.iterrows():

            team = player["team"]

            if team == "EXCLUDE":

                continue

            if team == attack_team:

                continue

            x = int(player["foot_x"])

            y = int(player["foot_y"])

            # 반투명 붉은색 수비 영역

            cv2.ellipse(
                overlay,
                (x, y),
                (radius_x, radius_y),
                0,
                0,
                360,
                (60, 100, 255),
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
    # 2차: 선수 ID 및 점수 표시
    # ==================================================

    for row_number, player in df.iterrows():

        player_id = int(
            player["id"]
        )

        team = player["team"]

        if team == "EXCLUDE":

            continue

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

            color = (255, 0, 0)

            prefix = "A"

        else:

            color = (255, 255, 255)

            prefix = "D"

        # ==================================================
        # 선수 발 위치 표시
        # ==================================================

        cv2.circle(
            image,
            (x, y),
            6,
            color,
            -1
        )

        cv2.circle(
            image,
            (x, y),
            7,
            (0, 0, 0),
            1
        )

        # ==================================================
        # 선수 ID 표시
        # ==================================================

        if show_ids:

            label = (
                f"{prefix}{player_id}"
            )

            font = cv2.FONT_HERSHEY_SIMPLEX

            font_scale = 0.55

            thickness = 2

            text_size, baseline = cv2.getTextSize(
                label,
                font,
                font_scale,
                thickness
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

            # 검은색 테두리

            cv2.putText(
                image,
                label,
                (text_x, text_y),
                font,
                font_scale,
                (0, 0, 0),
                4,
                cv2.LINE_AA
            )

            # 실제 ID 글자

            cv2.putText(
                image,
                label,
                (text_x, text_y),
                font,
                font_scale,
                color,
                thickness,
                cv2.LINE_AA
            )

        # ==================================================
        # B-HVI 점수 표시
        # ==================================================

        if show_scores:

            if is_attacker:

                score = attack_scores.get(
                    player_id,
                    0.0
                )

                score_text = (
                    f"ATK {score:.1f}"
                )

            else:

                defense_score = defense_scores.get(
                    player_id,
                    0.0
                )

                offball_score = offball_scores.get(
                    player_id,
                    0.0
                )

                score_text = (
                    f"DEF {defense_score:.1f} "
                    f"OFF {offball_score:.1f}"
                )

            font = cv2.FONT_HERSHEY_SIMPLEX

            score_size, baseline = cv2.getTextSize(
                score_text,
                font,
                0.42,
                1
            )

            score_width = score_size[0]

            score_height = score_size[1]

            score_x = max(
                2,
                min(
                    x + 8,
                    image_width - score_width - 3
                )
            )

            score_y = max(
                score_height + 5,
                min(
                    y + 22,
                    image_height - 5
                )
            )

            cv2.rectangle(
                image,
                (
                    score_x - 3,
                    score_y - score_height - 4
                ),
                (
                    score_x + score_width + 3,
                    score_y + 4
                ),
                (20, 20, 20),
                -1
            )

            cv2.putText(
                image,
                score_text,
                (score_x, score_y),
                font,
                0.42,
                (255, 255, 255),
                1,
                cv2.LINE_AA
            )

    return image


# ==================================================
# 9. 사이드바 설정
# ==================================================

with st.sidebar:

    st.header("⚙️ 분석 설정")

    analysis_seconds = st.number_input(
        "분석 시점(초)",
        min_value=0.0,
        value=3.0,
        step=0.5
    )

    confidence = st.slider(
        "YOLO 탐지 신뢰도",
        min_value=0.1,
        max_value=0.9,
        value=0.3,
        step=0.05
    )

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
        "영향력 함수 상수 r (m)",
        min_value=0.1,
        value=1.05,
        step=0.05
    )

    st.divider()

    # ==================================================
    # 10. 수비 영역 설정
    # ==================================================

    st.header("🔴 수비 영역 시각화")

    show_zones = st.toggle(
        "수비 영역 표시 ON/OFF",
        value=True
    )

    show_ids = st.toggle(
        "선수 ID 표시 ON/OFF",
        value=True
    )

    zone_radius_m = st.slider(
        "수비 영역 반경 (실험용 m)",
        min_value=0.3,
        max_value=3.0,
        value=1.05,
        step=0.05
    )

    zone_scale = st.slider(
        "화면 표시 크기 배율",
        min_value=0.5,
        max_value=2.0,
        value=1.0,
        step=0.1
    )

    zone_opacity = st.slider(
        "수비 영역 투명도",
        min_value=0.1,
        max_value=0.8,
        value=0.35,
        step=0.05
    )

    st.info(
        "수비 영역은 선수 발 위치를 중심으로 "
        "반투명 타원으로 표시됩니다.\n\n"
        "실제 수비 가능 거리나 정확한 "
        "호모그래피 보정 영역은 아닙니다."
    )

    st.divider()

    # ==================================================
    # 11. 유니폼 색상 자동 분류 설정
    # ==================================================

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

    st.info(
        "파란색 유니폼 → GSW\n\n"
        "흰색 유니폼 → NYK\n\n"
        "색상이 불확실하면 EXCLUDE로 분류합니다."
    )

    st.caption(
        "이 자동 분류는 현재 GSW-NYK 경기의 "
        "유니폼 색상을 가정합니다. "
        "다른 경기에서는 설정을 수정해야 합니다."
    )


# ==================================================
# 12. 영상 업로드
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
        "NBA 경기 영상을 업로드하세요."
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
# 13. 프레임 추출
# ==================================================

try:

    suffix = Path(
        uploaded_video.name
    ).suffix.lower()

    frame, duration = extract_frame(
        video_bytes,
        analysis_seconds,
        suffix
    )

except Exception as error:

    st.error(str(error))

    st.stop()


st.caption(
    f"영상 길이: {duration:.1f}초 | "
    f"분석 시점: {analysis_seconds:.1f}초"
)


# ==================================================
# 14. 프레임 변경 확인
# ==================================================

frame_key = (
    video_key,
    analysis_seconds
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
# 15. YOLO 자동 탐지 버튼
# ==================================================

if st.button(
    "🤖 YOLO 선수 자동 탐지 + 팀 색상 분류",
    type="primary"
):

    try:

        with st.spinner(
            "선수 탐지 및 유니폼 색상 분석 중..."
        ):

            candidates = detect_players(
                frame,
                confidence,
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
            f"탐지 오류: {error}"
        )


# ==================================================
# 16. CSV 불러오기
# ==================================================

uploaded_csv = st.file_uploader(
    "📂 선수 좌표 CSV 불러오기",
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

            st.error(
                f"CSV 오류: {error}"
            )


# ==================================================
# 17. 선수 데이터가 없을 때
# ==================================================

if "candidates" not in st.session_state:

    st.image(
        cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2RGB
        ),
        caption="분석 장면",
        use_container_width=True
    )

    st.info(
        "YOLO 자동 탐지를 실행하면 "
        "선수 ID와 팀 분류 결과가 나타납니다."
    )

    st.stop()


# ==================================================
# 18. 선수 검증
# ==================================================

st.subheader(
    "1. 선수 ID 및 팀 검증"
)

st.write(
    "파란색은 GSW, 흰색은 NYK로 자동 분류합니다. "
    "잘못 분류된 선수는 표에서 직접 수정하세요."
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
# 19. 검증된 선수 데이터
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
# 20. 선수 ID 미리보기
# ==================================================

st.subheader(
    "2. 선수 ID 및 수비 영역 미리보기"
)

preview_image = draw_players(
    frame=frame,
    df=edited_players,
    attack_team=attack_team,
    show_ids=show_ids,
    show_zones=show_zones,
    zone_radius_m=zone_radius_m,
    meters_per_pixel=meters_per_pixel,
    zone_opacity=zone_opacity,
    zone_scale=zone_scale
)

st.image(
    cv2.cvtColor(
        preview_image,
        cv2.COLOR_BGR2RGB
    ),
    caption="선수 ID 및 수비 영역",
    use_container_width=True
)

st.caption(
    "A = 공격수 | D = 수비수 | "
    "붉은 타원 = 실험용 수비 영향 영역"
)


# ==================================================
# 21. 팀별 선수 수 확인
# ==================================================

gsw_count = int(
    (edited_players["team"] == "GSW").sum()
)

nyk_count = int(
    (edited_players["team"] == "NYK").sum()
)

exclude_count = int(
    (edited_players["team"] == "EXCLUDE").sum()
)

col1, col2, col3 = st.columns(3)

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
        "EXCLUDE",
        exclude_count
    )

if gsw_count != 5 or nyk_count != 5:

    st.warning(
        "일반적인 5대5 경기에서는 "
        "각 팀 선수 5명씩 지정하는 것이 좋습니다. "
        "누락된 선수나 잘못 분류된 선수가 있는지 "
        "확인하세요."
    )


# ==================================================
# 22. 온볼 공격수 선택
# ==================================================

st.subheader(
    "3. 온볼 공격수 선택"
)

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
# 23. B-HVI 점수 계산
# ==================================================

if st.button(
    "📊 B-HVI 점수 계산",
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
                handler,
                meters_per_pixel,
                radius
            )

            st.success(
                "B-HVI 분석이 완료되었습니다!"
            )

        except Exception as error:

            st.error(
                f"분석 오류: {error}"
            )


# ==================================================
# 24. 분석 결과
# ==================================================

if "result" in st.session_state:

    (
        attack_result,
        defense_result,
        pair_result,
        used_players,
        source_frame,
        used_attack_team,
        used_handler,
        used_meters_per_pixel,
        used_radius
    ) = st.session_state["result"]

    st.divider()

    st.subheader(
        "4. B-HVI 분석 결과"
    )

    left_column, right_column = st.columns(2)

    # ==================================================
    # 공격 공간 점수
    # ==================================================

    with left_column:

        st.markdown(
            "### 🏀 공격 공간 점수"
        )

        attack_chart = attack_result.set_index(
            "attacker"
        )["BHVI_attack"]

        st.bar_chart(
            attack_chart
        )

        st.dataframe(
            attack_result,
            hide_index=True,
            use_container_width=True
        )

    # ==================================================
    # 수비 영향력 점수
    # ==================================================

    with right_column:

        st.markdown(
            "### 🛡️ 수비 영향력 점수"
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
    # 25. 최종 경기 화면 시각화
    # ==================================================

    st.subheader(
        "5. 최종 경기 화면 시각화"
    )

    show_final_scores = st.toggle(
        "B-HVI 점수 화면 표시",
        value=True
    )

    final_image = draw_players(
        frame=source_frame,
        df=used_players,
        attack_team=used_attack_team,
        show_ids=show_ids,
        show_zones=show_zones,
        zone_radius_m=zone_radius_m,
        meters_per_pixel=used_meters_per_pixel,
        zone_opacity=zone_opacity,
        zone_scale=zone_scale,
        attack_df=attack_result,
        defense_df=defense_result,
        show_scores=show_final_scores
    )

    final_rgb = cv2.cvtColor(
        final_image,
        cv2.COLOR_BGR2RGB
    )

    st.image(
        final_rgb,
        caption="B-HVI AI 8.3 분석 결과",
        use_container_width=True
    )

    # ==================================================
    # 26. 분석 이미지 다운로드
    # ==================================================

    success, image_buffer = cv2.imencode(
        ".png",
        final_image
    )

    if success:

        st.download_button(
            label="📥 분석 이미지 PNG 다운로드",
            data=image_buffer.tobytes(),
            file_name="BHVI_8_3_result.png",
            mime="image/png"
        )

    # ==================================================
    # 27. CSV 다운로드
    # ==================================================

    st.subheader(
        "6. 분석 데이터 다운로드"
    )

    download_tables = [
        (
            "공격 점수 CSV",
            attack_result,
            "BHVI_attack.csv"
        ),
        (
            "수비 점수 CSV",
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
# 28. 프로그램 설명
# ==================================================

st.divider()

st.markdown(
    "### 📘 B-HVI AI 8.3 분석 원리"
)

st.markdown(
    """
    1. 선수 탐지

    YOLO11 모델을 사용해 영상 속 사람 후보를 탐지합니다.

    2. 팀 자동 분류

    선수 상체의 HSV 색상 비율을 이용합니다.

    - 파란색: GSW
    - 흰색: NYK
    - 불확실한 경우: EXCLUDE

    자동 분류 결과는 수동으로 수정할 수 있습니다.

    3. 수비 영향력

    선수 간 거리의 간이 환산값을 이용합니다.

    I(d) = r / (d + r)

    4. 공격 공간 점수

    수비수들의 영향력이 작을수록 공격 공간 점수가 높아집니다.

    5. 오프볼 수비 영향력

    공을 가진 공격수를 제외한 공격수들에게 미치는
    수비 영향력을 계산합니다.

    6. 수비 영역 시각화

    수비수의 발 위치를 중심으로 반투명 타원을 표시합니다.

    이 타원은 실제 수비 가능 영역의 정확한 측정값이 아닌
    실험용 시각화입니다.
    """
)

st.caption(
    "B-HVI AI 8.3 | "
    "Basketball Spatial & Defensive Influence Analysis"
)
