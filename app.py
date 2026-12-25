import tempfile
import hashlib
import re
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import streamlit as st


# ==================================================
# 1. 웹앱 설정
# ==================================================

st.set_page_config(
    page_title="B-HVI AI 8.8",
    page_icon="🏀",
    layout="wide",
    initial_sidebar_state="collapsed"
)

st.title("🏀 B-HVI AI 8.8")

st.caption(
    "NBA 팀 자동 인식 · 유니폼 색상 분석 · "
    "선수 후보 검증 · 공격·수비 공간 분석"
)

st.info(
    "단일 프레임의 선수 위치를 바탕으로 계산하는 "
    "실험용 공간 분석 모델입니다. "
    "실제 코트 면적이나 경기력을 직접 측정하지 않습니다."
)


# ==================================================
# 2. NBA 팀 약어
# ==================================================

NBA_TEAMS = {
    "ATL": "Atlanta Hawks",
    "BOS": "Boston Celtics",
    "BKN": "Brooklyn Nets",
    "CHA": "Charlotte Hornets",
    "CHI": "Chicago Bulls",
    "CLE": "Cleveland Cavaliers",
    "DAL": "Dallas Mavericks",
    "DEN": "Denver Nuggets",
    "DET": "Detroit Pistons",
    "GSW": "Golden State Warriors",
    "HOU": "Houston Rockets",
    "IND": "Indiana Pacers",
    "LAC": "Los Angeles Clippers",
    "LAL": "Los Angeles Lakers",
    "MEM": "Memphis Grizzlies",
    "MIA": "Miami Heat",
    "MIL": "Milwaukee Bucks",
    "MIN": "Minnesota Timberwolves",
    "NOP": "New Orleans Pelicans",
    "NYK": "New York Knicks",
    "OKC": "Oklahoma City Thunder",
    "ORL": "Orlando Magic",
    "PHI": "Philadelphia 76ers",
    "PHX": "Phoenix Suns",
    "POR": "Portland Trail Blazers",
    "SAC": "Sacramento Kings",
    "SAS": "San Antonio Spurs",
    "TOR": "Toronto Raptors",
    "UTA": "Utah Jazz",
    "WAS": "Washington Wizards"
}


# ==================================================
# 3. YOLO 모델
# ==================================================

@st.cache_resource(show_spinner=False)
def load_model(model_name):

    from ultralytics import YOLO

    return YOLO(model_name)


# ==================================================
# 4. 영상 정보
# ==================================================

@st.cache_data(show_spinner=False)
def get_video_info(video_bytes, suffix):

    with tempfile.NamedTemporaryFile(
        suffix=suffix,
        delete=False
    ) as temp_file:

        temp_file.write(video_bytes)
        path = temp_file.name

    cap = None

    try:

        cap = cv2.VideoCapture(path)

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

        Path(path).unlink(missing_ok=True)


# ==================================================
# 5. 프레임 추출
# ==================================================

@st.cache_data(show_spinner=False)
def extract_frame(video_bytes, seconds, suffix):

    with tempfile.NamedTemporaryFile(
        suffix=suffix,
        delete=False
    ) as temp_file:

        temp_file.write(video_bytes)
        path = temp_file.name

    cap = None

    try:

        cap = cv2.VideoCapture(path)

        if not cap.isOpened():
            raise ValueError("영상을 열 수 없습니다.")

        cap.set(
            cv2.CAP_PROP_POS_MSEC,
            seconds * 1000
        )

        success, frame = cap.read()

        if not success:
            raise ValueError("프레임 추출 실패")

        return frame

    finally:

        if cap is not None:
            cap.release()

        Path(path).unlink(missing_ok=True)


# ==================================================
# 6. 중계 화면 OCR
# ==================================================

def recognize_team_names(frame):

    try:

        import pytesseract

        height, width = frame.shape[:2]

        # 중계 점수판이 자주 나타나는 하단 영역
        # 실제 방송사마다 위치가 다를 수 있음

        scoreboard = frame[
            int(height * 0.55):height,
            0:width
        ]

        gray = cv2.cvtColor(
            scoreboard,
            cv2.COLOR_BGR2GRAY
        )

        gray = cv2.resize(
            gray,
            None,
            fx=2,
            fy=2,
            interpolation=cv2.INTER_CUBIC
        )

        gray = cv2.GaussianBlur(
            gray,
            (3, 3),
            0
        )

        # 밝은 글씨와 어두운 글씨 모두 시도

        variants = [
            gray,
            cv2.bitwise_not(gray)
        ]

        texts = []

        for image in variants:

            text = pytesseract.image_to_string(
                image,
                config=(
                    "--psm 11 "
                    "-c tessedit_char_whitelist="
                    "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"
                )
            )

            texts.append(text.upper())

        detected = []

        for text in texts:

            tokens = re.findall(
                r"[A-Z]{2,4}",
                text
            )

            for token in tokens:

                if (
                    token in NBA_TEAMS
                    and token not in detected
                ):

                    detected.append(token)

        if len(detected) >= 2:

            return detected[:2], "OCR"

        return [], "NOT_FOUND"

    except Exception:

        return [], "OCR_UNAVAILABLE"


# ==================================================
# 7. 유니폼 대표 색상 추출
# ==================================================

def extract_uniform_color(
    frame,
    x1,
    y1,
    x2,
    y2
):

    height, width = frame.shape[:2]

    bw = x2 - x1
    bh = y2 - y1

    # 상체 중앙 영역

    cx1 = int(x1 + bw * 0.25)
    cx2 = int(x1 + bw * 0.75)

    cy1 = int(y1 + bh * 0.20)
    cy2 = int(y1 + bh * 0.52)

    cx1 = max(0, min(cx1, width))
    cx2 = max(0, min(cx2, width))

    cy1 = max(0, min(cy1, height))
    cy2 = max(0, min(cy2, height))

    if cx2 <= cx1 or cy2 <= cy1:

        return None

    crop = frame[
        cy1:cy2,
        cx1:cx2
    ]

    if crop.size == 0:

        return None

    # BGR에서 LAB 색상 공간으로 변환
    # 조명 차이의 영향을 완전히 제거하지는 못함

    lab = cv2.cvtColor(
        crop,
        cv2.COLOR_BGR2LAB
    )

    pixels = lab.reshape(
        -1,
        3
    ).astype(np.float32)

    if len(pixels) == 0:

        return None

    # 중앙값을 사용해 일부 피부색과 배경 영향 감소

    median_color = np.median(
        pixels,
        axis=0
    )

    return median_color


# ==================================================
# 8. YOLO 사람 후보 탐지
# ==================================================

def detect_candidates(
    frame,
    model_name,
    confidence,
    image_size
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

    for box, score in zip(boxes, scores):

        x1, y1, x2, y2 = map(float, box)

        bw = x2 - x1
        bh = y2 - y1

        if bw < 6 or bh < 12:
            continue

        if bw / bh > 2.0:
            continue

        color = extract_uniform_color(
            frame,
            x1,
            y1,
            x2,
            y2
        )

        if color is None:

            lab_l = np.nan
            lab_a = np.nan
            lab_b = np.nan

        else:

            lab_l = float(color[0])
            lab_a = float(color[1])
            lab_b = float(color[2])

        detections.append({
            "team": "EXCLUDE",
            "confidence": round(float(score), 3),
            "status": "REVIEW",
            "foot_x": round((x1 + x2) / 2, 1),
            "foot_y": round(y2, 1),
            "x1": round(x1, 1),
            "y1": round(y1, 1),
            "x2": round(x2, 1),
            "y2": round(y2, 1),
            "lab_l": lab_l,
            "lab_a": lab_a,
            "lab_b": lab_b
        })

    detections.sort(
        key=lambda item: item["confidence"],
        reverse=True
    )

    for number, detection in enumerate(
        detections,
        start=1
    ):

        detection["id"] = number

    columns = [
        "id",
        "team",
        "confidence",
        "status",
        "foot_x",
        "foot_y",
        "x1",
        "y1",
        "x2",
        "y2",
        "lab_l",
        "lab_a",
        "lab_b"
    ]

    return pd.DataFrame(
        detections,
        columns=columns
    )


# ==================================================
# 9. 대표 선수 기반 팀 자동 분류
# ==================================================

def classify_teams_by_examples(
    df,
    team1,
    team2,
    example1,
    example2,
    auto_confidence,
    color_threshold
):

    data = df.copy()

    row1 = data[
        data["id"] == example1
    ]

    row2 = data[
        data["id"] == example2
    ]

    if row1.empty or row2.empty:

        raise ValueError(
            "대표 선수 ID를 찾을 수 없습니다."
        )

    if example1 == example2:

        raise ValueError(
            "서로 다른 대표 선수를 선택하세요."
        )

    color_columns = [
        "lab_l",
        "lab_a",
        "lab_b"
    ]

    color1 = row1.iloc[0][
        color_columns
    ].to_numpy(dtype=float)

    color2 = row2.iloc[0][
        color_columns
    ].to_numpy(dtype=float)

    if (
        not np.isfinite(color1).all()
        or not np.isfinite(color2).all()
    ):

        raise ValueError(
            "대표 선수의 유니폼 색상을 분석할 수 없습니다."
        )

    separation = float(
        np.linalg.norm(color1 - color2)
    )

    if separation < 12:

        raise ValueError(
            "두 대표 선수의 색상이 너무 비슷합니다. "
            "다른 대표 선수를 선택하거나 "
            "팀을 수동으로 지정하세요."
        )

    # 기존 분류를 초기화한 뒤 새 기준 적용

    data["team"] = "EXCLUDE"
    data["status"] = "REVIEW"

    for row_index, player in data.iterrows():

        pid = int(player["id"])

        color = player[
            color_columns
        ].to_numpy(dtype=float)

        if not np.isfinite(color).all():

            continue

        distance1 = float(
            np.linalg.norm(color - color1)
        )

        distance2 = float(
            np.linalg.norm(color - color2)
        )

        confidence = float(
            player["confidence"]
        )

        if pid == example1:

            data.at[row_index, "team"] = team1
            data.at[row_index, "status"] = "REFERENCE"

        elif pid == example2:

            data.at[row_index, "team"] = team2
            data.at[row_index, "status"] = "REFERENCE"

        elif confidence < auto_confidence:

            continue

        elif min(distance1, distance2) > color_threshold:

            continue

        elif abs(distance1 - distance2) < 10:

            continue

        elif distance1 < distance2:

            data.at[row_index, "team"] = team1
            data.at[row_index, "status"] = "AUTO"

        else:

            data.at[row_index, "team"] = team2
            data.at[row_index, "status"] = "AUTO"

    return data


# ==================================================
# 10. 선수 데이터 검증
# ==================================================

def validate_players(df, team1, team2):

    required = [
        "id",
        "team",
        "foot_x",
        "foot_y"
    ]

    for column in required:

        if column not in df.columns:

            raise ValueError(
                f"필수 열 누락: {column}"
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
            "좌표가 올바르지 않습니다."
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

    if not data["team"].isin(
        [team1, team2, "EXCLUDE"]
    ).all():

        raise ValueError(
            "팀 지정이 올바르지 않습니다."
        )

    return data


# ==================================================
# 11. 후보 팀 변경
# ==================================================

def update_candidate_team(
    df,
    candidate_id,
    team
):

    data = df.copy()

    mask = data["id"] == candidate_id

    if not mask.any():

        raise ValueError(
            "후보 ID가 없습니다."
        )

    data.loc[mask, "team"] = team

    data.loc[mask, "status"] = (
        "MANUAL"
        if team != "EXCLUDE"
        else "REVIEW"
    )

    return data


# ==================================================
# 12. B-HVI 계산
# ==================================================

def analyze(
    df,
    attack_team,
    team1,
    team2,
    handler,
    meters_per_pixel,
    radius
):

    valid = df[
        df["team"].isin([team1, team2])
    ].copy()

    attackers = valid[
        valid["team"] == attack_team
    ]

    defenders = valid[
        valid["team"] != attack_team
    ]

    if attackers.empty or defenders.empty:

        raise ValueError(
            "공격수와 수비수가 각각 필요합니다."
        )

    if handler not in attackers["id"].values:

        raise ValueError(
            "온볼 공격수 ID가 올바르지 않습니다."
        )

    pairs = []

    for attacker_index, attacker in attackers.iterrows():

        for defender_index, defender in defenders.iterrows():

            distance = float(
                np.hypot(
                    attacker["foot_x"] - defender["foot_x"],
                    attacker["foot_y"] - defender["foot_y"]
                ) * meters_per_pixel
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

    attack_df = pair_df.groupby(
        "attacker",
        as_index=False
    )["influence"].sum()

    attack_df = attack_df.rename(
        columns={"influence": "pressure"}
    )

    attack_df["space_score"] = (
        1 / (1 + attack_df["pressure"])
    )

    attack_df["BHVI_attack"] = (
        100
        * attack_df["space_score"]
        / attack_df["space_score"].max()
    )

    attack_df["openness"] = (
        100 * attack_df["space_score"]
    )

    attack_df["pressure_percent"] = (
        100 - attack_df["openness"]
    )

    defense_df = pair_df.groupby(
        "defender",
        as_index=False
    )["influence"].sum()

    defense_df = defense_df.rename(
        columns={
            "influence": "defensive_influence"
        }
    )

    offball = pair_df[
        pair_df["attacker"] != handler
    ].groupby(
        "defender"
    )["influence"].sum()

    defense_df["offball_influence"] = (
        defense_df["defender"]
        .map(offball)
        .fillna(0)
    )

    for raw_column, score_column in [
        ("defensive_influence", "BHVI_defense"),
        ("offball_influence", "BHVI_offball")
    ]:

        maximum = defense_df[raw_column].max()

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
# 13. 화면 텍스트 표시
# ==================================================

def draw_label(
    image,
    text,
    x,
    y,
    color,
    font_scale=0.55
):

    height, width = image.shape[:2]

    font = cv2.FONT_HERSHEY_SIMPLEX

    text_size, baseline = cv2.getTextSize(
        text,
        font,
        font_scale,
        2
    )

    tw = text_size[0]
    th = text_size[1]

    tx = max(
        2,
        min(x + 7, max(2, width - tw - 2))
    )

    ty = max(
        th + 3,
        min(y - 8, height - 3)
    )

    cv2.putText(
        image,
        text,
        (tx, ty),
        font,
        font_scale,
        (0, 0, 0),
        4,
        cv2.LINE_AA
    )

    cv2.putText(
        image,
        text,
        (tx, ty),
        font,
        font_scale,
        color,
        2,
        cv2.LINE_AA
    )


# ==================================================
# 14. 후보 ID 표시
# ==================================================

def draw_candidates(
    frame,
    candidates,
    team1,
    team2
):

    image = frame.copy()

    for row_index, player in candidates.iterrows():

        pid = int(player["id"])

        team = player["team"]

        x = int(player["foot_x"])
        y = int(player["foot_y"])

        if team == team1:

            color = (255, 120, 0)
            label = f"T1-{pid}"

        elif team == team2:

            color = (255, 255, 255)
            label = f"T2-{pid}"

        else:

            color = (0, 220, 255)
            label = f"C{pid}"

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

        cv2.circle(
            image,
            (x, y),
            6,
            color,
            -1
        )

        draw_label(
            image,
            label,
            x,
            y,
            color
        )

    return image


# ==================================================
# 15. 공격·수비 공간 시각화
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

    # 공간 영역 표시

    for row_index, player in players.iterrows():

        team = player["team"]

        if team == "EXCLUDE":
            continue

        pid = int(player["id"])

        x = int(player["foot_x"])
        y = int(player["foot_y"])

        is_attack = team == attack_team

        if (
            is_attack
            and show_attack_space
            and pid in openness_scores
        ):

            openness = openness_scores[pid]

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
            not is_attack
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

    for row_index, player in players.iterrows():

        team = player["team"]

        if team == "EXCLUDE":
            continue

        pid = int(player["id"])

        x = int(player["foot_x"])
        y = int(player["foot_y"])

        is_attack = team == attack_team

        if is_attack:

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

            draw_label(
                image,
                f"{prefix}{pid}",
                x,
                y,
                color
            )

        if show_scores:

            if is_attack:

                score = openness_scores.get(pid)

                if score is None:
                    continue

                text = f"OPEN {score:.0f}"

            else:

                score = defense_scores.get(pid)

                if score is None:
                    continue

                text = f"DEF {score:.0f}"

            font = cv2.FONT_HERSHEY_SIMPLEX

            text_size, baseline = cv2.getTextSize(
                text,
                font,
                0.42,
                1
            )

            tw = text_size[0]
            th = text_size[1]

            height, width = image.shape[:2]

            tx = max(
                2,
                min(x + 8, max(2, width - tw - 3))
            )

            ty = max(
                th + 5,
                min(y + 22, height - 5)
            )

            cv2.rectangle(
                image,
                (tx - 3, ty - th - 4),
                (tx + tw + 3, ty + 4),
                (20, 20, 20),
                -1
            )

            cv2.putText(
                image,
                text,
                (tx, ty),
                font,
                0.42,
                (255, 255, 255),
                1,
                cv2.LINE_AA
            )

    return image


# ==================================================
# 16. 사이드바
# ==================================================

with st.sidebar:

    st.header("⚙️ AI 설정")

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
        "후보 탐지 신뢰도",
        0.05,
        0.50,
        0.10,
        0.05
    )

    auto_confidence = st.slider(
        "자동 팀 분류 최소 신뢰도",
        0.30,
        0.95,
        0.60,
        0.05
    )

    image_size = st.select_slider(
        "AI 이미지 크기",
        options=[640, 768, 960, 1280],
        value=960
    )

    color_threshold = st.slider(
        "유니폼 색상 허용 거리",
        10,
        100,
        45,
        5
    )

    st.caption(
        "색상 허용 거리가 작을수록 "
        "자동 분류가 보수적으로 작동합니다."
    )

    st.divider()

    st.header("🏀 공간 분석 설정")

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

    st.header("🎨 시각화 설정")

    show_ids = st.toggle(
        "선수 ID 표시",
        value=True
    )

    show_attack_space = st.toggle(
        "공격 공간 표시",
        value=True
    )

    show_defense_zones = st.toggle(
        "수비 영역 표시",
        value=True
    )

    show_scores = st.toggle(
        "점수 표시",
        value=True
    )

    zone_radius_m = st.slider(
        "수비 영역 반경",
        0.3,
        3.0,
        1.05,
        0.05
    )

    zone_opacity = st.slider(
        "영역 투명도",
        0.1,
        0.8,
        0.35,
        0.05
    )


# ==================================================
# 17. 영상 업로드
# ==================================================

uploaded_video = st.file_uploader(
    "🏀 NBA 경기 영상 업로드",
    type=["mp4", "mov", "m4v"]
)

if uploaded_video is None:

    st.info("분석할 영상을 업로드하세요.")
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
    st.session_state.pop("ocr_teams", None)

    st.session_state["candidate_version"] = (
        st.session_state.get("candidate_version", 0) + 1
    )


# ==================================================
# 18. 영상 정보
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
# 19. 분석 시점 선택
# ==================================================

maximum_time = max(
    0.0,
    (frame_count - 1) / fps
)

if maximum_time <= 0:

    st.error("분석 가능한 영상이 없습니다.")
    st.stop()

time_col, info_col = st.columns([4, 1])

with time_col:

    analysis_seconds = st.slider(
        "⏩ 분석 시점",
        0.0,
        float(maximum_time),
        min(3.0, float(maximum_time)),
        0.1
    )

with info_col:

    st.metric(
        "현재 시점",
        f"{analysis_seconds:.1f}초"
    )


# ==================================================
# 20. 프레임 추출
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


# ==================================================
# 21. 장면 변경 확인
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
# 22. 팀 이름 OCR
# ==================================================

st.markdown("### 🏷️ 경기 팀 설정")

if "ocr_teams" not in st.session_state:

    detected_teams, ocr_status = recognize_team_names(
        frame
    )

    if len(detected_teams) == 2:

        st.session_state["ocr_teams"] = detected_teams

    else:

        st.session_state["ocr_teams"] = [
            "TEAM1",
            "TEAM2"
        ]

team_col1, team_col2, ocr_col = st.columns(
    [2, 2, 1]
)

with team_col1:

    team1 = st.text_input(
        "팀 1",
        value=st.session_state["ocr_teams"][0],
        key=f"team1_{video_hash[:12]}"
    ).strip().upper()

with team_col2:

    team2 = st.text_input(
        "팀 2",
        value=st.session_state["ocr_teams"][1],
        key=f"team2_{video_hash[:12]}"
    ).strip().upper()

with ocr_col:

    if st.button(
        "🔍 팀 재인식",
        use_container_width=True
    ):

        detected_teams, ocr_status = recognize_team_names(
            frame
        )

        if len(detected_teams) == 2:

            st.session_state["ocr_teams"] = detected_teams

            st.session_state[
                f"team1_{video_hash[:12]}"
            ] = detected_teams[0]

            st.session_state[
                f"team2_{video_hash[:12]}"
            ] = detected_teams[1]

            st.rerun()

        else:

            st.warning(
                "팀 이름을 인식하지 못했습니다. "
                "직접 입력해 주세요."
            )

if not team1 or not team2 or team1 == team2:

    st.error(
        "서로 다른 두 팀 이름을 입력하세요."
    )

    st.stop()

team_key = (team1, team2)

if st.session_state.get("team_key") != team_key:

    st.session_state["team_key"] = team_key

    st.session_state.pop("candidates", None)
    st.session_state.pop("result", None)
    st.session_state.pop("result_signature", None)

    st.session_state["candidate_version"] = (
        st.session_state.get("candidate_version", 0) + 1
    )

attack_team = st.selectbox(
    "🏀 현재 공격팀",
    [team1, team2],
    horizontal=True
)

st.caption(
    "OCR은 중계 화면의 글자를 읽는 보조 기능입니다. "
    "방송사별 점수판 위치와 화질에 따라 실패할 수 있으므로 "
    "팀 이름을 확인해 주세요."
)


# ==================================================
# 23. 탭 구성
# ==================================================

tab_analysis, tab_result, tab_detail = st.tabs(
    [
        "🎯 선수 분석",
        "📊 분석 결과",
        "📋 상세 데이터"
    ]
)


# ==================================================
# 24. 선수 분석 탭
# ==================================================

with tab_analysis:

    left, right = st.columns(
        [1.5, 1],
        gap="medium"
    )

    # 오른쪽 조작 패널

    with right:

        st.markdown("### 🤖 선수 후보 탐지")

        if st.button(
            "🤖 AI 후보 탐지",
            type="primary",
            use_container_width=True
        ):

            try:

                with st.spinner(
                    "사람 후보 탐지 중..."
                ):

                    candidates = detect_candidates(
                        frame,
                        model_name,
                        confidence,
                        image_size
                    )

                st.session_state[
                    "candidates"
                ] = candidates

                st.session_state.pop("result", None)
                st.session_state.pop(
                    "result_signature",
                    None
                )

                st.session_state["candidate_version"] = (
                    st.session_state.get(
                        "candidate_version",
                        0
                    ) + 1
                )

                st.success(
                    f"{len(candidates)}명 후보 탐지 완료"
                )

            except Exception as error:

                st.error(str(error))

        if "candidates" in st.session_state:

            candidates = st.session_state[
                "candidates"
            ]

            candidate_version = st.session_state.get(
                "candidate_version",
                0
            )

            # ==================================================
            # 25. 대표 선수 선택
            # ==================================================

            st.markdown(
                "### 🎨 유니폼 자동 분류"
            )

            st.caption(
                "각 팀의 유니폼이 확실히 보이는 "
                "대표 선수 ID를 하나씩 선택하세요."
            )

            candidate_ids = candidates[
                "id"
            ].astype(int).tolist()

            if len(candidate_ids) >= 2:

                ref_col1, ref_col2 = st.columns(2)

                with ref_col1:

                    example1 = st.selectbox(
                        f"{team1} 대표 ID",
                        candidate_ids,
                        key="example_team1"
                    )

                with ref_col2:

                    example2 = st.selectbox(
                        f"{team2} 대표 ID",
                        candidate_ids,
                        index=1,
                        key="example_team2"
                    )

                if st.button(
                    "🎨 유니폼 기준으로 팀 자동 분류",
                    use_container_width=True
                ):

                    try:

                        updated = classify_teams_by_examples(
                            candidates,
                            team1,
                            team2,
                            example1,
                            example2,
                            auto_confidence,
                            color_threshold
                        )

                        st.session_state[
                            "candidates"
                        ] = updated

                        st.session_state.pop(
                            "result",
                            None
                        )

                        st.session_state.pop(
                            "result_signature",
                            None
                        )

                        st.session_state["candidate_version"] = (
                            st.session_state.get(
                                "candidate_version",
                                0
                            ) + 1
                        )

                        st.rerun()

                    except Exception as error:

                        st.error(str(error))

            # ==================================================
            # 26. 후보 검증
            # ==================================================

            st.markdown("### 👥 후보 검증")

            editor_key = (
                f"candidate_editor_{candidate_version}"
            )

            edited = st.data_editor(
                candidates,
                hide_index=True,
                num_rows="fixed",
                height=230,
                use_container_width=True,
                key=editor_key,
                disabled=[
                    "id",
                    "confidence",
                    "status",
                    "x1",
                    "y1",
                    "x2",
                    "y2",
                    "lab_l",
                    "lab_a",
                    "lab_b"
                ],
                column_config={
                    "team": st.column_config.SelectboxColumn(
                        "팀",
                        options=[
                            team1,
                            team2,
                            "EXCLUDE"
                        ],
                        required=True
                    )
                }
            )

            try:

                edited = validate_players(
                    edited,
                    team1,
                    team2
                )

            except Exception as error:

                st.error(str(error))
                st.stop()

            count1 = int(
                (edited["team"] == team1).sum()
            )

            count2 = int(
                (edited["team"] == team2).sum()
            )

            excluded_count = int(
                (edited["team"] == "EXCLUDE").sum()
            )

            m1, m2, m3 = st.columns(3)

            with m1:
                st.metric(team1, count1)

            with m2:
                st.metric(team2, count2)

            with m3:
                st.metric("후보", excluded_count)

            # ==================================================
            # 27. 후보 ID로 팀 지정
            # ==================================================

            st.markdown("### ➕ 후보 관리")

            if candidate_ids:

                control1, control2 = st.columns(2)

                with control1:

                    selected_id = st.selectbox(
                        "후보 ID",
                        candidate_ids,
                        key="selected_candidate"
                    )

                with control2:

                    selected_team = st.selectbox(
                        "팀 지정",
                        [
                            team1,
                            team2,
                            "EXCLUDE"
                        ],
                        key="selected_candidate_team"
                    )

                if st.button(
                    "✅ 선택한 후보 적용",
                    use_container_width=True
                ):

                    updated = update_candidate_team(
                        edited,
                        selected_id,
                        selected_team
                    )

                    st.session_state[
                        "candidates"
                    ] = updated

                    st.session_state.pop(
                        "result",
                        None
                    )

                    st.session_state.pop(
                        "result_signature",
                        None
                    )

                    st.session_state["candidate_version"] = (
                        st.session_state.get(
                            "candidate_version",
                            0
                        ) + 1
                    )

                    st.rerun()

            # ==================================================
            # 28. 온볼 공격수
            # ==================================================

            attack_ids = edited.loc[
                edited["team"] == attack_team,
                "id"
            ].astype(int).tolist()

            if attack_ids:

                handler = st.selectbox(
                    "🏀 공을 가진 공격수",
                    attack_ids
                )

            else:

                handler = None

            # ==================================================
            # 29. 분석 입력 확인
            # ==================================================

            analysis_signature = (
                edited.to_json(orient="records"),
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
            # 30. B-HVI 분석
            # ==================================================

            if st.button(
                "📊 B-HVI 분석 실행",
                type="primary",
                use_container_width=True
            ):

                if handler is None:

                    st.error(
                        "공격수를 선택하세요."
                    )

                else:

                    try:

                        a, d, p = analyze(
                            edited,
                            attack_team,
                            team1,
                            team2,
                            handler,
                            meters_per_pixel,
                            radius
                        )

                        st.session_state["result"] = (
                            a,
                            d,
                            p,
                            edited.copy(),
                            frame.copy(),
                            attack_team,
                            meters_per_pixel
                        )

                        st.session_state[
                            "result_signature"
                        ] = analysis_signature

                        st.success(
                            "분석 완료! 결과 탭을 확인하세요."
                        )

                    except Exception as error:

                        st.error(str(error))

        else:

            edited = None

            st.info(
                "AI 후보 탐지 버튼을 눌러주세요."
            )

    # ==================================================
    # 31. 왼쪽 영상 화면
    # ==================================================

    with left:

        st.markdown("### 🏀 경기 화면")

        if edited is not None:

            display_image = draw_candidates(
                frame,
                edited,
                team1,
                team2
            )

        else:

            display_image = frame

        st.image(
            cv2.cvtColor(
                display_image,
                cv2.COLOR_BGR2RGB
            ),
            use_container_width=True
        )

        st.caption(
            f"🟡 C = 미선택 후보 | "
            f"T1 = {team1} | T2 = {team2}"
        )

        with st.expander(
            "🎬 원본 영상 재생"
        ):

            st.video(video_bytes)


# ==================================================
# 32. 분석 결과 탭
# ==================================================

with tab_result:

    if "result" not in st.session_state:

        st.info(
            "선수 분석 탭에서 B-HVI 분석을 실행하세요."
        )

    else:

        (
            attack_result,
            defense_result,
            pair_result,
            used_players,
            source_frame,
            used_attack_team,
            used_meters_per_pixel
        ) = st.session_state["result"]

        left_result, right_result = st.columns(
            [1.5, 1],
            gap="medium"
        )

        with left_result:

            st.markdown(
                "### 🏀 공간 분석 화면"
            )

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
                use_container_width=True
            )

            st.caption(
                "🟢 공격 공간 | 🔴 수비 영역 | "
                "A 공격수 | D 수비수"
            )

            success, image_buffer = cv2.imencode(
                ".png",
                final_image
            )

            if success:

                st.download_button(
                    "📥 분석 이미지 다운로드",
                    image_buffer.tobytes(),
                    "BHVI_8_8_result.png",
                    "image/png",
                    use_container_width=True
                )

        with right_result:

            st.markdown(
                "### 📊 공격 공간 분석"
            )

            attack_chart = attack_result.set_index(
                "attacker"
            )[
                [
                    "openness",
                    "pressure_percent"
                ]
            ]

            st.bar_chart(
                attack_chart,
                height=230
            )

            st.markdown(
                "### 🛡️ 수비 영향력"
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
                defense_chart,
                height=230
            )

        st.divider()

        st.markdown(
            "### 🏀 선수별 공간 해석"
        )

        for row_index, player in attack_result.iterrows():

            pid = int(player["attacker"])

            openness = float(
                player["openness"]
            )

            pressure = float(
                player["pressure_percent"]
            )

            with st.expander(
                f"A{pid} | 공간 개방도 {openness:.1f}점"
            ):

                c1, c2 = st.columns(2)

                with c1:

                    st.metric(
                        "🟢 공간 개방도",
                        f"{openness:.1f}"
                    )

                with c2:

                    st.metric(
                        "🔴 수비 압박도",
                        f"{pressure:.1f}"
                    )

                if openness >= 70:

                    st.success(
                        "상대적으로 자유로운 공간입니다."
                    )

                elif openness >= 45:

                    st.warning(
                        "공간이 있지만 수비 영향도 존재합니다."
                    )

                else:

                    st.error(
                        "수비 압박이 큰 공간입니다."
                    )


# ==================================================
# 33. 상세 데이터 탭
# ==================================================

with tab_detail:

    st.markdown(
        "### 📋 선수 및 분석 데이터"
    )

    if "candidates" in st.session_state:

        st.markdown(
            "#### 👥 선수 후보 데이터"
        )

        st.dataframe(
            st.session_state["candidates"],
            hide_index=True,
            use_container_width=True,
            height=250
        )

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

        data_tab1, data_tab2, data_tab3 = st.tabs(
            [
                "공격 데이터",
                "수비 데이터",
                "거리 데이터"
            ]
        )

        with data_tab1:

            st.dataframe(
                attack_result,
                hide_index=True,
                use_container_width=True
            )

        with data_tab2:

            st.dataframe(
                defense_result,
                hide_index=True,
                use_container_width=True
            )

        with data_tab3:

            st.dataframe(
                pair_result,
                hide_index=True,
                use_container_width=True
            )

        st.markdown(
            "### 📥 데이터 다운로드"
        )

        download_tables = [
            (
                "공격 CSV",
                attack_result,
                "BHVI_attack.csv"
            ),
            (
                "수비 CSV",
                defense_result,
                "BHVI_defense.csv"
            ),
            (
                "거리 CSV",
                pair_result,
                "BHVI_distances.csv"
            ),
            (
                "선수 CSV",
                used_players,
                "BHVI_players.csv"
            )
        ]

        for title, table, filename in download_tables:

            st.download_button(
                "📥 " + title,
                table.to_csv(
                    index=False
                ).encode("utf-8-sig"),
                filename,
                "text/csv"
            )

    with st.expander(
        "📘 B-HVI 분석 원리"
    ):

        st.markdown(
            """
            수비 영향력

            I(d) = r / (d + r)

            공격 공간 점수

            space_score = 1 / (1 + pressure)

            공격 공간 개방도

            openness = 100 × space_score

            수비 압박도

            pressure_percent = 100 - openness

            유니폼 자동 분류

            대표 선수의 상체 LAB 색상과
            다른 후보의 상체 색상을 비교합니다.

            주의

            모든 점수는 단일 프레임의 선수 위치를
            바탕으로 계산한 실험용 지표입니다.

            실제 코트 면적이나 정확한 수비 가능 거리를
            측정한 값이 아닙니다.
            """
        )


# ==================================================
# 34. 하단 안내
# ==================================================

st.divider()

st.caption(
    "B-HVI AI 8.8 | "
    "Basketball Spatial & Defensive Influence Analysis"
)
