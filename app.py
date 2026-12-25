import hashlib
import io
import tempfile
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import streamlit as st


# =========================================================
# 1. 기본 설정
# =========================================================

st.set_page_config(
    page_title="B-HVI AI 8.8.1",
    page_icon="🏀",
    layout="wide"
)

st.title("🏀 B-HVI AI 8.8.1")

st.caption(
    "AI 기반 농구 선수 위치 분석 | "
    "공격 공간 개방도 · 수비 영향력 · 오프볼 수비"
)

st.info(
    "B-HVI는 한 장면의 상대적인 선수 위치를 분석하는 "
    "실험용 지표입니다. 실제 경기력이나 실제 코트 면적을 "
    "정확하게 측정하는 모델은 아닙니다."
)


# =========================================================
# 2. NBA 팀 정보
# =========================================================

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


# =========================================================
# 3. YOLO 모델
# =========================================================

@st.cache_resource(show_spinner=False)
def load_model(model_name):

    from ultralytics import YOLO

    return YOLO(model_name)


# =========================================================
# 4. 영상 프레임 추출
# =========================================================

def extract_frame(video_bytes, seconds):

    with tempfile.NamedTemporaryFile(
        suffix=".mp4",
        delete=False
    ) as f:

        f.write(video_bytes)
        path = f.name

    cap = None

    try:

        cap = cv2.VideoCapture(path)

        if not cap.isOpened():
            raise ValueError(
                "영상을 열 수 없습니다. MP4 형식을 확인하세요."
            )

        fps = cap.get(cv2.CAP_PROP_FPS)
        total = cap.get(cv2.CAP_PROP_FRAME_COUNT)

        duration = (
            total / fps
            if fps > 0
            else 0.0
        )

        if duration > 0:
            seconds = min(
                max(0.0, float(seconds)),
                max(0.0, duration - 0.05)
            )

        cap.set(
            cv2.CAP_PROP_POS_MSEC,
            seconds * 1000
        )

        ok, frame = cap.read()

        if not ok:
            raise ValueError(
                "선택한 시간의 프레임을 읽지 못했습니다."
            )

        return frame, duration

    finally:

        if cap is not None:
            cap.release()

        Path(path).unlink(missing_ok=True)


# =========================================================
# 5. 영상 길이 확인
# =========================================================

def get_video_duration(video_bytes):

    with tempfile.NamedTemporaryFile(
        suffix=".mp4",
        delete=False
    ) as f:

        f.write(video_bytes)
        path = f.name

    cap = None

    try:

        cap = cv2.VideoCapture(path)

        if not cap.isOpened():
            return 0.0

        fps = cap.get(cv2.CAP_PROP_FPS)
        frames = cap.get(cv2.CAP_PROP_FRAME_COUNT)

        if fps <= 0:
            return 0.0

        return float(frames / fps)

    finally:

        if cap is not None:
            cap.release()

        Path(path).unlink(missing_ok=True)


# =========================================================
# 6. OCR 팀 이름 인식
# =========================================================

def recognize_teams(frame):

    try:

        import pytesseract

        height, width = frame.shape[:2]

        # 중계 점수판이 주로 위치하는 아래쪽 영역
        crop = frame[
            int(height * 0.45):height,
            0:width
        ]

        gray = cv2.cvtColor(
            crop,
            cv2.COLOR_BGR2GRAY
        )

        gray = cv2.resize(
            gray,
            None,
            fx=2,
            fy=2
        )

        text = pytesseract.image_to_string(
            gray,
            config="--psm 11"
        ).upper()

        import re

        found = []

        for token in re.findall(
            r"[A-Z]{2,4}",
            text
        ):

            if token in NBA_TEAMS:
                if token not in found:
                    found.append(token)

        return found[:2]

    except Exception:

        return []


# =========================================================
# 7. 선수 탐지
# =========================================================

def detect_players(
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
        verbose=False
    )[0]

    rows = []

    boxes = result.boxes

    if boxes is None:
        return pd.DataFrame()

    xyxy = boxes.xyxy.cpu().numpy()
    scores = boxes.conf.cpu().numpy()

    order = np.argsort(-scores)

    for pid, index in enumerate(order, 1):

        box = xyxy[index]

        x1, y1, x2, y2 = map(
            float,
            box
        )

        score = float(scores[index])

        rows.append({
            "id": pid,
            "team": "EXCLUDE",
            "confidence": round(score, 3),
            "x1": x1,
            "y1": y1,
            "x2": x2,
            "y2": y2,
            "foot_x": (x1 + x2) / 2,
            "foot_y": y2
        })

    return pd.DataFrame(rows)


# =========================================================
# 8. 유니폼 색상 추출
# =========================================================

def get_uniform_color(frame, row):

    height, width = frame.shape[:2]

    x1 = int(max(0, row["x1"]))
    y1 = int(max(0, row["y1"]))

    x2 = int(min(width, row["x2"]))
    y2 = int(min(height, row["y2"]))

    bw = x2 - x1
    bh = y2 - y1

    if bw <= 2 or bh <= 2:
        return None

    # 선수 상체 중앙 영역
    sx1 = int(x1 + bw * 0.30)
    sx2 = int(x1 + bw * 0.70)

    sy1 = int(y1 + bh * 0.20)
    sy2 = int(y1 + bh * 0.48)

    crop = frame[
        sy1:sy2,
        sx1:sx2
    ]

    if crop.size == 0:
        return None

    lab = cv2.cvtColor(
        crop,
        cv2.COLOR_BGR2LAB
    )

    pixels = lab.reshape(-1, 3)

    return np.median(
        pixels,
        axis=0
    ).astype(float)


# =========================================================
# 9. 유니폼 색상 기반 팀 분류
# =========================================================

def classify_teams(
    frame,
    df,
    team1,
    team2,
    seed1,
    seed2
):

    result = df.copy()

    if seed1 == seed2:
        return result

    row1 = result[
        result["id"] == seed1
    ]

    row2 = result[
        result["id"] == seed2
    ]

    if row1.empty or row2.empty:
        return result

    color1 = get_uniform_color(
        frame,
        row1.iloc[0]
    )

    color2 = get_uniform_color(
        frame,
        row2.iloc[0]
    )

    if color1 is None or color2 is None:
        return result

    # 두 대표 선수의 유니폼 색이 너무 비슷하면
    # 자동 분류를 수행하지 않음
    separation = np.linalg.norm(
        color1 - color2
    )

    if separation < 12:
        return result

    for index, row in result.iterrows():

        color = get_uniform_color(
            frame,
            row
        )

        if color is None:
            continue

        d1 = np.linalg.norm(
            color - color1
        )

        d2 = np.linalg.norm(
            color - color2
        )

        if d1 < d2:
            result.at[index, "team"] = team1
        else:
            result.at[index, "team"] = team2

    result.loc[
        result["id"] == seed1,
        "team"
    ] = team1

    result.loc[
        result["id"] == seed2,
        "team"
    ] = team2

    return result


# =========================================================
# 10. B-HVI 분석
# =========================================================

def analyze(
    df,
    attack_team,
    handler,
    meters_per_pixel,
    radius
):

    valid = df[
        df["team"] != "EXCLUDE"
    ].copy()

    if valid.empty:
        raise ValueError(
            "분석할 선수가 없습니다."
        )

    if valid["id"].duplicated().any():
        raise ValueError(
            "선수 ID가 중복되었습니다."
        )

    attackers = valid[
        valid["team"] == attack_team
    ]

    defenders = valid[
        valid["team"] != attack_team
    ]

    if attackers.empty or defenders.empty:
        raise ValueError(
            "공격수와 수비수를 각각 한 명 이상 지정하세요."
        )

    if handler not in attackers["id"].values:
        raise ValueError(
            "공 소유 선수는 공격팀 선수여야 합니다."
        )

    pairs = []

    for , a in attackers.iterrows():

        for , d in defenders.iterrows():

            distance = float(
                np.hypot(
                    a["foot_x"] - d["foot_x"],
                    a["foot_y"] - d["foot_y"]
                ) * meters_per_pixel
            )

            influence = (
                radius /
                (distance + radius)
            )

            pairs.append({
                "attacker": int(a["id"]),
                "defender": int(d["id"]),
                "distance_m_proxy": distance,
                "influence": influence
            })

    pair = pd.DataFrame(pairs)

    # 공격 공간
    atk = pair.groupby(
        "attacker",
        as_index=False
    )["influence"].sum()

    atk = atk.rename(
        columns={
            "influence": "pressure"
        }
    )

    atk["space_score"] = (
        1 / (1 + atk["pressure"])
    )

    maximum = atk["space_score"].max()

    atk["BHVI_attack"] = (
        100 * atk["space_score"] / maximum
    )

    # 수비 영향력
    dfs = pair.groupby(
        "defender",
        as_index=False
    )["influence"].sum()

    dfs = dfs.rename(
        columns={
            "influence": "defensive_influence"
        }
    )

    # 오프볼 수비 영향력
    offball = pair[
        pair["attacker"] != handler
    ].groupby(
        "defender"
    )["influence"].sum()

    dfs["offball_influence"] = (
        dfs["defender"]
        .map(offball)
        .fillna(0)
    )

    for raw, score in [
        (
            "defensive_influence",
            "BHVI_defense"
        ),
        (
            "offball_influence",
            "BHVI_offball"
        )
    ]:

        maximum = dfs[raw].max()

        if maximum > 0:

            dfs[score] = (
                100 * dfs[raw] / maximum
            )

        else:

            dfs[score] = 0.0

    return (
        atk.round(2),
        dfs.round(2),
        pair.round(3)
    )


# =========================================================
# 11. 선수 ID 표시
# =========================================================

def draw_candidates(frame, df):

    image = frame.copy()

    height, width = image.shape[:2]

    for , row in df.iterrows():

        pid = int(row["id"])

        x1 = int(row["x1"])
        y1 = int(row["y1"])
        x2 = int(row["x2"])
        y2 = int(row["y2"])

        team = row["team"]

        if team == "EXCLUDE":
            color = (130, 130, 130)
        else:
            color = (0, 220, 80)

        cv2.rectangle(
            image,
            (x1, y1),
            (x2, y2),
            color,
            2
        )

        label = (
            f"ID {pid} "
            f"{row['confidence']:.2f}"
        )

        tx = max(0, x1)
        ty = max(20, y1 - 8)

        cv2.putText(
            image,
            label,
            (tx, ty),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            color,
            2
        )

    return image


# =========================================================
# 12. 분석 결과 시각화
# =========================================================

def annotate(
    frame,
    df,
    atk,
    dfs,
    attack_team,
    show_radius,
    radius,
    meters_per_pixel
):

    image = frame.copy()

    height, width = image.shape[:2]

    attack_map = dict(
        zip(
            atk["attacker"],
            atk["BHVI_attack"]
        )
    )

    defense_map = dict(
        zip(
            dfs["defender"],
            dfs["BHVI_defense"]
        )
    )

    offball_map = dict(
        zip(
            dfs["defender"],
            dfs["BHVI_offball"]
        )
    )

    overlay = image.copy()

    radius_px = int(
        radius / meters_per_pixel
    )

    radius_px = max(
        1,
        min(radius_px, max(width, height))
    )

    # 수비 범위
    if show_radius:

        for , row in df.iterrows():

            if row["team"] in [
                "EXCLUDE",
                attack_team
            ]:
                continue

            x = int(row["foot_x"])
            y = int(row["foot_y"])

            cv2.ellipse(
                overlay,
                (x, y),
                (
                    radius_px,
                    max(1, int(radius_px * 0.45))
                ),
                0,
                0,
                360,
                (0, 80, 255),
                -1
            )

        image = cv2.addWeighted(
            overlay,
            0.22,
            image,
            0.78,
            0
        )

    # 선수별 점수
    for , row in df.iterrows():

        if row["team"] == "EXCLUDE":
            continue

        pid = int(row["id"])

        x = int(row["foot_x"])
        y = int(row["foot_y"])

        is_attack = (
            row["team"] == attack_team
        )

        if is_attack:

            color = (255, 180, 30)

            score = attack_map.get(
                pid,
                0
            )

            text = (
                f"A{pid} OPEN {score:.1f}"
            )

        else:

            color = (40, 90, 255)

            score = defense_map.get(
                pid,
                0
            )

            off = offball_map.get(
                pid,
                0
            )

            text = (
                f"D{pid} {score:.1f} "
                f"OFF {off:.1f}"
            )

        cv2.circle(
            image,
            (x, y),
            7,
            color,
            -1
        )

        font = cv2.FONT_HERSHEY_SIMPLEX

        (tw, th), _ = cv2.getTextSize(
            text,
            font,
            0.48,
            1
        )

        tx = max(
            0,
            min(x - tw // 2, width - tw)
        )

        ty = max(
            th + 5,
            min(y - 15, height - 5)
        )

        cv2.rectangle(
            image,
            (tx - 3, ty - th - 4),
            (tx + tw + 3, ty + 4),
            (15, 15, 15),
            -1
        )

        cv2.putText(
            image,
            text,
            (tx, ty),
            font,
            0.48,
            color,
            1,
            cv2.LINE_AA
        )

    return image


# =========================================================
# 13. 이미지 변환
# =========================================================

def to_rgb(image):

    return cv2.cvtColor(
        image,
        cv2.COLOR_BGR2RGB
    )


def to_png(image):

    ok, buffer = cv2.imencode(
        ".png",
        image
    )

    if not ok:
        raise ValueError(
            "이미지 저장에 실패했습니다."
        )

    return buffer.tobytes()


# =========================================================
# 14. 사이드바 설정
# =========================================================

with st.sidebar:

    st.header("⚙️ AI 설정")

    model_name = st.selectbox(
        "YOLO 모델",
        [
            "yolo11n.pt",
            "yolo11s.pt",
            "yolo11m.pt"
        ],
        index=1
    )

    confidence = st.slider(
        "최소 탐지 신뢰도",
        min_value=0.05,
        max_value=0.80,
        value=0.15,
        step=0.05
    )

    image_size = st.select_slider(
        "분석 해상도",
        options=[
            640,
            768,
            960,
            1280
        ],
        value=960
    )

    st.divider()

    st.header("📏 공간 분석 설정")

    meters_per_pixel = st.number_input(
        "픽셀당 거리 환산값",
        min_value=0.001,
        max_value=0.100,
        value=0.020,
        step=0.001,
        format="%.3f"
    )

    radius = st.slider(
        "수비 영향 반경",
        min_value=0.5,
        max_value=5.0,
        value=2.0,
        step=0.1
    )

    show_radius = st.checkbox(
        "수비 범위 표시",
        value=True
    )

    st.caption(
        "수비 범위는 실험용 시각화입니다. "
        "실제 수비 가능 면적과 일치하지 않습니다."
    )


# =========================================================
# 15. 영상 업로드
# =========================================================

uploaded = st.file_uploader(
    "🎬 분석할 농구 영상을 업로드하세요",
    type=[
        "mp4",
        "mov",
        "m4v"
    ]
)

if uploaded is None:

    st.info(
        "영상을 업로드하면 AI 분석을 시작할 수 있습니다."
    )

    st.stop()


video_bytes = uploaded.getvalue()

video_hash = hashlib.sha256(
    video_bytes
).hexdigest()[:16]

duration = get_video_duration(
    video_bytes
)

if duration <= 0:

    st.error(
        "영상 길이를 읽을 수 없습니다. "
        "MP4/H.264 영상으로 다시 시도하세요."
    )

    st.stop()


# =========================================================
# 16. 영상 재생 및 시간 이동
# =========================================================

video_col, control_col = st.columns(
    [1.3, 1],
    gap="medium"
)

with video_col:

    st.subheader("🎬 원본 영상")

    st.video(video_bytes)

with control_col:

    st.subheader("⏱️ 분석 시점")

    seconds = st.slider(
        "분석할 시간(초)",
        min_value=0.0,
        max_value=float(duration),
        value=0.0,
        step=0.1
    )

    st.write(
        f"영상 길이: {duration:.1f}초"
    )

    st.caption(
        "위 영상 플레이어와 시간 슬라이더는 "
        "자동으로 동기화되지 않습니다."
    )


# =========================================================
# 17. 현재 프레임
# =========================================================

try:

    frame, _ = extract_frame(
        video_bytes,
        seconds
    )

except Exception as e:

    st.error(str(e))
    st.stop()


# =========================================================
# 18. OCR 팀 이름
# =========================================================

frame_key = (
    video_hash,
    round(seconds, 1)
)

if st.session_state.get(
    "ocr_frame_key"
) != frame_key:

    found_teams = recognize_teams(
        frame
    )

    st.session_state["ocr_frame_key"] = (
        frame_key
    )

    st.session_state["ocr_found"] = (
        found_teams
    )


found_teams = st.session_state.get(
    "ocr_found",
    []
)

default_team1 = (
    found_teams[0]
    if len(found_teams) >= 1
    else "TEAM_A"
)

default_team2 = (
    found_teams[1]
    if len(found_teams) >= 2
    else "TEAM_B"
)


st.subheader("🏀 경기 팀 설정")

if found_teams:

    st.success(
        "OCR 인식 후보: "
        + ", ".join(found_teams)
    )

else:

    st.warning(
        "중계 화면에서 팀 이름을 확실하게 "
        "인식하지 못했습니다. 직접 입력하세요."
    )


team_col1, team_col2 = st.columns(2)

with team_col1:

    team1 = st.text_input(
        "첫 번째 팀",
        value=default_team1,
        key=f"team1{video_hash}{default_team1}"
    ).strip().upper()

with team_col2:

    team2 = st.text_input(
        "두 번째 팀",
        value=default_team2,
        key=f"team2{video_hash}{default_team2}"
    ).strip().upper()


if not team1 or not team2:

    st.error(
        "두 팀의 이름을 모두 입력하세요."
    )

    st.stop()


if team1 == team2:

    st.error(
        "두 팀의 이름은 서로 달라야 합니다."
    )

    st.stop()


# =========================================================
# 19. AI 탐지 실행
# =========================================================

detect_key = (
    video_hash,
    round(seconds, 1),
    model_name,
    confidence,
    image_size
)

if st.session_state.get(
    "detect_key"
) != detect_key:

    st.session_state["detect_key"] = (
        detect_key
    )

    st.session_state["players"] = None

    st.session_state["editor_version"] = (
        st.session_state.get(
            "editor_version",
            0
        ) + 1
    )


if st.button(
    "🤖 현재 장면 AI 선수 탐지",
    type="primary",
    use_container_width=True
):

    with st.spinner(
        "AI가 선수 후보를 찾고 있습니다..."
    ):

        try:

            detected = detect_players(
                frame,
                model_name,
                confidence,
                image_size
            )

            st.session_state["players"] = (
                detected
            )

            st.session_state["editor_version"] += 1

        except Exception as e:

            st.error(
                f"선수 탐지 실패: {e}"
            )


players = st.session_state.get(
    "players"
)

if players is None:

    st.image(
        to_rgb(frame),
        caption="현재 선택한 장면",
        use_container_width=True
    )

    st.info(
        "위의 AI 선수 탐지 버튼을 눌러주세요."
    )

    st.stop()


if players.empty:

    st.warning(
        "탐지된 사람이 없습니다. "
        "신뢰도를 낮추거나 해상도를 높여보세요."
    )

    st.stop()


# =========================================================
# 20. 팀 자동 분류
# =========================================================

st.subheader("👕 유니폼 기반 팀 분류")

st.caption(
    "각 팀의 대표 선수 ID를 하나씩 선택하세요. "
    "AI가 상체 유니폼 색상을 비교해 나머지 후보를 분류합니다."
)

candidate_ids = (
    players["id"]
    .astype(int)
    .tolist()
)

seed_col1, seed_col2, seed_col3 = st.columns(
    [1, 1, 1]
)

with seed_col1:

    seed1 = st.selectbox(
        f"{team1} 대표 선수 ID",
        candidate_ids,
        index=0
    )

with seed_col2:

    seed2 = st.selectbox(
        f"{team2} 대표 선수 ID",
        candidate_ids,
        index=min(
            1,
            len(candidate_ids) - 1
        )
    )

with seed_col3:

    st.write("")

    auto_classify = st.button(
        "🎨 유니폼 자동 분류",
        use_container_width=True
    )


if auto_classify:

    if seed1 == seed2:

        st.error(
            "서로 다른 대표 선수 ID를 선택하세요."
        )

    else:

        classified = classify_teams(
            frame,
            players,
            team1,
            team2,
            seed1,
            seed2
        )

        st.session_state["players"] = (
            classified
        )

        st.session_state["editor_version"] += 1

        players = classified

        st.success(
            "유니폼 색상 기반 분류를 완료했습니다. "
            "아래에서 잘못 분류된 선수를 수정하세요."
        )


# =========================================================
# 21. 선수 후보 확인
# =========================================================

left, right = st.columns(
    [1.4, 1],
    gap="medium"
)

with left:

    st.subheader("📸 선수 ID 확인")

    preview = draw_candidates(
        frame,
        players
    )

    st.image(
        to_rgb(preview),
        use_container_width=True
    )

    st.caption(
        "회색은 제외 후보, 초록색은 팀이 지정된 후보입니다."
    )


with right:

    st.subheader("📝 선수 선택 및 수정")

    st.caption(
        "team 열을 눌러 팀을 지정하세요. "
        "AI가 놓친 선수도 탐지 후보에 ID가 있다면 "
        "여기서 직접 추가할 수 있습니다."
    )

    editable = players[
        [
            "id",
            "team",
            "confidence"
        ]
    ].copy()

    edited = st.data_editor(
        editable,
        hide_index=True,
        use_container_width=True,
        disabled=[
            "id",
            "confidence"
        ],
        column_config={
            "id": st.column_config.NumberColumn(
                "선수 ID"
            ),
            "team": st.column_config.SelectboxColumn(
                "팀",
                options=[
                    "EXCLUDE",
                    team1,
                    team2
                ],
                required=True
            ),
            "confidence": st.column_config.NumberColumn(
                "AI 신뢰도",
                format="%.3f"
            )
        },
        key=(
            "player_editor"
            + str(
                st.session_state["editor_version"]
            )
            + ""
            + team1
            + ""
            + team2
        )
    )

    team_map = dict(
        zip(
            edited["id"].astype(int),
            edited["team"]
        )
    )

    players = players.copy()

    players["team"] = (
        players["id"]
        .map(team_map)
        .fillna("EXCLUDE")
    )

    st.session_state["players"] = (
        players
    )

    selected_count = int(
        (
            players["team"] != "EXCLUDE"
        ).sum()
    )

    st.metric(
        "선택된 선수",
        f"{selected_count}명"
    )

    st.caption(
        "10명 제한은 적용하지 않았습니다. "
        "필요한 후보를 직접 선택하거나 제외할 수 있습니다."
    )


# =========================================================
# 22. 공격팀 선택
# =========================================================

st.divider()

st.subheader("🏀 공격 및 수비 설정")

attack_col, handler_col = st.columns(2)

with attack_col:

    # 오류 수정:
    # selectbox에는 horizontal 옵션이 없음
    # radio를 사용하여 가로 선택 구현

    attack_team = st.radio(
        "현재 공격팀",
        [team1, team2],
        horizontal=True
    )


attackers = players[
    players["team"] == attack_team
]

with handler_col:

    if attackers.empty:

        st.warning(
            "공격팀 선수를 먼저 지정하세요."
        )

        st.stop()

    handler = st.selectbox(
        "공 소유 선수 ID",
        attackers["id"]
        .astype(int)
        .tolist()
    )


# =========================================================
# 23. 분석 실행
# =========================================================

valid_players = players[
    players["team"] != "EXCLUDE"
].copy()

defenders = valid_players[
    valid_players["team"] != attack_team
]

if defenders.empty:

    st.warning(
        "수비팀 선수를 한 명 이상 지정하세요."
    )

    st.stop()


try:

    atk, dfs, pair = analyze(
        valid_players,
        attack_team,
        handler,
        meters_per_pixel,
        radius
    )

except Exception as e:

    st.error(
        f"B-HVI 계산 오류: {e}"
    )

    st.stop()


# =========================================================
# 24. 분석 이미지
# =========================================================

result_image = annotate(
    frame,
    valid_players,
    atk,
    dfs,
    attack_team,
    show_radius,
    radius,
    meters_per_pixel
)


# =========================================================
# 25. 결과 대시보드
# =========================================================

st.divider()

st.header("📊 B-HVI 분석 결과")

result_left, result_right = st.columns(
    [1.4, 1],
    gap="medium"
)

with result_left:

    st.subheader("🏀 경기 장면 분석")

    st.image(
        to_rgb(result_image),
        use_container_width=True
    )

    st.caption(
        "파란색 A: 공격 선수 | "
        "빨간색 D: 수비 선수 | "
        "붉은 영역: 수비 영향 반경"
    )


with result_right:

    st.subheader("📈 공간 분석 요약")

    avg_attack = float(
        atk["BHVI_attack"].mean()
    )

    avg_defense = float(
        dfs["BHVI_defense"].mean()
    )

    avg_offball = float(
        dfs["BHVI_offball"].mean()
    )

    st.metric(
        "🟦 평균 공격 공간 개방도",
        f"{avg_attack:.1f} / 100"
    )

    st.progress(
        min(
            1.0,
            max(
                0.0,
                avg_attack / 100
            )
        )
    )

    st.metric(
        "🟥 평균 수비 영향력",
        f"{avg_defense:.1f} / 100"
    )

    st.progress(
        min(
            1.0,
            max(
                0.0,
                avg_defense / 100
            )
        )
    )

    st.metric(
        "🟧 평균 오프볼 수비 영향력",
        f"{avg_offball:.1f} / 100"
    )

    st.progress(
        min(
            1.0,
            max(
                0.0,
                avg_offball / 100
            )
        )
    )

    st.caption(
        "각 점수는 해당 장면의 선수들 사이에서 "
        "상대적으로 정규화한 값입니다. "
        "100점이 실제 공간 100%를 뜻하지는 않습니다."
    )


# =========================================================
# 26. 쉬운 결과 해석
# =========================================================

st.divider()

st.subheader("🧠 AI 분석 결과 쉽게 이해하기")

best_attacker = atk.loc[
    atk["BHVI_attack"].idxmax()
]

best_defender = dfs.loc[
    dfs["BHVI_defense"].idxmax()
]

best_offball = dfs.loc[
    dfs["BHVI_offball"].idxmax()
]

st.success(
    f"🏀 공격 공간이 가장 많이 열린 선수는 "
    f"ID {int(best_attacker['attacker'])}번입니다. "
    f"상대 개방도 점수는 "
    f"{best_attacker['BHVI_attack']:.1f}점입니다."
)

st.error(
    f"🛡️ 전체 수비 영향력이 가장 높은 선수는 "
    f"ID {int(best_defender['defender'])}번입니다. "
    f"상대 영향력 점수는 "
    f"{best_defender['BHVI_defense']:.1f}점입니다."
)

st.info(
    f"👀 공을 가지고 있지 않은 공격수들에게 "
    f"가장 큰 수비 영향력을 보이는 선수는 "
    f"ID {int(best_offball['defender'])}번입니다. "
    f"오프볼 영향력 점수는 "
    f"{best_offball['BHVI_offball']:.1f}점입니다."
)

st.warning(
    "주의: 공격 공간 개방도는 실제 열린 면적이 아니라 "
    "수비수와의 상대적 거리에서 계산한 지표입니다. "
    "수비 영향력 역시 실제 수비 성공률이나 "
    "선수의 능력을 직접 나타내지 않습니다."
)


# =========================================================
# 27. 상세 데이터
# =========================================================

tab1, tab2, tab3 = st.tabs(
    [
        "🏀 공격 분석",
        "🛡️ 수비 분석",
        "📏 선수 간 거리"
    ]
)

with tab1:

    st.dataframe(
        atk,
        use_container_width=True,
        hide_index=True
    )

with tab2:

    st.dataframe(
        dfs,
        use_container_width=True,
        hide_index=True
    )

with tab3:

    st.dataframe(
        pair,
        use_container_width=True,
        hide_index=True
    )


# =========================================================
# 28. 다운로드
# =========================================================

st.divider()

st.subheader("💾 분석 결과 저장")

download1, download2, download3 = st.columns(3)

with download1:

    st.download_button(
        "🖼️ 분석 이미지 다운로드",
        data=to_png(result_image),
        file_name="BHVI_analysis.png",
        mime="image/png",
        use_container_width=True
    )

with download2:

    st.download_button(
        "📊 공격 데이터 다운로드",
        data=atk.to_csv(
            index=False
        ).encode("utf-8-sig"),
        file_name="BHVI_attack.csv",
        mime="text/csv",
        use_container_width=True
    )

with download3:

    st.download_button(
        "🛡️ 수비 데이터 다운로드",
        data=dfs.to_csv(
            index=False
        ).encode("utf-8-sig"),
        file_name="BHVI_defense.csv",
        mime="text/csv",
        use_container_width=True
    )


# =========================================================
# 29. 분석 안내
# =========================================================

with st.expander(
    "📖 B-HVI 분석 방법 및 주의사항"
):

    st.markdown(
        """
        ### 1. 선수 탐지

        YOLO11 모델을 사용해 사람 후보를 탐지합니다.

        AI가 탐지한 사람이 모두 농구 선수인 것은 아닙니다.

        ### 2. 팀 분류

        대표 선수 두 명의 유니폼 색상을 비교합니다.

        조명, 피부색, 배경, 유니폼 무늬에 따라
        분류가 틀릴 수 있습니다.

        ### 3. 공격 공간 개방도

        공격수와 수비수 사이의 거리를 사용합니다.

        수비 압박이 작을수록 높은 점수를 받습니다.

        ### 4. 수비 영향력

        수비수가 공격수들과 얼마나 가까운지를
        상대적으로 계산합니다.

        ### 5. 오프볼 수비

        공을 가지고 있는 공격수를 제외하고
        나머지 공격수들에 대한 수비 영향력을 계산합니다.

        ### 6. 수비 범위

        수비 영향 반경을 타원으로 시각화합니다.

        이 타원은 실제 선수의 이동 가능 영역이나
        코트의 정확한 면적을 의미하지 않습니다.

        ### 7. 한계

        - 단일 프레임 분석
        - 카메라 원근 보정 없음
        - 선수 이동 속도 미반영
        - 공의 실제 위치 자동 추적 없음
        - 실제 수비 성공률 예측 불가

        본 모델은 교육 및 탐구용 실험 모델입니다.
        """
    )


st.caption(
    "B-HVI AI 8.8.1 | Basketball Spatial Analysis"
)
