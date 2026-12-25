import hashlib
import re
import tempfile
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import streamlit as st


# ==========================================
# 1. 기본 설정
# ==========================================

st.set_page_config(
    page_title="B-HVI AI 8.9.1",
    page_icon="🏀",
    layout="wide"
)

st.title("🏀 B-HVI AI 8.9.1")

st.caption(
    "농구 AI 공간 분석 | "
    "선수 ID · 공격 개방도 · 수비 영향력"
)

st.info(
    "교육 및 탐구용 실험 모델입니다. "
    "실제 경기력이나 정확한 코트 면적을 "
    "측정하는 프로그램은 아닙니다."
)


# ==========================================
# 2. NBA 팀 정보
# ==========================================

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


# ==========================================
# 3. 팀별 표시 색상
# OpenCV는 BGR 색상 사용
# ==========================================

TEAM_A_COLOR = (255, 120, 0)

TEAM_B_COLOR = (0, 165, 255)

RECOMMENDED_COLOR = (0, 255, 255)

EXCLUDED_COLOR = (0, 0, 255)


def player_color(player, team1, team2):

    if not player.selected:
        return EXCLUDED_COLOR

    if player.team == team1:
        return TEAM_A_COLOR

    if player.team == team2:
        return TEAM_B_COLOR

    return RECOMMENDED_COLOR


# ==========================================
# 4. YOLO 모델
# ==========================================

@st.cache_resource(show_spinner=False)
def load_model(model_name):

    from ultralytics import YOLO

    return YOLO(model_name)


# ==========================================
# 5. 영상 처리
# ==========================================

def video_frame(data, seconds):

    with tempfile.NamedTemporaryFile(
        suffix=".mp4",
        delete=False
    ) as file:

        file.write(data)
        path = file.name

    cap = None

    try:

        cap = cv2.VideoCapture(path)

        if not cap.isOpened():
            raise ValueError(
                "영상을 열 수 없습니다."
            )

        fps = cap.get(
            cv2.CAP_PROP_FPS
        )

        frame_count = cap.get(
            cv2.CAP_PROP_FRAME_COUNT
        )

        duration = (
            frame_count / fps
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

        success, frame = cap.read()

        if not success:
            raise ValueError(
                "프레임을 읽지 못했습니다."
            )

        return frame, duration

    finally:

        if cap is not None:
            cap.release()

        Path(path).unlink(
            missing_ok=True
        )


def duration_of(data):

    result = video_frame(data, 0)

    return result[1]


# ==========================================
# 6. OCR 팀 이름 인식
# ==========================================

def recognize_teams(frame):

    try:

        import pytesseract

        height = frame.shape[0]

        crop = frame[
            int(height * 0.45):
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

        found = []

        tokens = re.findall(
            r"[A-Z]{2,4}",
            text
        )

        for token in tokens:

            if token in NBA_TEAMS:
                if token not in found:
                    found.append(token)

        return found[:2]

    except Exception:
        return []


# ==========================================
# 7. AI 선수 탐지
# ==========================================

def detect_players(
    frame,
    model_name,
    confidence,
    image_size,
    auto_threshold
):

    model = load_model(model_name)

    prediction = model.predict(
        source=frame,
        classes=[0],
        conf=confidence,
        imgsz=image_size,
        verbose=False
    )[0]

    rows = []

    if prediction.boxes is None:
        return pd.DataFrame(rows)

    boxes = (
        prediction.boxes.xyxy
        .cpu()
        .numpy()
    )

    scores = (
        prediction.boxes.conf
        .cpu()
        .numpy()
    )

    order = np.argsort(-scores)

    for pid, index in enumerate(
        order,
        start=1
    ):

        box = boxes[index]

        x1 = float(box[0])
        y1 = float(box[1])
        x2 = float(box[2])
        y2 = float(box[3])

        score = float(scores[index])

        recommended = (
            score >= auto_threshold
        )

        rows.append({
            "id": pid,
            "selected": recommended,
            "team": "EXCLUDE",
            "confidence": score,
            "x1": x1,
            "y1": y1,
            "x2": x2,
            "y2": y2,
            "foot_x": (x1 + x2) / 2,
            "foot_y": y2
        })

    return pd.DataFrame(rows)


# ==========================================
# 8. 유니폼 색상 추출
# ==========================================

def uniform_color(frame, row):

    height, width = frame.shape[:2]

    x1 = max(0, int(row.x1))
    y1 = max(0, int(row.y1))

    x2 = min(width, int(row.x2))
    y2 = min(height, int(row.y2))

    box_width = x2 - x1
    box_height = y2 - y1

    if box_width < 4 or box_height < 4:
        return None

    sx1 = x1 + int(box_width * 0.30)
    sx2 = x1 + int(box_width * 0.70)

    sy1 = y1 + int(box_height * 0.20)
    sy2 = y1 + int(box_height * 0.48)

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
    )


# ==========================================
# 9. 유니폼 자동 팀 분류
# ==========================================

def auto_classify(
    frame,
    df,
    team1,
    team2,
    seed1,
    seed2
):

    result = df.copy()

    if seed1 == seed2:
        raise ValueError(
            "서로 다른 대표 선수 ID를 선택하세요."
        )

    player1 = result[
        result.id == seed1
    ].iloc[0]

    player2 = result[
        result.id == seed2
    ].iloc[0]

    color1 = uniform_color(
        frame,
        player1
    )

    color2 = uniform_color(
        frame,
        player2
    )

    if color1 is None or color2 is None:
        raise ValueError(
            "유니폼 색상을 추출하지 못했습니다."
        )

    separation = np.linalg.norm(
        color1 - color2
    )

    if separation < 12:
        raise ValueError(
            "대표 선수의 유니폼 색상이 "
            "너무 비슷합니다."
        )

    for row in result.itertuples():

        if not row.selected:
            continue

        color = uniform_color(
            frame,
            row
        )

        if color is None:
            continue

        distance1 = np.linalg.norm(
            color - color1
        )

        distance2 = np.linalg.norm(
            color - color2
        )

        if distance1 < distance2:
            result.at[
                row.Index,
                "team"
            ] = team1
        else:
            result.at[
                row.Index,
                "team"
            ] = team2

    result.loc[
        result.id == seed1,
        "team"
    ] = team1

    result.loc[
        result.id == seed2,
        "team"
    ] = team2

    result.loc[
        result.id.isin([seed1, seed2]),
        "selected"
    ] = True

    return result


# ==========================================
# 10. B-HVI 분석
# ==========================================

def analyze(
    df,
    attack_team,
    handler,
    scale,
    radius
):

    valid = df[
        (df.selected)
        & (df.team != "EXCLUDE")
    ].copy()

    attackers = valid[
        valid.team == attack_team
    ]

    defenders = valid[
        valid.team != attack_team
    ]

    if attackers.empty or defenders.empty:
        raise ValueError(
            "공격수와 수비수를 각각 "
            "한 명 이상 지정하세요."
        )

    if handler not in attackers.id.values:
        raise ValueError(
            "공 소유 선수는 공격팀 선수여야 합니다."
        )

    pairs = []

    for attacker in attackers.itertuples(
        index=False
    ):

        for defender in defenders.itertuples(
            index=False
        ):

            dx = (
                attacker.foot_x
                - defender.foot_x
            )

            dy = (
                attacker.foot_y
                - defender.foot_y
            )

            distance = float(
                np.hypot(dx, dy) * scale
            )

            influence = (
                radius /
                (distance + radius)
            )

            pairs.append({
                "attacker": int(attacker.id),
                "defender": int(defender.id),
                "distance_m_proxy": distance,
                "influence": influence
            })

    pair = pd.DataFrame(pairs)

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

    atk["BHVI_attack"] = (
        100
        * atk["space_score"]
        / atk["space_score"].max()
    )

    dfs = pair.groupby(
        "defender",
        as_index=False
    )["influence"].sum()

    dfs = dfs.rename(
        columns={
            "influence": "defensive_influence"
        }
    )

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


# ==========================================
# 11. ID 겹침 검사
# ==========================================

def rectangles_overlap(a, b):

    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b

    return not (
        ax2 < bx1
        or bx2 < ax1
        or ay2 < by1
        or by2 < ay1
    )


# ==========================================
# 12. ID 자동 위치 조정
# ==========================================

def find_label_position(
    x1,
    y1,
    x2,
    y2,
    text_width,
    text_height,
    image_width,
    image_height,
    occupied
):

    padding = 5

    box_width = text_width + 10
    box_height = text_height + 10

    center_x = int(
        (x1 + x2) / 2
    )

    center_y = int(
        (y1 + y2) / 2
    )

    candidates = [
        (x1, y1 - box_height - padding),
        (x2 + padding, y1),
        (x1 - box_width - padding, y1),
        (x1, y2 + padding),
        (center_x - box_width // 2, center_y),
        (center_x - box_width // 2, y1),
        (center_x - box_width // 2, y2 + padding)
    ]

    for distance in [
        20,
        40,
        60,
        80,
        100,
        140,
        180
    ]:

        for dx, dy in [
            (distance, 0),
            (-distance, 0),
            (0, distance),
            (0, -distance),
            (distance, distance),
            (-distance, distance),
            (distance, -distance),
            (-distance, -distance)
        ]:

            candidates.append(
                (
                    center_x + dx,
                    center_y + dy
                )
            )

    for px, py in candidates:

        px = int(px)
        py = int(py)

        if px < 0 or py < 0:
            continue

        if px + box_width >= image_width:
            continue

        if py + box_height >= image_height:
            continue

        rectangle = (
            px,
            py,
            px + box_width,
            py + box_height
        )

        collision = False

        for used in occupied:

            if rectangles_overlap(
                rectangle,
                used
            ):
                collision = True
                break

        if not collision:

            occupied.append(rectangle)

            return px, py

    for py in range(
        0,
        max(1, image_height - box_height),
        12
    ):

        for px in range(
            0,
            max(1, image_width - box_width),
            12
        ):

            rectangle = (
                px,
                py,
                px + box_width,
                py + box_height
            )

            collision = False

            for used in occupied:

                if rectangles_overlap(
                    rectangle,
                    used
                ):
                    collision = True
                    break

            if not collision:

                occupied.append(rectangle)

                return px, py

    return (
        max(
            0,
            min(x1, image_width - box_width)
        ),
        max(
            0,
            min(y1, image_height - box_height)
        )
    )


# ==========================================
# 13. 선수 ID 표시
# 팀 A / 팀 B 색상 구분
# ==========================================

def draw_candidates(
    frame,
    df,
    team1,
    team2,
    vertical_scale=1.30
):

    image = cv2.resize(
        frame,
        None,
        fx=1.0,
        fy=vertical_scale,
        interpolation=cv2.INTER_LINEAR
    )

    height, width = image.shape[:2]

    occupied = []

    # 선수 테두리
    for player in df.itertuples(
        index=False
    ):

        x1 = int(player.x1)
        y1 = int(player.y1 * vertical_scale)

        x2 = int(player.x2)
        y2 = int(player.y2 * vertical_scale)

        color = player_color(
            player,
            team1,
            team2
        )

        cv2.rectangle(
            image,
            (x1, y1),
            (x2, y2),
            color,
            1
        )

    # 선수 ID
    for player in df.itertuples(
        index=False
    ):

        pid = int(player.id)

        x1 = int(player.x1)
        y1 = int(player.y1 * vertical_scale)

        x2 = int(player.x2)
        y2 = int(player.y2 * vertical_scale)

        color = player_color(
            player,
            team1,
            team2
        )

        label = f"ID {pid}"

        font = cv2.FONT_HERSHEY_SIMPLEX

        font_scale = 0.55
        thickness = 1

        size = cv2.getTextSize(
            label,
            font,
            font_scale,
            thickness
        )

        text_width = size[0][0]
        text_height = size[0][1]

        px, py = find_label_position(
            x1,
            y1,
            x2,
            y2,
            text_width,
            text_height,
            width,
            height,
            occupied
        )

        box_width = text_width + 10
        box_height = text_height + 10

        center_x = int(
            (x1 + x2) / 2
        )

        center_y = int(
            (y1 + y2) / 2
        )

        label_center_x = (
            px + box_width // 2
        )

        label_center_y = (
            py + box_height // 2
        )

        cv2.line(
            image,
            (center_x, center_y),
            (
                label_center_x,
                label_center_y
            ),
            color,
            1,
            cv2.LINE_AA
        )

        cv2.rectangle(
            image,
            (px, py),
            (
                min(width - 1, px + box_width),
                min(height - 1, py + box_height)
            ),
            (0, 0, 0),
            -1
        )

        cv2.putText(
            image,
            label,
            (
                px + 5,
                py + text_height + 3
            ),
            font,
            font_scale,
            color,
            thickness,
            cv2.LINE_AA
        )

    return image


# ==========================================
# 14. 분석 결과 시각화
# ==========================================

def draw_analysis(
    frame,
    df,
    atk,
    dfs,
    attack_team,
    show_radius,
    radius,
    scale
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

    if show_radius:

        overlay = image.copy()

        radius_px = int(
            radius / scale
        )

        radius_px = max(
            1,
            min(
                radius_px,
                max(width, height)
            )
        )

        for player in df.itertuples(
            index=False
        ):

            if player.team in [
                "EXCLUDE",
                attack_team
            ]:
                continue

            x = int(player.foot_x)
            y = int(player.foot_y)

            cv2.ellipse(
                overlay,
                (x, y),
                (
                    radius_px,
                    max(
                        1,
                        int(radius_px * 0.45)
                    )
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

    for player in df.itertuples(
        index=False
    ):

        pid = int(player.id)

        x = int(player.foot_x)
        y = int(player.foot_y)

        if player.team == attack_team:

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

        size = cv2.getTextSize(
            text,
            font,
            0.48,
            1
        )

        text_width = size[0][0]
        text_height = size[0][1]

        tx = max(
            0,
            min(
                x - text_width // 2,
                max(0, width - text_width - 4)
            )
        )

        ty = max(
            text_height + 5,
            min(
                y - 15,
                height - 5
            )
        )

        cv2.rectangle(
            image,
            (
                tx,
                max(0, ty - text_height - 4)
            ),
            (
                min(width - 1, tx + text_width + 4),
                min(height - 1, ty + 4)
            ),
            (20, 20, 20),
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


# ==========================================
# 15. 이미지 변환
# ==========================================

def to_rgb(image):

    return cv2.cvtColor(
        image,
        cv2.COLOR_BGR2RGB
    )


def to_png(image):

    success, buffer = cv2.imencode(
        ".png",
        image
    )

    if not success:
        raise ValueError(
            "이미지 저장 실패"
        )

    return buffer.tobytes()


# ==========================================
# 16. 사이드바
# ==========================================

with st.sidebar:

    st.header("⚙️ AI 설정")

    model_name = st.selectbox(
        "YOLO 모델 선택",
        [
            "yolo11n.pt",
            "yolo11s.pt",
            "yolo11m.pt"
        ],
        index=1
    )

    if model_name == "yolo11n.pt":

        st.info(
            "⚡ YOLO11n\n\n"
            "빠른 테스트에 적합합니다.\n\n"
            "실행 부담이 가장 적지만 "
            "작은 선수를 놓칠 수 있습니다."
        )

    elif model_name == "yolo11s.pt":

        st.success(
            "⭐ YOLO11s\n\n"
            "속도와 정확도의 균형이 좋습니다.\n\n"
            "일반적인 NBA 영상 분석에 추천합니다."
        )

    else:

        st.warning(
            "🎯 YOLO11m\n\n"
            "정확도를 우선하는 모델입니다.\n\n"
            "더 많은 메모리와 실행 시간이 "
            "필요할 수 있습니다."
        )

    with st.expander("🤖 모델 비교"):

        st.dataframe(
            pd.DataFrame({
                "모델": [
                    "YOLO11n",
                    "YOLO11s",
                    "YOLO11m"
                ],
                "속도": [
                    "빠름",
                    "보통",
                    "느림"
                ],
                "추천": [
                    "빠른 테스트",
                    "일반 분석",
                    "정확도 우선"
                ]
            }),
            hide_index=True,
            use_container_width=True
        )

    st.divider()

    confidence = st.slider(
        "최소 탐지 신뢰도",
        min_value=0.05,
        max_value=0.80,
        value=0.10,
        step=0.05
    )

    auto_threshold = st.slider(
        "AI 자동 선택 신뢰도",
        min_value=0.20,
        max_value=0.95,
        value=0.40,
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

    precision_mode = st.checkbox(
        "🎯 정밀 탐지 모드",
        value=False
    )

    if precision_mode:

        st.info(
            "정밀 탐지 모드가 켜졌습니다.\n\n"
            "1280 해상도로 분석합니다.\n\n"
            "작은 선수 탐지를 개선할 수 있지만 "
            "실행 시간이 늘어날 수 있습니다."
        )

        effective_size = 1280

    else:

        effective_size = image_size

    st.divider()

    st.header("🔎 ID 화면 설정")

    vertical_scale = st.slider(
        "선수 ID 사진 세로 확대",
        min_value=1.0,
        max_value=1.6,
        value=1.3,
        step=0.1
    )

    st.caption(
        "1.0은 원본 비율, "
        "1.3은 세로 30% 확대입니다."
    )

    st.divider()

    st.header("📏 공간 분석 설정")

    scale = st.number_input(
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


# ==========================================
# 17. 영상 업로드
# ==========================================

uploaded = st.file_uploader(
    "🎬 분석할 농구 영상 업로드",
    type=[
        "mp4",
        "mov",
        "m4v"
    ]
)

if uploaded is None:

    st.info(
        "영상을 업로드하면 분석을 시작할 수 있습니다."
    )

    st.stop()


video_data = uploaded.getvalue()

video_hash = hashlib.sha256(
    video_data
).hexdigest()[:16]


try:

    duration = duration_of(
        video_data
    )

except Exception as error:

    st.error(str(error))
    st.stop()


if duration <= 0:

    st.error(
        "영상 길이를 읽을 수 없습니다."
    )

    st.stop()


# ==========================================
# 18. 영상 재생 및 시간 선택
# ==========================================

video_col, time_col = st.columns(
    [1.3, 1]
)

with video_col:

    st.subheader("🎬 원본 영상")

    st.video(video_data)

with time_col:

    st.subheader("⏱️ 분석 시점")

    seconds = st.slider(
        "분석할 시간(초)",
        min_value=0.0,
        max_value=max(
            0.1,
            float(duration) - 0.1
        ),
        value=0.0,
        step=0.1
    )

    st.write(
        f"영상 길이: {duration:.1f}초"
    )

    st.caption(
        "영상 플레이어와 분석 시간 슬라이더는 "
        "자동으로 동기화되지 않습니다."
    )


# ==========================================
# 19. 프레임 추출
# ==========================================

try:

    frame_result = video_frame(
        video_data,
        seconds
    )

    frame = frame_result[0]

except Exception as error:

    st.error(str(error))
    st.stop()


# ==========================================
# 20. 팀 이름 설정
# ==========================================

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
        "팀 이름을 자동으로 인식하지 못했습니다. "
        "직접 입력하세요."
    )


team_col1, team_col2 = st.columns(2)

with team_col1:

    team1 = st.text_input(
        "첫 번째 팀",
        value=default_team1,
        key=f"team1_{frame_key}"
    ).strip().upper()

with team_col2:

    team2 = st.text_input(
        "두 번째 팀",
        value=default_team2,
        key=f"team2_{frame_key}"
    ).strip().upper()


if not team1 or not team2:

    st.error(
        "두 팀 이름을 모두 입력하세요."
    )

    st.stop()


if team1 == team2:

    st.error(
        "두 팀 이름은 서로 달라야 합니다."
    )

    st.stop()


# ==========================================
# 21. AI 탐지 실행
# ==========================================

detect_key = (
    frame_key,
    model_name,
    confidence,
    effective_size,
    auto_threshold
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

    try:

        with st.spinner(
            "AI가 선수 후보를 찾고 있습니다..."
        ):

            detected = detect_players(
                frame,
                model_name,
                confidence,
                effective_size,
                auto_threshold
            )

            st.session_state["players"] = (
                detected
            )

            st.session_state["editor_version"] += 1

    except Exception as error:

        st.error(
            f"선수 탐지 실패: {error}"
        )


players = st.session_state.get(
    "players"
)

if players is None:

    st.image(
        to_rgb(frame),
        use_container_width=True
    )

    st.info(
        "AI 선수 탐지 버튼을 눌러주세요."
    )

    st.stop()


if players.empty:

    st.warning(
        "탐지된 사람이 없습니다. "
        "신뢰도를 낮추거나 정밀 탐지 모드를 켜보세요."
    )

    st.stop()


# ==========================================
# 22. 유니폼 자동 팀 분류
# ==========================================

st.subheader("👕 유니폼 기반 팀 분류")

st.caption(
    "각 팀의 대표 선수 ID를 하나씩 선택하세요."
)

candidate_ids = (
    players["id"]
    .astype(int)
    .tolist()
)

seed_col1, seed_col2, seed_col3 = st.columns(3)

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

    auto_button = st.button(
        "🎨 유니폼 자동 분류",
        use_container_width=True
    )


if auto_button:

    try:

        classified = auto_classify(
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
            "유니폼 자동 분류가 완료되었습니다."
        )

    except Exception as error:

        st.warning(str(error))


# ==========================================
# 23. ID 확인 + 선수 선택
# ==========================================

st.divider()

st.header("🔎 선수 ID 확인 및 팀 지정")

st.caption(
    f"🔵 {team1}: 파란색 | "
    f"🟠 {team2}: 주황색 | "
    "🟡 팀 미지정 추천 | "
    "🔴 선택 제외"
)

view_col, edit_col = st.columns(
    [1.8, 1],
    gap="medium"
)


# ------------------------------------------
# 왼쪽: 선수 ID 사진
# ------------------------------------------

with view_col:

    st.subheader("📸 선수 ID 확인")

    preview = draw_candidates(
        frame,
        players,
        team1,
        team2,
        vertical_scale
    )

    st.image(
        to_rgb(preview),
        use_container_width=True
    )

    st.caption(
        "ID 번호가 선수 위치에서 떨어져 있으면 "
        "같은 색상의 연결선을 따라 확인하세요."
    )


# ------------------------------------------
# 오른쪽: 선수 선택 및 팀 지정
# ------------------------------------------

with edit_col:

    st.subheader("📝 선수 선택 및 팀 지정")

    editable = players[
        [
            "id",
            "selected",
            "team",
            "confidence"
        ]
    ].copy()

    edited = st.data_editor(
        editable,
        hide_index=True,
        use_container_width=True,
        height=550,
        disabled=[
            "id",
            "confidence"
        ],
        column_config={
            "id": st.column_config.NumberColumn(
                "ID",
                width="small"
            ),
            "selected": st.column_config.CheckboxColumn(
                "선택",
                width="small"
            ),
            "team": st.column_config.SelectboxColumn(
                "팀",
                options=[
                    "EXCLUDE",
                    team1,
                    team2
                ],
                required=True,
                width="medium"
            ),
            "confidence": st.column_config.NumberColumn(
                "신뢰도",
                format="%.2f",
                width="small"
            )
        },
        key=(
            f"player_editor_"
            f"{st.session_state['editor_version']}"
            f"{team1}{team2}"
        )
    )

    selection_map = dict(
        zip(
            edited["id"].astype(int),
            edited["selected"]
        )
    )

    team_map = dict(
        zip(
            edited["id"].astype(int),
            edited["team"]
        )
    )

    players = players.copy()

    players["selected"] = (
        players["id"]
        .map(selection_map)
        .fillna(False)
        .astype(bool)
    )

    players["team"] = (
        players["id"]
        .map(team_map)
        .fillna("EXCLUDE")
    )

    st.session_state["players"] = players

    selected_count = int(
        players["selected"].sum()
    )

    assigned_count = int(
        (
            players["selected"]
            & (players["team"] != "EXCLUDE")
        ).sum()
    )

    metric1, metric2 = st.columns(2)

    with metric1:

        st.metric(
            "선택 후보",
            selected_count
        )

    with metric2:

        st.metric(
            "팀 지정",
            assigned_count
        )

    st.caption(
        "표 안에서 스크롤하면 "
        "사진을 보면서 다른 선수도 선택할 수 있습니다."
    )


# ==========================================
# 24. 공격팀 선택
# ==========================================

st.divider()

st.subheader("🏀 공격 및 수비 설정")

attack_col, handler_col = st.columns(2)

with attack_col:

    attack_team = st.radio(
        "현재 공격팀",
        [
            team1,
            team2
        ],
        horizontal=True
    )


valid_players = players[
    (players["selected"])
    & (players["team"] != "EXCLUDE")
].copy()

attackers = valid_players[
    valid_players["team"] == attack_team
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


defenders = valid_players[
    valid_players["team"] != attack_team
]

if defenders.empty:

    st.warning(
        "수비팀 선수를 한 명 이상 지정하세요."
    )

    st.stop()


# ==========================================
# 25. B-HVI 분석
# ==========================================

try:

    analysis_result = analyze(
        valid_players,
        attack_team,
        handler,
        scale,
        radius
    )

    atk = analysis_result[0]
    dfs = analysis_result[1]
    pair = analysis_result[2]

except Exception as error:

    st.error(
        f"B-HVI 계산 오류: {error}"
    )

    st.stop()


# ==========================================
# 26. 분석 이미지
# ==========================================

result_image = draw_analysis(
    frame,
    valid_players,
    atk,
    dfs,
    attack_team,
    show_radius,
    radius,
    scale
)


# ==========================================
# 27. 분석 대시보드
# ==========================================

st.divider()

st.header("📊 B-HVI 분석 결과")

result_left, result_right = st.columns(
    [1.4, 1]
)

with result_left:

    st.subheader("🏀 경기 장면 분석")

    st.image(
        to_rgb(result_image),
        use_container_width=True
    )

    st.caption(
        "A: 공격 선수 | D: 수비 선수 | "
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
        "각 점수는 해당 장면 내 상대적인 점수입니다."
    )


# ==========================================
# 28. 쉬운 결과 해석
# ==========================================

st.divider()

st.subheader("🧠 분석 결과 쉽게 이해하기")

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
    f"상대 개방도는 "
    f"{best_attacker['BHVI_attack']:.1f}점입니다."
)

st.error(
    f"🛡️ 전체 수비 영향력이 가장 높은 선수는 "
    f"ID {int(best_defender['defender'])}번입니다. "
    f"상대 영향력은 "
    f"{best_defender['BHVI_defense']:.1f}점입니다."
)

st.info(
    f"👀 오프볼 수비 영향력이 가장 높은 선수는 "
    f"ID {int(best_offball['defender'])}번입니다. "
    f"상대 영향력은 "
    f"{best_offball['BHVI_offball']:.1f}점입니다."
)

st.warning(
    "공격 공간 개방도는 실제 열린 면적의 비율이 아닙니다. "
    "수비 영향력도 실제 수비 성공률을 의미하지 않습니다."
)


# ==========================================
# 29. 상세 데이터
# ==========================================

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


# ==========================================
# 30. 결과 다운로드
# ==========================================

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


# ==========================================
# 31. 분석 안내
# ==========================================

with st.expander(
    "📖 B-HVI 분석 방법 및 주의사항"
):

    st.markdown(
        """
        ### 1. 선수 탐지

        YOLO11 모델을 이용하여 사람 후보를 탐지합니다.

        ### 2. 선수 선택

        AI 신뢰도가 높은 후보는 자동 선택됩니다.

        낮은 신뢰도 후보도 체크박스로 선택할 수 있습니다.

        ### 3. 정밀 탐지

        정밀 탐지 모드에서는 1280 해상도를 사용합니다.

        작은 선수 탐지를 개선할 가능성이 있지만
        실행 시간이 증가할 수 있습니다.

        ### 4. 팀 분류

        대표 선수의 유니폼 색상을 비교하여
        팀을 분류합니다.

        ### 5. 팀별 색상

        첫 번째 팀은 파란색으로 표시됩니다.

        두 번째 팀은 주황색으로 표시됩니다.

        팀이 지정되지 않은 AI 추천 후보는 노란색입니다.

        선택하지 않은 후보는 빨간색입니다.

        ### 6. 공격 공간 개방도

        공격수와 수비수 사이의 상대적 거리를
        기반으로 계산합니다.

        ### 7. 수비 영향력

        수비수가 공격수들과 얼마나 가까운지
        상대적으로 계산합니다.

        ### 8. 오프볼 수비

        공 소유 선수를 제외한 공격수들에 대한
        수비 영향력을 계산합니다.

        ### 9. 수비 범위

        수비 영향 반경을 타원으로 표시합니다.

        ### 10. 모델의 한계

        - 단일 프레임 기반 분석
        - 실제 코트 원근 보정 없음
        - 선수 이동 속도 미반영
        - 공 위치 자동 추적 없음
        - 실제 수비 성공률 예측 불가

        본 프로그램은 교육 및 탐구용 모델입니다.
        """
    )


st.caption(
    "B-HVI AI 8.9.1 | Basketball Spatial Analysis"
)
