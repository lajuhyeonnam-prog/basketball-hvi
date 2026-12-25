import hashlib
import re
import tempfile
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import streamlit as st


# =====================================================
# 1. 기본 설정
# =====================================================

st.set_page_config(
    page_title="B-HVI AI 8.8.3",
    page_icon="🏀",
    layout="wide"
)

st.title("🏀 B-HVI AI 8.8.3")

st.caption(
    "교육·탐구용 단일 프레임 위치 분석. "
    "실제 코트 면적이나 경기력 평가가 아닙니다."
)


# =====================================================
# 2. NBA 팀 목록
# =====================================================

NBA = set(
    "ATL BOS BKN CHA CHI CLE DAL DEN DET "
    "GSW HOU IND LAC LAL MEM MIA MIL MIN "
    "NOP NYK OKC ORL PHI PHX POR SAC SAS "
    "TOR UTA WAS".split()
)


# =====================================================
# 3. YOLO 모델
# =====================================================

@st.cache_resource(show_spinner=False)
def load_model(name):

    from ultralytics import YOLO

    return YOLO(name)


# =====================================================
# 4. 영상 프레임 추출
# =====================================================

def video_frame(data, seconds):

    with tempfile.NamedTemporaryFile(
        suffix=".mp4",
        delete=False
    ) as f:

        f.write(data)
        name = f.name

    cap = None

    try:

        cap = cv2.VideoCapture(name)

        if not cap.isOpened():

            raise ValueError(
                "영상 파일을 열 수 없습니다. "
                "MP4/H.264 형식을 사용해 주세요."
            )

        fps = cap.get(
            cv2.CAP_PROP_FPS
        )

        count = cap.get(
            cv2.CAP_PROP_FRAME_COUNT
        )

        duration = (
            count / fps
            if fps > 0
            else 0.0
        )

        cap.set(
            cv2.CAP_PROP_POS_MSEC,
            max(
                0.0,
                float(seconds)
            ) * 1000
        )

        ok, frame = cap.read()

        if not ok:

            raise ValueError(
                "선택한 시간의 프레임을 "
                "읽지 못했습니다."
            )

        return frame, duration

    finally:

        if cap is not None:
            cap.release()

        Path(name).unlink(
            missing_ok=True
        )


# =====================================================
# 5. 영상 길이
# =====================================================

def duration_of(data):

    , duration = video_frame(
        data,
        0
    )

    return duration


# =====================================================
# 6. OCR 팀 이름 인식
# =====================================================

def ocr_teams(frame):

    try:

        import pytesseract

        h = frame.shape[0]

        crop = frame[
            int(h * 0.45):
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

        for token in re.findall(
            r"[A-Z]{2,4}",
            text
        ):

            if token in NBA:

                if token not in found:
                    found.append(token)

        return found[:2]

    except Exception:

        return []


# =====================================================
# 7. AI 선수 탐지
# =====================================================

def detect(
    frame,
    model_name,
    conf,
    imgsz
):

    prediction = load_model(
        model_name
    ).predict(
        source=frame,
        classes=[0],
        conf=conf,
        imgsz=imgsz,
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

    for pid, i in enumerate(
        np.argsort(-scores),
        start=1
    ):

        x1, y1, x2, y2 = map(
            float,
            boxes[i]
        )

        rows.append({
            "id": pid,
            "team": "EXCLUDE",
            "confidence": float(scores[i]),
            "x1": x1,
            "y1": y1,
            "x2": x2,
            "y2": y2,
            "foot_x": (x1 + x2) / 2,
            "foot_y": y2
        })

    return pd.DataFrame(rows)


# =====================================================
# 8. 유니폼 색상 추출
# =====================================================

def uniform_color(frame, row):

    h, w = frame.shape[:2]

    x1 = max(
        0,
        int(row.x1)
    )

    y1 = max(
        0,
        int(row.y1)
    )

    x2 = min(
        w,
        int(row.x2)
    )

    y2 = min(
        h,
        int(row.y2)
    )

    bw = x2 - x1
    bh = y2 - y1

    if bw < 4 or bh < 4:
        return None

    crop = frame[
        y1 + int(bh * 0.20):
        y1 + int(bh * 0.48),

        x1 + int(bw * 0.30):
        x1 + int(bw * 0.70)
    ]

    if crop.size == 0:
        return None

    lab = cv2.cvtColor(
        crop,
        cv2.COLOR_BGR2LAB
    )

    return np.median(
        lab.reshape(-1, 3),
        axis=0
    )


# =====================================================
# 9. 유니폼 자동 팀 분류
# =====================================================

def auto_teams(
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
            "두 팀의 대표 선수 ID를 "
            "다르게 선택하세요."
        )

    a = result[
        result.id == seed1
    ].iloc[0]

    b = result[
        result.id == seed2
    ].iloc[0]

    c1 = uniform_color(
        frame,
        a
    )

    c2 = uniform_color(
        frame,
        b
    )

    if c1 is None or c2 is None:

        raise ValueError(
            "유니폼 색상을 추출하지 못했습니다."
        )

    separation = np.linalg.norm(
        c1 - c2
    )

    if separation < 12:

        raise ValueError(
            "대표 유니폼 색상을 구분하기 어렵습니다. "
            "다른 선수를 선택하세요."
        )

    for idx, row in result.iterrows():

        c = uniform_color(
            frame,
            row
        )

        if c is None:
            continue

        d1 = np.linalg.norm(
            c - c1
        )

        d2 = np.linalg.norm(
            c - c2
        )

        if d1 < d2:

            result.at[
                idx,
                "team"
            ] = team1

        else:

            result.at[
                idx,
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

    return result


# =====================================================
# 10. B-HVI 점수 계산
# =====================================================

def analyze(
    df,
    attack_team,
    handler,
    scale,
    radius
):

    valid = df[
        df.team != "EXCLUDE"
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
            "공 소유 선수는 "
            "공격팀 선수여야 합니다."
        )

    pairs = []

    # 문법 오류 수정 완료
    for , a in attackers.iterrows():

        for , d in defenders.iterrows():

            dist = float(
                np.hypot(
                    a.foot_x - d.foot_x,
                    a.foot_y - d.foot_y
                ) * scale
            )

            influence = (
                radius /
                (dist + radius)
            )

            pairs.append({
                "attacker": int(a.id),
                "defender": int(d.id),
                "distance_m_proxy": dist,
                "influence": influence
            })

    pair = pd.DataFrame(pairs)

    # 공격 공간 점수
    atk = pair.groupby(
        "attacker",
        as_index=False
    ).influence.sum()

    atk = atk.rename(
        columns={
            "influence": "pressure"
        }
    )

    atk["space_score"] = (
        1 / (1 + atk.pressure)
    )

    atk["BHVI_attack"] = (
        100
        * atk.space_score
        / atk.space_score.max()
    )

    # 전체 수비 영향력
    dfs = pair.groupby(
        "defender",
        as_index=False
    ).influence.sum()

    dfs = dfs.rename(
        columns={
            "influence": "defensive_influence"
        }
    )

    # 오프볼 수비 영향력
    off = pair[
        pair.attacker != handler
    ].groupby(
        "defender"
    ).influence.sum()

    dfs["offball_influence"] = (
        dfs.defender
        .map(off)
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
                100
                * dfs[raw]
                / maximum
            )

        else:

            dfs[score] = 0.0

    return (
        atk.round(2),
        dfs.round(2),
        pair.round(3)
    )


# =====================================================
# 11. 선수 ID 및 분석 결과 표시
# =====================================================

def draw(
    frame,
    df,
    atk=None,
    dfs=None,
    attack_team=None,
    show_radius=False,
    radius=2.0,
    scale=0.02
):

    img = frame.copy()

    h, w = img.shape[:2]

    if (
        atk is not None
        and dfs is not None
        and show_radius
    ):

        overlay = img.copy()

        rp = min(
            max(
                1,
                int(radius / scale)
            ),
            max(h, w)
        )

        for , p in df.iterrows():

            if p.team not in (
                "EXCLUDE",
                attack_team
            ):

                cv2.ellipse(
                    overlay,
                    (
                        int(p.foot_x),
                        int(p.foot_y)
                    ),
                    (
                        rp,
                        max(
                            1,
                            int(rp * 0.45)
                        )
                    ),
                    0,
                    0,
                    360,
                    (0, 80, 255),
                    -1
                )

        img = cv2.addWeighted(
            overlay,
            0.22,
            img,
            0.78,
            0
        )

    if atk is not None:

        am = dict(
            zip(
                atk.attacker,
                atk.BHVI_attack
            )
        )

    else:

        am = {}

    if dfs is not None:

        dm = dict(
            zip(
                dfs.defender,
                dfs.BHVI_defense
            )
        )

        om = dict(
            zip(
                dfs.defender,
                dfs.BHVI_offball
            )
        )

    else:

        dm = {}
        om = {}

    for , p in df.iterrows():

        pid = int(p.id)

        if atk is None:

            if p.team == "EXCLUDE":

                color = (130, 130, 130)

            else:

                color = (0, 220, 80)

            cv2.rectangle(
                img,
                (
                    int(p.x1),
                    int(p.y1)
                ),
                (
                    int(p.x2),
                    int(p.y2)
                ),
                color,
                2
            )

            label = (
                f"ID {pid} "
                f"{p.confidence:.2f}"
            )

            x = int(p.x1)
            y = max(
                20,
                int(p.y1) - 6
            )

        else:

            if p.team == "EXCLUDE":
                continue

            if p.team == attack_team:

                color = (255, 180, 30)

                label = (
                    f"A{pid} OPEN "
                    f"{am.get(pid, 0):.1f}"
                )

            else:

                color = (40, 90, 255)

                label = (
                    f"D{pid} "
                    f"{dm.get(pid, 0):.1f} "
                    f"OFF {om.get(pid, 0):.1f}"
                )

            x = int(p.foot_x)
            y = int(p.foot_y)

            cv2.circle(
                img,
                (x, y),
                7,
                color,
                -1
            )

        font = cv2.FONT_HERSHEY_SIMPLEX

        (tw, th), _ = cv2.getTextSize(
            label,
            font,
            0.48,
            1
        )

        x = max(
            0,
            min(
                x,
                max(0, w - tw - 6)
            )
        )

        y = max(
            th + 5,
            min(
                y - 12,
                h - 5
            )
        )

        cv2.rectangle(
            img,
            (
                x,
                y - th - 4
            ),
            (
                min(w - 1, x + tw + 4),
                min(h - 1, y + 4)
            ),
            (20, 20, 20),
            -1
        )

        cv2.putText(
            img,
            label,
            (x, y),
            font,
            0.48,
            color,
            1,
            cv2.LINE_AA
        )

    return img


# =====================================================
# 12. 이미지 변환
# =====================================================

def rgb(img):

    return cv2.cvtColor(
        img,
        cv2.COLOR_BGR2RGB
    )


def png_bytes(img):

    ok, buf = cv2.imencode(
        ".png",
        img
    )

    if not ok:

        raise ValueError(
            "이미지 저장 실패"
        )

    return buf.tobytes()


# =====================================================
# 13. 사이드바 설정
# =====================================================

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

    conf = st.slider(
        "최소 탐지 신뢰도",
        0.05,
        0.80,
        0.15,
        0.05
    )

    imgsz = st.select_slider(
        "분석 해상도",
        [
            640,
            768,
            960,
            1280
        ],
        value=960
    )

    st.header("📏 분석 설정")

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
        0.5,
        5.0,
        2.0,
        0.1
    )

    show_radius = st.checkbox(
        "수비 범위 표시",
        value=True
    )


# =====================================================
# 14. 영상 업로드
# =====================================================

uploaded = st.file_uploader(
    "🎬 농구 영상 업로드",
    type=[
        "mp4",
        "mov",
        "m4v"
    ]
)

if uploaded is None:

    st.info(
        "영상을 업로드해 주세요."
    )

    st.stop()


data = uploaded.getvalue()

video_id = hashlib.sha256(
    data
).hexdigest()[:12]


try:

    duration = duration_of(data)

except Exception as e:

    st.error(str(e))
    st.stop()


if duration <= 0:

    st.error(
        "영상 길이를 읽지 못했습니다."
    )

    st.stop()


# =====================================================
# 15. 영상 재생 및 시간 선택
# =====================================================

left, right = st.columns(
    [1.3, 1]
)

with left:

    st.video(data)

with right:

    seconds = st.slider(
        "⏱️ 분석할 시간(초)",
        min_value=0.0,
        max_value=max(
            0.1,
            float(duration) - 0.1
        ),
        value=0.0,
        step=0.1
    )

    st.caption(
        "영상 재생 위치와 분석 시간 슬라이더는 "
        "자동 동기화되지 않습니다."
    )


try:

    frame, _ = video_frame(
        data,
        seconds
    )

except Exception as e:

    st.error(str(e))
    st.stop()


# =====================================================
# 16. OCR 팀 설정
# =====================================================

frame_id = (
    video_id,
    round(seconds, 1)
)

if st.session_state.get(
    "ocr_id"
) != frame_id:

    st.session_state.ocr_id = frame_id

    st.session_state.ocr_names = (
        ocr_teams(frame)
    )


found = st.session_state.ocr_names

st.subheader("🏀 팀 설정")

st.caption(
    "OCR 인식 후보: "
    + (
        ", ".join(found)
        if found
        else "없음. 직접 입력해 주세요."
    )
)


c1, c2 = st.columns(2)

with c1:

    team1 = st.text_input(
        "첫 번째 팀",
        value=(
            found[0]
            if len(found) > 0
            else "TEAM_A"
        ),
        key=f"t1{frame_id}"
    ).strip().upper()

with c2:

    team2 = st.text_input(
        "두 번째 팀",
        value=(
            found[1]
            if len(found) > 1
            else "TEAM_B"
        ),
        key=f"t2{frame_id}"
    ).strip().upper()


if (
    not team1
    or not team2
    or team1 == team2
):

    st.warning(
        "서로 다른 팀 이름 두 개를 "
        "입력해 주세요."
    )

    st.stop()


# =====================================================
# 17. AI 선수 탐지
# =====================================================

settings_id = (
    frame_id,
    model_name,
    conf,
    imgsz
)

if st.session_state.get(
    "settings_id"
) != settings_id:

    st.session_state.settings_id = (
        settings_id
    )

    st.session_state.players = None

    st.session_state.editor_version = (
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
            "선수 후보 탐지 중..."
        ):

            st.session_state.players = detect(
                frame,
                model_name,
                conf,
                imgsz
            )

            st.session_state.editor_version += 1

    except Exception as e:

        st.error(
            f"탐지 실패: {e}"
        )


players = st.session_state.players

if players is None:

    st.image(
        rgb(frame),
        use_container_width=True
    )

    st.stop()


if players.empty:

    st.warning(
        "사람 후보를 찾지 못했습니다. "
        "신뢰도를 낮춰 보세요."
    )

    st.stop()


# =====================================================
# 18. 유니폼 자동 팀 분류
# =====================================================

st.subheader(
    "👕 대표 선수 유니폼 자동 분류"
)

ids = (
    players.id
    .astype(int)
    .tolist()
)

s1, s2, sb = st.columns(3)

with s1:

    seed1 = st.selectbox(
        f"{team1} 대표 ID",
        ids
    )

with s2:

    seed2 = st.selectbox(
        f"{team2} 대표 ID",
        ids,
        index=min(
            1,
            len(ids) - 1
        )
    )

with sb:

    auto = st.button(
        "🎨 유니폼 자동 분류"
    )


if auto:

    try:

        players = auto_teams(
            frame,
            players,
            team1,
            team2,
            seed1,
            seed2
        )

        st.session_state.players = players

        st.session_state.editor_version += 1

        st.success(
            "자동 분류 완료. "
            "아래에서 결과를 확인하고 수정하세요."
        )

    except Exception as e:

        st.warning(str(e))


# =====================================================
# 19. 선수 ID 및 팀 수동 지정
# =====================================================

left, right = st.columns(
    [1.4, 1]
)

with left:

    st.subheader("📸 후보 ID")

    st.image(
        rgb(
            draw(
                frame,
                players
            )
        ),
        use_container_width=True
    )


with right:

    st.subheader("📝 선수 팀 지정")

    st.caption(
        "낮은 신뢰도 후보도 ID를 보고 "
        "팀으로 지정할 수 있습니다. "
        "EXCLUDE는 제외입니다."
    )

    edited = st.data_editor(
        players[
            [
                "id",
                "team",
                "confidence"
            ]
        ],
        hide_index=True,
        use_container_width=True,
        disabled=[
            "id",
            "confidence"
        ],
        column_config={
            "team": st.column_config.SelectboxColumn(
                "팀",
                options=[
                    "EXCLUDE",
                    team1,
                    team2
                ],
                required=True
            )
        },
        key=(
            f"editor"
            f"{st.session_state.editor_version}"
            f"{team1}{team2}"
        )
    )

    mapping = dict(
        zip(
            edited.id.astype(int),
            edited.team
        )
    )

    players = players.copy()

    players["team"] = (
        players.id
        .map(mapping)
        .fillna("EXCLUDE")
    )

    st.session_state.players = players

    st.metric(
        "선택된 선수",
        int(
            (
                players.team != "EXCLUDE"
            ).sum()
        )
    )


# =====================================================
# 20. 공격팀 및 공 소유 선수
# =====================================================

st.divider()

a, b = st.columns(2)

with a:

    # selectbox horizontal 오류 수정
    attack_team = st.radio(
        "🏀 현재 공격팀",
        [
            team1,
            team2
        ],
        horizontal=True
    )


attackers = players[
    players.team == attack_team
]

if attackers.empty:

    st.warning(
        "공격팀 선수를 지정해 주세요."
    )

    st.stop()


with b:

    handler = st.selectbox(
        "공 소유 선수 ID",
        attackers.id
        .astype(int)
        .tolist()
    )


defenders = players[
    (players.team != "EXCLUDE")
    & (players.team != attack_team)
]

if defenders.empty:

    st.warning(
        "수비팀 선수를 지정해 주세요."
    )

    st.stop()


# =====================================================
# 21. B-HVI 분석 실행
# =====================================================

try:

    atk, dfs, pair = analyze(
        players,
        attack_team,
        handler,
        scale,
        radius
    )

    result = draw(
        frame,
        players,
        atk,
        dfs,
        attack_team,
        show_radius,
        radius,
        scale
    )

except Exception as e:

    st.error(
        f"분석 실패: {e}"
    )

    st.stop()


# =====================================================
# 22. 결과 대시보드
# =====================================================

st.header("📊 B-HVI 결과")

left, right = st.columns(
    [1.4, 1]
)

with left:

    st.image(
        rgb(result),
        use_container_width=True
    )

    st.caption(
        "A: 공격 개방도 | "
        "D: 수비 영향력 | "
        "OFF: 오프볼 영향력"
    )


with right:

    st.metric(
        "🟦 평균 공격 개방도",
        f"{atk.BHVI_attack.mean():.1f} / 100"
    )

    st.metric(
        "🟥 평균 수비 영향력",
        f"{dfs.BHVI_defense.mean():.1f} / 100"
    )

    st.metric(
        "🟧 평균 오프볼 영향력",
        f"{dfs.BHVI_offball.mean():.1f} / 100"
    )

    best_attacker = int(
        atk.loc[
            atk.BHVI_attack.idxmax(),
            "attacker"
        ]
    )

    best_defender = int(
        dfs.loc[
            dfs.BHVI_defense.idxmax(),
            "defender"
        ]
    )

    st.success(
        f"가장 열린 공격수: ID {best_attacker}"
    )

    st.info(
        f"수비 영향력이 가장 높은 선수: "
        f"ID {best_defender}"
    )

    st.caption(
        "점수 100은 해당 장면 내 상대적 최고값이며 "
        "실제 열린 면적 100%가 아닙니다."
    )


# =====================================================
# 23. 상세 분석 데이터
# =====================================================

t1, t2, t3 = st.tabs(
    [
        "🏀 공격",
        "🛡️ 수비",
        "📏 거리"
    ]
)

with t1:

    st.dataframe(
        atk,
        use_container_width=True,
        hide_index=True
    )

with t2:

    st.dataframe(
        dfs,
        use_container_width=True,
        hide_index=True
    )

with t3:

    st.dataframe(
        pair,
        use_container_width=True,
        hide_index=True
    )


# =====================================================
# 24. 다운로드
# =====================================================

d1, d2, d3 = st.columns(3)

with d1:

    st.download_button(
        "🖼️ 분석 이미지",
        data=png_bytes(result),
        file_name="BHVI_analysis.png",
        mime="image/png"
    )

with d2:

    st.download_button(
        "📊 공격 CSV",
        data=atk.to_csv(
            index=False
        ).encode("utf-8-sig"),
        file_name="BHVI_attack.csv",
        mime="text/csv"
    )

with d3:

    st.download_button(
        "🛡️ 수비 CSV",
        data=dfs.to_csv(
            index=False
        ).encode("utf-8-sig"),
        file_name="BHVI_defense.csv",
        mime="text/csv"
    )


# =====================================================
# 25. 안내
# =====================================================

with st.expander("📖 B-HVI 분석 안내"):

    st.markdown(
        """
        ### 선수 탐지
        YOLO11 모델로 사람 후보를 탐지합니다.

        ### 팀 분류
        대표 선수의 상체 유니폼 색상을 비교합니다.
        자동 분류가 틀리면 직접 수정할 수 있습니다.

        ### 공격 공간 개방도
        수비수와의 상대적 거리를 바탕으로 계산합니다.

        ### 수비 영향력
        수비수가 공격수들과 얼마나 가까운지 계산합니다.

        ### 오프볼 수비
        공 소유 선수를 제외한 공격수들에 대한
        수비 영향력을 계산합니다.

        ### 모델의 한계
        - 단일 프레임 분석
        - 실제 코트 원근 보정 없음
        - 선수 이동 속도 미반영
        - 공 위치 자동 추적 없음
        - 실제 수비 성공률 예측 불가

        본 프로그램은 교육 및 탐구용 실험 모델입니다.
        """
    )


st.caption(
    "B-HVI AI 8.8.3 | Basketball Spatial Analysis"
)
