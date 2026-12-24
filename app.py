import tempfile
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import streamlit as st


# ==========================================
# 1. 웹앱 기본 설정
# ==========================================

st.set_page_config(
    page_title="B-HVI AI 8.2",
    page_icon="🏀",
    layout="wide"
)

st.title("🏀 B-HVI AI 8.2 | 통합 분석 웹앱")

st.caption(
    "세특용 실험 모델 · 한 장면의 상대적인 위치 기반 지표 · "
    "실제 경기력 평가가 아닙니다."
)


# ==========================================
# 2. YOLO 모델
# ==========================================

@st.cache_resource(show_spinner=False)
def load_model():

    from ultralytics import YOLO

    return YOLO("yolo11n.pt")


# ==========================================
# 3. 영상에서 프레임 추출
# ==========================================

def extract_frame(video_bytes, seconds):

    with tempfile.NamedTemporaryFile(
        suffix=".mp4",
        delete=False
    ) as f:

        f.write(video_bytes)
        path = f.name

    try:

        cap = cv2.VideoCapture(path)

        if not cap.isOpened():
            raise ValueError(
                "영상을 열 수 없습니다. "
                "MP4/H.264 형식을 확인하세요."
            )

        fps = cap.get(cv2.CAP_PROP_FPS)
        frames = cap.get(cv2.CAP_PROP_FRAME_COUNT)

        duration = frames / fps if fps > 0 else 0

        cap.set(
            cv2.CAP_PROP_POS_MSEC,
            max(0, seconds) * 1000
        )

        ok, frame = cap.read()

        cap.release()

        if not ok:
            raise ValueError(
                "선택한 시점에서 프레임을 읽지 못했습니다."
            )

        return frame, duration

    finally:

        Path(path).unlink(missing_ok=True)


# ==========================================
# 4. YOLO 사람 후보 탐지
# ==========================================

def detect(frame, conf):

    model = load_model()

    result = model.predict(
        source=frame,
        classes=[0],
        conf=conf,
        verbose=False
    )[0]

    rows = []

    for i, box in enumerate(
        result.boxes.xyxy.cpu().numpy(),
        1
    ):

        x1, y1, x2, y2 = map(float, box)

        rows.append({
            "id": i,
            "team": "EXCLUDE",
            "foot_x": round((x1 + x2) / 2, 1),
            "foot_y": round(y2, 1)
        })

    return pd.DataFrame(
        rows,
        columns=[
            "id",
            "team",
            "foot_x",
            "foot_y"
        ]
    )


# ==========================================
# 5. B-HVI 점수 계산
# ==========================================

def analyze(
    df,
    attack_team,
    handler,
    meters_per_pixel,
    radius
):

    valid = df[
        df.team.isin(["GSW", "NYK"])
    ].copy()

    if valid.id.duplicated().any():

        raise ValueError(
            "선수 ID가 중복됐습니다."
        )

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

    pairs = []

    for _, a in attackers.iterrows():

        for _, d in defenders.iterrows():

            dist = float(
                np.hypot(
                    a.foot_x - d.foot_x,
                    a.foot_y - d.foot_y
                ) * meters_per_pixel
            )

            influence = radius / (
                dist + radius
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
        dfs.defender.map(off).fillna(0)
    )

    # 점수 정규화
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
# 6. 경기 화면에 점수 표시
# ==========================================

def annotate(frame, df, atk, dfs):

    img = frame.copy()

    am = dict(
        zip(
            atk.attacker,
            atk.BHVI_attack
        )
    )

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

    for , p in df[
        df.team != "EXCLUDE"
    ].iterrows():

        x = int(p.foot_x)
        y = int(p.foot_y)

        pid = int(p.id)

        is_attack = pid in am

        if is_attack:

            color = (255, 155, 35)

            text = (
                f"A{pid} "
                f"{am[pid]:.1f}"
            )

        else:

            color = (50, 100, 255)

            text = (
                f"D{pid} "
                f"{dm[pid]:.1f} "
                f"OFF {om[pid]:.1f}"
            )

        cv2.circle(
            img,
            (x, y),
            7,
            color,
            -1
        )

        font = cv2.FONT_HERSHEY_SIMPLEX

        (w, h), _ = cv2.getTextSize(
            text,
            font,
            0.48,
            1
        )

        tx = max(
            0,
            min(
                x + 10,
                img.shape[1] - w - 10
            )
        )

        ty = max(
            h + 8,
            min(
                y - 17,
                img.shape[0] - 8
            )
        )

        cv2.rectangle(
            img,
            (tx - 3, ty - h - 5),
            (tx + w + 4, ty + 5),
            (15, 15, 15),
            -1
        )

        cv2.putText(
            img,
            text,
            (tx, ty),
            font,
            0.48,
            (255, 255, 255),
            1,
            cv2.LINE_AA
        )

    return img


# ==========================================
# 7. 사이드바 분석 설정
# ==========================================

with st.sidebar:

    st.header("분석 설정")

    sec = st.number_input(
        "분석 시점(초)",
        min_value=0.0,
        value=3.0,
        step=0.5
    )

    confidence = st.slider(
        "YOLO 탐지 신뢰도",
        0.1,
        0.9,
        0.3,
        0.05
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
        format="%.4f",
        help=(
            "실제 코트 거리 보정값이 아닙니다. "
            "원근 오차가 존재합니다."
        )
    )

    radius = st.number_input(
        "영향력 함수 상수 r (m)",
        min_value=0.1,
        value=1.05,
        step=0.05
    )

    st.info(
        "I(d) = r / (d + r)\n\n"
        "픽셀 거리의 간이 환산값을 사용합니다. "
        "실제 미터 단위의 정확도를 보장하지 않습니다."
    )


# ==========================================
# 8. NBA 영상 업로드
# ==========================================

upload = st.file_uploader(
    "NBA 경기 영상 MP4 업로드",
    type=[
        "mp4",
        "mov",
        "m4v"
    ]
)

if upload is None:

    st.info(
        "영상 업로드 후 자동 탐지를 실행하거나 "
        "선수 좌표 CSV를 불러오세요."
    )

    st.stop()


video_bytes = upload.getvalue()

try:

    frame, duration = extract_frame(
        video_bytes,
        sec
    )

except Exception as e:

    st.error(str(e))
    st.stop()


st.caption(
    f"영상 길이 약 {duration:.1f}초 · "
    f"선택 장면 {sec:.1f}초"
)

st.image(
    cv2.cvtColor(
        frame,
        cv2.COLOR_BGR2RGB
    ),
    caption="분석 장면",
    use_container_width=True
)


# ==========================================
# 9. YOLO 자동 탐지
# ==========================================

if st.button(
    "🤖 YOLO 사람 후보 자동 탐지",
    type="primary"
):

    try:

        with st.spinner(
            "사람 후보 탐지 중... "
            "최초 실행 시 모델 다운로드가 "
            "필요할 수 있습니다."
        ):

            st.session_state[
                "candidates"
            ] = detect(
                frame,
                confidence
            )

        st.success(
            "후보 탐지 완료. "
            "선수 10명을 골라 팀을 지정하세요."
        )

    except Exception as e:

        st.error(
            f"탐지 실패: {e}"
        )


# ==========================================
# 10. CSV 후보 데이터 불러오기
# ==========================================

csv_upload = st.file_uploader(
    "또는 후보 좌표 CSV 불러오기 "
    "(id,team,foot_x,foot_y)",
    type="csv"
)

if (
    csv_upload is not None
    and st.button("CSV 불러오기")
):

    try:

        df = pd.read_csv(
            csv_upload
        )

        if (
            "id" not in df.columns
            and "detection_id" in df.columns
        ):

            df = df.rename(
                columns={
                    "detection_id": "id"
                }
            )

        required = [
            "id",
            "team",
            "foot_x",
            "foot_y"
        ]

        if not set(required).issubset(
            df.columns
        ):

            raise ValueError(
                "필수 열: "
                "id, team, foot_x, foot_y"
            )

        st.session_state[
            "candidates"
        ] = df[required]

    except Exception as e:

        st.error(str(e))


# ==========================================
# 11. 선수 수동 검증
# ==========================================

if "candidates" not in st.session_state:

    st.stop()


st.subheader("1. 선수 검증")

st.write(
    "심판·관중은 EXCLUDE로 두고, "
    "실제 선수의 팀을 GSW 또는 NYK로 "
    "수정하세요."
)

edited = st.data_editor(
    st.session_state["candidates"],
    num_rows="dynamic",
    hide_index=True,
    use_container_width=True,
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


# ==========================================
# 12. 온볼 공격수 선택
# ==========================================

try:

    edited = edited.copy()

    for col in [
        "id",
        "foot_x",
        "foot_y"
    ]:

        edited[col] = pd.to_numeric(
            edited[col],
            errors="raise"
        )

    edited = edited.dropna(
        subset=[
            "id",
            "team",
            "foot_x",
            "foot_y"
        ]
    )

    ids = edited[
        edited.team == attack_team
    ].id.astype(int).tolist()

    if ids:

        handler = st.selectbox(
            "온볼 공격수 ID",
            ids
        )

    else:

        handler = None

    # ======================================
    # 13. B-HVI 계산 실행
    # ======================================

    if st.button(
        "📊 B-HVI 점수 계산",
        type="primary"
    ):

        if handler is None:

            st.error(
                "공격팀 선수를 한 명 이상 "
                "지정하세요."
            )

        else:

            a, d, p = analyze(
                edited,
                attack_team,
                handler,
                meters_per_pixel,
                radius
            )

            st.session_state[
                "result"
            ] = (
                a,
                d,
                p,
                edited.copy(),
                frame.copy()
            )

except Exception as e:

    st.error(
        f"데이터 확인: {e}"
    )


# ==========================================
# 14. 분석 결과 대시보드
# ==========================================

if "result" in st.session_state:

    a, d, p, used, source = (
        st.session_state["result"]
    )

    st.subheader(
        "2. 점수 대시보드"
    )

    left, right = st.columns(2)

    # 공격 점수
    with left:

        st.markdown(
            "공격 공간 점수"
        )

        st.bar_chart(
            a.set_index(
                "attacker"
            )["BHVI_attack"]
        )

        st.dataframe(
            a,
            hide_index=True
        )

    # 수비 점수
    with right:

        st.markdown(
            "전체·오프볼 수비 점수"
        )

        st.bar_chart(
            d.set_index(
                "defender"
            )[
                [
                    "BHVI_defense",
                    "BHVI_offball"
                ]
            ]
        )

        st.dataframe(
            d,
            hide_index=True
        )

    # ======================================
    # 15. 경기 화면 시각화
    # ======================================

    st.subheader(
        "3. 경기 화면 시각화"
    )

    image = annotate(
        source,
        used,
        a,
        d
    )

    st.image(
        cv2.cvtColor(
            image,
            cv2.COLOR_BGR2RGB
        ),
        use_container_width=True
    )

    # ======================================
    # 16. 이미지 다운로드
    # ======================================

    ok, buf = cv2.imencode(
        ".png",
        image
    )

    if ok:

        st.download_button(
            "📥 점수 표시 이미지 PNG",
            buf.tobytes(),
            "BHVI_result.png",
            "image/png"
        )

    # ======================================
    # 17. CSV 다운로드
    # ======================================

    for title, table in [
        ("공격 CSV", a),
        ("수비 CSV", d),
        ("선수 간 거리 CSV", p)
    ]:

        st.download_button(
            "📥 " + title,
            table.to_csv(
                index=False
            ).encode("utf-8-sig"),
            f"BHVI{title.split()[0]}.csv",
            "text/csv"
        )
