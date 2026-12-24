import tempfile
import hashlib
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
# 2. YOLO 모델 불러오기
# ==========================================

@st.cache_resource(show_spinner=False)
def load_model():

    from ultralytics import YOLO

    model = YOLO("yolo11n.pt")

    return model


# ==========================================
# 3. 영상 프레임 추출
# ==========================================

def extract_frame(video_bytes, seconds, suffix=".mp4"):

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

        total_frames = cap.get(
            cv2.CAP_PROP_FRAME_COUNT
        )

        if fps > 0:

            duration = total_frames / fps

        else:

            duration = 0.0

        if duration > 0 and seconds >= duration:

            raise ValueError(
                f"분석 시점 {seconds:.1f}초가 "
                f"영상 길이 {duration:.1f}초를 초과했습니다."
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


# ==========================================
# 4. YOLO 선수 후보 탐지
# ==========================================

def detect_players(frame, confidence):

    model = load_model()

    results = model.predict(
        source=frame,
        classes=[0],
        conf=confidence,
        verbose=False
    )

    result = results[0]

    rows = []

    boxes = result.boxes.xyxy.cpu().numpy()

    for player_number, box in enumerate(
        boxes,
        start=1
    ):

        x1, y1, x2, y2 = map(float, box)

        foot_x = (x1 + x2) / 2

        foot_y = y2

        rows.append({
            "id": player_number,
            "team": "EXCLUDE",
            "foot_x": round(foot_x, 1),
            "foot_y": round(foot_y, 1)
        })

    columns = [
        "id",
        "team",
        "foot_x",
        "foot_y"
    ]

    return pd.DataFrame(
        rows,
        columns=columns
    )


# ==========================================
# 5. 선수 데이터 검증
# ==========================================

def validate_players(df):

    required_columns = [
        "id",
        "team",
        "foot_x",
        "foot_y"
    ]

    for column in required_columns:

        if column not in df.columns:

            raise ValueError(
                f"필수 열이 없습니다: {column}"
            )

    data = df[required_columns].copy()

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

    if data.isna().any().any():

        raise ValueError(
            "선수 데이터에 빈칸이 있습니다."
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


# ==========================================
# 6. B-HVI 점수 계산
# ==========================================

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
            "공격팀 선수를 지정하세요."
        )

    if defenders.empty:

        raise ValueError(
            "수비팀 선수를 지정하세요."
        )

    if handler not in attackers["id"].values:

        raise ValueError(
            "온볼 공격수는 공격팀 선수여야 합니다."
        )

    pairs = []

    # ======================================
    # 공격수와 수비수 사이 거리 계산
    # ======================================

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

    # ======================================
    # 공격 공간 점수
    # ======================================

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

    # ======================================
    # 전체 수비 영향력
    # ======================================

    defense_df = pair_df.groupby(
        "defender",
        as_index=False
    )["influence"].sum()

    defense_df = defense_df.rename(
        columns={
            "influence": "defensive_influence"
        }
    )

    # ======================================
    # 오프볼 수비 영향력
    # ======================================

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

    # ======================================
    # 수비 점수 정규화
    # ======================================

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


# ==========================================
# 7. 경기 화면 점수 표시
# ==========================================

def annotate(frame, df, attack_df, defense_df):

    image = frame.copy()

    attack_map = dict(
        zip(
            attack_df["attacker"],
            attack_df["BHVI_attack"]
        )
    )

    defense_map = dict(
        zip(
            defense_df["defender"],
            defense_df["BHVI_defense"]
        )
    )

    offball_map = dict(
        zip(
            defense_df["defender"],
            defense_df["BHVI_offball"]
        )
    )

    # ======================================
    # 반복문 문법 오류 수정
    # 특수문자 대신 일반 변수 이름 사용
    # ======================================

    valid_players = df[
        df["team"] != "EXCLUDE"
    ]

    for row_number, player in valid_players.iterrows():

        x = int(player["foot_x"])

        y = int(player["foot_y"])

        player_id = int(player["id"])

        is_attacker = player_id in attack_map

        if is_attacker:

            color = (255, 155, 35)

            score = attack_map[player_id]

            text = (
                f"A{player_id} "
                f"{score:.1f}"
            )

        else:

            color = (50, 100, 255)

            defense_score = defense_map[player_id]

            offball_score = offball_map[player_id]

            text = (
                f"D{player_id} "
                f"{defense_score:.1f} "
                f"OFF {offball_score:.1f}"
            )

        # 선수 위치 표시

        cv2.circle(
            image,
            (x, y),
            7,
            color,
            -1
        )

        font = cv2.FONT_HERSHEY_SIMPLEX

        font_scale = 0.48

        thickness = 1

        text_size, baseline = cv2.getTextSize(
            text,
            font,
            font_scale,
            thickness
        )

        text_width = text_size[0]

        text_height = text_size[1]

        # 화면 밖으로 글자가 나가지 않도록 보정

        text_x = max(
            3,
            min(
                x + 10,
                max(
                    3,
                    image.shape[1] - text_width - 5
                )
            )
        )

        text_y = max(
            text_height + 8,
            min(
                y - 17,
                image.shape[0] - 8
            )
        )

        # 글자 배경

        cv2.rectangle(
            image,
            (
                text_x - 3,
                text_y - text_height - 5
            ),
            (
                text_x + text_width + 4,
                text_y + 5
            ),
            (15, 15, 15),
            -1
        )

        # 점수 표시

        cv2.putText(
            image,
            text,
            (text_x, text_y),
            font,
            font_scale,
            (255, 255, 255),
            thickness,
            cv2.LINE_AA
        )

    return image


# ==========================================
# 8. 사이드바 분석 설정
# ==========================================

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

    st.info(
        "수비 영향력 함수\n\n"
        "I(d) = r / (d + r)\n\n"
        "실제 코트 거리 보정값이 아닌 "
        "실험용 거리 환산값을 사용합니다."
    )


# ==========================================
# 9. NBA 경기 영상 업로드
# ==========================================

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

# 새로운 영상이면 이전 데이터 초기화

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


# ==========================================
# 10. 영상 프레임 읽기
# ==========================================

try:

    video_suffix = Path(
        uploaded_video.name
    ).suffix.lower()

    frame, duration = extract_frame(
        video_bytes,
        analysis_seconds,
        video_suffix
    )

except Exception as error:

    st.error(str(error))

    st.stop()


st.caption(
    f"영상 길이: 약 {duration:.1f}초 | "
    f"분석 시점: {analysis_seconds:.1f}초"
)

rgb_frame = cv2.cvtColor(
    frame,
    cv2.COLOR_BGR2RGB
)

st.image(
    rgb_frame,
    caption="분석 장면",
    use_container_width=True
)


# ==========================================
# 11. 프레임 변경 확인
# ==========================================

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


# ==========================================
# 12. YOLO 자동 탐지
# ==========================================

if st.button(
    "🤖 YOLO 선수 후보 자동 탐지",
    type="primary"
):

    try:

        with st.spinner(
            "AI가 사람 후보를 탐지하고 있습니다..."
        ):

            detected_players = detect_players(
                frame,
                confidence
            )

        st.session_state[
            "candidates"
        ] = detected_players

        st.session_state.pop(
            "result",
            None
        )

        st.success(
            "탐지가 완료되었습니다. "
            "실제 선수의 팀을 지정하세요."
        )

    except Exception as error:

        st.error(
            f"YOLO 탐지 오류: {error}"
        )


# ==========================================
# 13. CSV 후보 좌표 불러오기
# ==========================================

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

            st.success(
                "CSV 데이터를 불러왔습니다."
            )

        except Exception as error:

            st.error(
                f"CSV 오류: {error}"
            )


# ==========================================
# 14. 선수 검증
# ==========================================

if "candidates" not in st.session_state:

    st.stop()


st.subheader("1. 선수 검증")

st.write(
    "실제 선수는 GSW 또는 NYK로 지정하고, "
    "심판과 관중은 EXCLUDE로 지정하세요."
)

editor_key = (
    "player_editor_"
    + hashlib.sha256(
        str(frame_key).encode("utf-8")
    ).hexdigest()[:16]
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


# ==========================================
# 15. 온볼 공격수 선택
# ==========================================

try:

    edited_players = validate_players(
        edited_players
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

    # ======================================
    # 16. B-HVI 계산 실행
    # ======================================

    if st.button(
        "📊 B-HVI 점수 계산",
        type="primary"
    ):

        if handler is None:

            st.error(
                "공격팀 선수를 지정하세요."
            )

        else:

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
                frame.copy()
            )

            st.success(
                "B-HVI 분석이 완료되었습니다!"
            )

except Exception as error:

    st.error(
        f"데이터 확인: {error}"
    )


# ==========================================
# 17. 분석 결과 대시보드
# ==========================================

if "result" in st.session_state:

    (
        attack_result,
        defense_result,
        pair_result,
        used_players,
        source_frame
    ) = st.session_state["result"]

    st.subheader(
        "2. B-HVI 점수 대시보드"
    )

    left_column, right_column = st.columns(2)

    # ======================================
    # 공격 공간 점수
    # ======================================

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

    # ======================================
    # 수비 영향력 점수
    # ======================================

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

    # ======================================
    # 18. 선수 간 거리 데이터
    # ======================================

    st.subheader(
        "3. 선수 간 거리 분석"
    )

    st.dataframe(
        pair_result,
        hide_index=True,
        use_container_width=True
    )

    # ======================================
    # 19. 경기 화면 시각화
    # ======================================

    st.subheader(
        "4. 경기 화면 시각화"
    )

    annotated_image = annotate(
        source_frame,
        used_players,
        attack_result,
        defense_result
    )

    annotated_rgb = cv2.cvtColor(
        annotated_image,
        cv2.COLOR_BGR2RGB
    )

    st.image(
        annotated_rgb,
        caption="B-HVI 선수별 점수",
        use_container_width=True
    )

    # ======================================
    # 20. 이미지 다운로드
    # ======================================

    image_success, image_buffer = cv2.imencode(
        ".png",
        annotated_image
    )

    if image_success:

        st.download_button(
            label="📥 분석 이미지 PNG 다운로드",
            data=image_buffer.tobytes(),
            file_name="BHVI_result.png",
            mime="image/png"
        )

    # ======================================
    # 21. CSV 다운로드
    # ======================================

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


# ==========================================
# 22. 프로그램 안내
# ==========================================

st.divider()

st.caption(
    "B-HVI AI 8.2 | "
    "농구 선수 위치 기반 공간·수비 영향력 실험 모델"
)

st.caption(
    "주의: 이 프로그램은 단일 영상 프레임의 "
    "픽셀 좌표를 기반으로 분석합니다. "
    "실제 선수의 경기력이나 정확한 코트 거리를 "
    "평가하는 프로그램이 아닙니다."
)
