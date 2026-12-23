import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import cv2
import tempfile
import os

st.set_page_config(page_title="B-HVI 3.0", layout="wide")

st.title("🏀 B-HVI 3.0 NBA 영상 분석 시스템")
st.write("공통수학2 기반 농구 공간 및 수비 기여도 분석")

st.header("1. NBA 경기 영상 업로드")

video = st.file_uploader(
    "NBA 경기 영상을 업로드하세요",
    type=["mp4"]
)

frame = None

if video is not None:
    st.video(video)
    video_bytes = video.getvalue()
    temp = tempfile.NamedTemporaryFile(
        delete=False,
        suffix=".mp4"
    )
    temp.write(video_bytes)
    temp.close()

    cap = cv2.VideoCapture(temp.name)
    fps = cap.get(cv2.CAP_PROP_FPS)
    total = cap.get(cv2.CAP_PROP_FRAME_COUNT)

    duration = total / fps if fps > 0 else 0

    st.write("영상 길이:", round(duration, 2), "초")

    selected_time = st.slider(
        "분석할 시간 선택(초)",
        0.0,
        float(max(duration, 0.1)),
        0.0,
        0.1
    )

    cap.set(
        cv2.CAP_PROP_POS_MSEC,
        selected_time * 1000
    )

    success, image = cap.read()

    if success:
        frame = cv2.cvtColor(
            image,
            cv2.COLOR_BGR2RGB
        )
        st.image(frame, caption="선택한 경기 장면")

    cap.release()
    os.unlink(temp.name)

st.header("2. 코트 좌표 보정")

st.write("영상 속 코트 기준점 4개의 픽셀 좌표를 입력하세요.")
st.write("기준점은 실제 코트에서의 위치도 알아야 합니다.")

court_length = st.number_input(
    "코트 길이(m)",
    value=28.65
)

court_width = st.number_input(
    "코트 폭(m)",
    value=15.24
)

calibration = pd.DataFrame({
    "기준점": ["A", "B", "C", "D"],
    "픽셀 X": [100.0, 900.0, 900.0, 100.0],
    "픽셀 Y": [100.0, 100.0, 550.0, 550.0],
    "실제 X": [0.0, court_length, court_length, 0.0],
    "실제 Y": [0.0, 0.0, court_width, court_width]
})

calibration = st.data_editor(
    calibration,
    hide_index=True,
    disabled=["기준점"],
    use_container_width=True
)

source = calibration[
    ["픽셀 X", "픽셀 Y"]
].to_numpy(dtype=np.float32)

target = calibration[
    ["실제 X", "실제 Y"]
].to_numpy(dtype=np.float32)

H = cv2.getPerspectiveTransform(source, target)

st.header("3. 선수 위치 입력")

st.write("영상에서 선수의 발 위치를 픽셀 좌표로 입력하세요.")

players = pd.DataFrame({
    "선수": [
        "O1", "O2", "O3", "O4", "O5",
        "D1", "D2", "D3", "D4", "D5"
    ],
    "팀": [
        "공격", "공격", "공격", "공격", "공격",
        "수비", "수비", "수비", "수비", "수비"
    ],
    "픽셀 X": [
        200.0, 350.0, 500.0, 650.0, 800.0,
        230.0, 380.0, 530.0, 680.0, 830.0
    ],
    "픽셀 Y": [
        250.0, 300.0, 350.0, 400.0, 450.0,
        270.0, 320.0, 370.0, 420.0, 470.0
    ]
})

players = st.data_editor(
    players,
    hide_index=True,
    disabled=["선수", "팀"],
    use_container_width=True
)

pixel_positions = players[
    ["픽셀 X", "픽셀 Y"]
].to_numpy(dtype=np.float32)

pixel_positions = pixel_positions.reshape(-1, 1, 2)

real_positions = cv2.perspectiveTransform(
    pixel_positions,
    H
)

real_positions = real_positions.reshape(-1, 2)

players["X"] = real_positions[:, 0]
players["Y"] = real_positions[:, 1]

st.header("4. 실제 코트 좌표")

st.dataframe(
    players[["선수", "팀", "X", "Y"]],
    use_container_width=True
)

st.header("5. 농구 코트 시각화")

radius = st.slider(
    "수비 영향 반경(m)",
    0.5,
    4.0,
    2.0
)

fig, ax = plt.subplots(figsize=(12, 7))

ax.set_xlim(0, court_length)
ax.set_ylim(0, court_width)
ax.set_aspect("equal")
ax.set_facecolor("#F5DEB3")

ax.plot(
    [court_length / 2, court_length / 2],
    [0, court_width],
    color="black"
)

for i in range(10):
    x = players.iloc[i]["X"]
    y = players.iloc[i]["Y"]
    name = players.iloc[i]["선수"]
    color = "blue" if i < 5 else "red"

    ax.scatter(x, y, color=color, s=150)
    ax.text(x + 0.2, y + 0.2, name)

    if i >= 5:
        circle = plt.Circle(
            (x, y),
            radius,
            color="red",
            alpha=0.12
        )
        ax.add_patch(circle)

ax.set_xlabel("X (m)")
ax.set_ylabel("Y (m)")
ax.set_title("NBA Court Position Analysis")
ax.grid(alpha=0.3)

st.pyplot(fig)

st.header("6. 선수별 수비 압박 분석")

offense = real_positions[:5]
defense = real_positions[5:]

distances = np.linalg.norm(
    offense[:, None, :] - defense[None, :, :],
    axis=2
)

nearest = distances.min(axis=1)

results = pd.DataFrame({
    "공격 선수": ["O1", "O2", "O3", "O4", "O5"],
    "최근접 수비 거리(m)": nearest.round(2)
})

results["압박 지수"] = (
    1 / (1 + results["최근접 수비 거리(m)"])
).round(3)

results["공간 자유도"] = (
    1 - results["압박 지수"]
).round(3)

st.dataframe(results, use_container_width=True)

st.header("7. 공통수학2 수학적 원리")

st.subheader("평면좌표")
st.latex(r"d=\sqrt{(x_2-x_1)^2+(y_2-y_1)^2}")

st.subheader("원의 방정식")
st.latex(r"(x-a)^2+(y-b)^2=r^2")

st.subheader("유리함수")
st.latex(r"P(d)=\frac{1}{1+d}")

st.subheader("공간 자유도")
st.latex(r"F(d)=1-\frac{1}{1+d}")

st.info(
    "현재 좌표와 압박 지수는 수동 입력을 바탕으로 계산한 연구용 결과입니다."
)

st.success("🏀 B-HVI 3.0 분석 완료!")
