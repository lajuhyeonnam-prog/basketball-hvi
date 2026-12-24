import streamlit as st
import streamlit.components.v1 as components
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Rectangle
from urllib.parse import urlparse, parse_qs

st.set_page_config(page_title="B-HVI 3.2", layout="wide")

st.title("🏀 B-HVI 3.2 NBA 분석 시스템")

st.write("공통수학2 기반 농구 숨은 기여도 분석")

st.header("1. NBA 경기 영상")

video_mode = st.radio(
"영상 입력 방식",
["유튜브 링크", "MP4 파일"]
)

youtube_url = st.text_input(
"유튜브 링크 입력",
placeholder="https://www.youtube.com/watch?v=..."
)

uploaded_video = st.file_uploader(
"MP4 영상 업로드",
type=["mp4"]
)

parsed_url = urlparse(youtube_url)

youtube_id = parse_qs(
parsed_url.query
).get("v", [""])[0]

short_id = parsed_url.path.strip("/").split("/")[-1]

youtube_id = youtube_id or short_id

valid_host = parsed_url.hostname in [
"youtube.com",
"www.youtube.com",
"m.youtube.com",
"youtu.be"
]

valid_id = (
len(youtube_id) == 11
and all(
c.isalnum() or c in "-_"
for c in youtube_id
)
)

youtube_id = (
youtube_id
if valid_host and valid_id
else ""
)

embed_url = (
"https://www.youtube.com/embed/"
+ youtube_id
)

show_youtube = (
video_mode == "유튜브 링크"
and bool(youtube_id)
)

show_mp4 = (
video_mode == "MP4 파일"
and uploaded_video is not None
)

youtube_player = (
components.iframe(
embed_url,
height=360
)
if show_youtube
else None
)

mp4_player = (
st.video(uploaded_video)
if show_mp4
else None
)

st.info(
"유튜브 링크 또는 MP4 영상을 선택하세요."
) if not show_youtube and not show_mp4 else None

st.warning(
"유튜브 영상은 재생용입니다. "
"선수 위치는 아래 좌표표에서 직접 입력합니다."
)

st.header("2. 농구 코트 좌표평면")

court_length = 28.65
court_width = 15.24

st.write("코트 크기: 28.65m × 15.24m")

st.write("공격수 5명과 수비수 5명의 위치를 입력하세요.")

players = pd.DataFrame({
"선수": [
"O1", "O2", "O3", "O4", "O5",
"D1", "D2", "D3", "D4", "D5"
],
"팀": [
"공격", "공격", "공격", "공격", "공격",
"수비", "수비", "수비", "수비", "수비"
],
"X": [
5.0, 8.0, 12.0, 17.0, 21.0,
6.0, 9.0, 13.0, 18.0, 22.0
],
"Y": [
4.0, 10.0, 7.0, 11.0, 4.0,
5.0, 9.0, 8.0, 10.0, 5.0
]
})

edited = st.data_editor(
players,
hide_index=True,
disabled=["선수", "팀"],
use_container_width=True
)

st.write("X: 028.65 / Y: 015.24")

radius = st.slider(
"수비 영향 반경(m)",
0.5,
4.0,
2.0
)

st.header("3. 농구 코트 시각화")

fig, ax = plt.subplots(figsize=(12, 7))

ax.set_xlim(0, court_length)
ax.set_ylim(0, court_width)
ax.set_aspect("equal")

ax.set_facecolor("#F5DEB3")

court = Rectangle(
(0, 0),
court_length,
court_width,
fill=False,
edgecolor="black",
linewidth=2
)

ax.add_patch(court)

ax.plot(
[court_length / 2, court_length / 2],
[0, court_width],
color="black"
)

center_circle = Circle(
(court_length / 2, court_width / 2),
1.8,
fill=False,
color="black"
)

ax.add_patch(center_circle)

offense = edited.iloc[:5]
defense = edited.iloc[5:]

ax.scatter(
offense["X"],
offense["Y"],
color="blue",
s=150,
label="Offense",
zorder=5
)

ax.scatter(
defense["X"],
defense["Y"],
color="red",
s=150,
label="Defense",
zorder=5
)

defense_circles = [
ax.add_patch(
Circle(
(defense.iloc[i]["X"], defense.iloc[i]["Y"]),
radius,
color="red",
alpha=0.12
)
)
for i in range(5)
]

player_labels = [
ax.text(
edited.iloc[i]["X"] + 0.2,
edited.iloc[i]["Y"] + 0.2,
edited.iloc[i]["선수"],
fontsize=10
)
for i in range(10)
]

ax.set_xlabel("X (m)")
ax.set_ylabel("Y (m)")
ax.set_title("B-HVI NBA Court Analysis")

ax.grid(alpha=0.3)
ax.legend()

st.pyplot(fig)

plt.close(fig)

st.header("4. 수비 압박 분석")

offense_xy = offense[["X", "Y"]].to_numpy()
defense_xy = defense[["X", "Y"]].to_numpy()

distances = np.linalg.norm(
offense_xy[:, None, :] - defense_xy[None, :, :],
axis=2
)

nearest = distances.min(axis=1)

results = pd.DataFrame({
"공격 선수": offense["선수"].values,
"최근접 수비 거리(m)": nearest.round(2)
})

results["압박 지수"] = (
1 / (1 + nearest)
).round(3)

results["공간 자유도"] = (
1 - results["압박 지수"]
).round(3)

results["수비 영향 범위 안"] = (
nearest <= radius
)

st.dataframe(
results,
hide_index=True,
use_container_width=True
)

st.header("5. 팀 공간 분석")

average_pressure = results["압박 지수"].mean()

average_freedom = results["공간 자유도"].mean()

st.metric(
"평균 수비 압박 지수",
round(average_pressure, 3)
)

st.metric(
"평균 공간 자유도",
round(average_freedom, 3)
)

st.header("6. 공통수학2 수학적 원리")

st.subheader("평면좌표")

st.latex(r"d=\sqrt{(x_2-x_1)^2+(y_2-y_1)^2}")

st.subheader("원의 방정식")

st.latex(r"(x-a)^2+(y-b)^2=r^2")

st.subheader("유리함수")

st.latex(r"P(d)=\frac{1}{1+d}")

st.subheader("공간 자유도")

st.latex(r"F(d)=1-\frac{1}{1+d}")

st.header("7. 분석 결과 다운로드")

csv_data = results.to_csv(
index=False
).encode("utf-8-sig")

st.download_button(
"분석 결과 CSV 다운로드",
data=csv_data,
file_name="BHVI_analysis.csv",
mime="text/csv"
)

st.info(
"현재 분석은 입력된 선수 좌표를 이용한 "
"연구용 수학 모델입니다."
)

st.success("🏀 B-HVI 3.2 분석 완료!")
