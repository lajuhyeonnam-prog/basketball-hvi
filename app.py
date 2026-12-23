import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Rectangle

st.set_page_config(page_title="B-HVI 2.0", layout="wide")

st.title("🏀 B-HVI 농구 분석 시스템 2.0")
st.write("공통수학2 기반 농구 공간 및 수비 기여도 분석")

st.header("1. 농구 코트 좌표평면")

st.write("코트 크기: 가로 28m, 세로 15m")
st.write("파란색: 공격수 / 빨간색: 수비수")

players = pd.DataFrame({
"선수": ["O1","O2","O3","O4","O5","D1","D2","D3","D4","D5"],
"팀": ["공격","공격","공격","공격","공격","수비","수비","수비","수비","수비"],
"X": [5.0,8.0,12.0,17.0,21.0,6.0,9.0,13.0,18.0,22.0],
"Y": [4.0,10.0,7.0,11.0,4.0,5.0,9.0,8.0,10.0,5.0]
})

st.subheader("선수 좌표 입력")

edited = st.data_editor(
players,
hide_index=True,
disabled=["선수","팀"],
use_container_width=True
)

st.write("X는 028, Y는 015 범위로 입력하세요.")

radius = st.slider(
"수비 영향 반경(m)",
0.5,
4.0,
2.0
)

st.header("2. 코트 시각화")

fig, ax = plt.subplots(figsize=(12,7))

ax.set_xlim(0,28)
ax.set_ylim(0,15)
ax.set_aspect("equal")
ax.set_facecolor("#F5DEB3")

court = Rectangle(
(0,0),28,15,
fill=False,
edgecolor="black",
linewidth=2
)

ax.add_patch(court)

ax.plot([14,14],[0,15],color="black")
ax.add_patch(Circle((14,7.5),1.8,fill=False,color="black"))

ax.scatter(
edited["X"][:5],
edited["Y"][:5],
color="blue",
s=150,
label="Offense",
zorder=5
)

ax.scatter(
edited["X"][5:],
edited["Y"][5:],
color="red",
s=150,
label="Defense",
zorder=5
)

circles = [
ax.add_patch(
Circle(
(edited.iloc[i]["X"],edited.iloc[i]["Y"]),
radius,
color="red",
alpha=0.12
)
)
for i in range(5,10)
]

labels = [
ax.text(
edited.iloc[i]["X"]+0.2,
edited.iloc[i]["Y"]+0.2,
edited.iloc[i]["선수"],
fontsize=10
)
for i in range(10)
]

ax.set_xlabel("X (m)")
ax.set_ylabel("Y (m)")
ax.set_title("Basketball Court Position Analysis")
ax.grid(alpha=0.3)
ax.legend()

st.pyplot(fig)

st.header("3. 선수별 수비 압박 분석")

offense = edited.iloc[:5]
defense = edited.iloc[5:]

results = []

results = [
{
"공격 선수": offense.iloc[i]["선수"],
"최근접 수비 거리(m)": round(
min(
(
(offense.iloc[i]["X"]-defense.iloc[j]["X"])**2
+
(offense.iloc[i]["Y"]-defense.iloc[j]["Y"])**2
)**0.5
for j in range(5)
),2
)
}
for i in range(5)
]

result_df = pd.DataFrame(results)

result_df["압박 지수"] = (
1/(1+result_df["최근접 수비 거리(m)"])
).round(3)

result_df["공간 자유도"] = (
1-result_df["압박 지수"]
).round(3)

result_df["수비 영향 범위 안"] = (
result_df["최근접 수비 거리(m)"] <= radius
)

st.dataframe(result_df,use_container_width=True)

st.header("4. 팀 공간 분석")

average_freedom = result_df["공간 자유도"].mean()

average_pressure = result_df["압박 지수"].mean()

st.metric(
"평균 공간 자유도",
round(average_freedom,3)
)

st.metric(
"평균 수비 압박 지수",
round(average_pressure,3)
)

st.header("5. 공통수학2 수학적 원리")

st.subheader("평면좌표")

st.latex(r"d=\sqrt{(x_2-x_1)^2+(y_2-y_1)^2}")

st.subheader("원의 방정식")

st.latex(r"(x-a)^2+(y-b)^2=r^2")

st.subheader("유리함수")

st.latex(r"P(d)=\frac{1}{1+d}")

st.subheader("공간 자유도 함수")

st.latex(r"F(d)=1-\frac{1}{1+d}")

st.info("현재 압박 지수는 거리만 고려한 연구용 모델입니다.")

st.success("🏀 B-HVI 2.0 분석 완료!")
