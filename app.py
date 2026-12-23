import streamlit as st 
import math 

st.set_page_config(page_title="B-HVI 농구 분석", layout="wide") 

st.title("🏀 B-HVI 농구 분석 시스템") 
st.write("공통수학2 기반 농구 숨은 기여도 분석 프로그램") 

st.header("1. 선수 좌표 입력") 

st.subheader("공격수 위치") 
x1 = st.number_input("공격수 X좌표", value=5.0) 
y1 = st.number_input("공격수 Y좌표", value=7.0) 

st.subheader("수비수 위치") 
x2 = st.number_input("수비수 X좌표", value=6.0) 
y2 = st.number_input("수비수 Y좌표", value=8.0) 

st.header("2. 선수 사이 거리") 

distance = math.sqrt((x2-x1)**2 + (y2-y1)**2) 

st.metric("선수 사이 거리", str(round(distance, 2)) + " m") 

st.header("3. 수비 압박 지수") 

pressure = 1 / (1 + distance) 

st.metric("수비 압박 지수", round(pressure, 3)) 

st.header("4. 수비 영향 범위") 

radius = st.slider("수비 영향 반경(m)", 0.5, 5.0, 2.0) 

inside = distance <= radius 

st.write("수비 영향 범위 안에 있는가?", inside) 

st.header("5. 공간 자유도") 

freedom = 1 - pressure 

st.metric("공간 자유도", round(freedom, 3)) 

st.header("6. 공통수학2 수학 공식") 

st.subheader("평면좌표와 두 점 사이의 거리") 
st.latex(r"d=\sqrt{(x_2-x_1)^2+(y_2-y_1)^2}") 

st.subheader("원의 방정식") 
st.latex(r"(x-a)^2+(y-b)^2=r^2") 

st.subheader("유리함수를 활용한 압박 지수") 
st.latex(r"P(d)=\frac{1}{1+d}") 

st.header("7. 분석 결과 정리") 

st.write("선수 사이 거리:", round(distance, 2), "m") 
st.write("수비 압박 지수:", round(pressure, 3)) 
st.write("공간 자유도:", round(freedom, 3)) 
st.write("수비 영향 범위 포함 여부:", inside) 

st.success("🏀 B-HVI 농구 분석 완료!") 
