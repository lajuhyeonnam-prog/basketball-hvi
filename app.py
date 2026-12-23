import streamlit as st 

 st.title("🏀 B-HVI 농구 분석 시스템") 
 st.set_page_config( 
 page_title="B-HVI 농구 분석", 
 layout="wide" 
 ) 

 st.title("🏀 B-HVI 농구 분석 시스템") 

 st.write("공통수학2 기반 농구 숨은 기여도 분석") 

 st.header("📐 선수 좌표 분석") 

 st.subheader("공격수 위치") 

 x1 = st.number_input( 
 "공격수 X좌표", 
 value=5.0 
 ) 

 y1 = st.number_input( 
 "공격수 Y좌표", 
 value=7.0 
 ) 

 st.subheader("수비수 위치") 

 x2 = st.number_input( 
 "수비수 X좌표", 
 value=6.0 
 ) 

 y2 = st.number_input( 
 "수비수 Y좌표", 
 value=8.0 
 ) 

 distance = math.sqrt( 
 (x2 - x1)**2 + (y2 - y1)**2 
 ) 

 st.header("📊 분석 결과") 

 st.metric( 
 "선수 사이 거리", 
 f"{distance:.2f} m" 
 ) 

 pressure = 1 / (1 + distance) 

 st.metric( 
 "수비 압박 지수", 
 f"{pressure:.3f}" 
 ) 

 radius = st.slider( 
 "수비 영향 반경(m)", 
 min_value=0.5, 
 max_value=5.0, 
 value=2.0 
 ) 

 if distance <= radius: 
 st.success("수비 영향 범위 안에 있습니다.") 
 else: 
 st.warning("수비 영향 범위 밖에 있습니다.") 

 st.header("📚 공통수학2 수학적 원리") 

 st.latex( 
 r"d=\sqrt{(x_2-x_1)^2+(y_2-y_1)^2}" 
 ) 

 st.latex( 
 r"P(d)=\frac{1}{1+d}" 
 ) 

 st.write( 
 "활용 개념: 평면좌표, 원의 방정식, 유리함수" 
 ) 
