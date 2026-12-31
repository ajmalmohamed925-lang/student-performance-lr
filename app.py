import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
import requests
import urllib.parse
from sklearn.linear_model import LinearRegression

# ==========================================
# 1. PAGE CONFIG & ULTRA-MODERN GLASS UI
# ==========================================
st.set_page_config(
    page_title="EduPredict Pro | AI Student Analytics",
    page_icon="🚀",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
    .stApp {
        background: radial-gradient(circle at 15% 15%, #0f172a 0%, #020617 95%);
        color: #f8fafc;
    }
    .glass-card {
        background: rgba(30, 41, 59, 0.55);
        backdrop-filter: blur(14px);
        -webkit-backdrop-filter: blur(14px);
        border: 1px solid rgba(148, 163, 184, 0.2);
        border-radius: 18px;
        padding: 22px;
        margin-bottom: 18px;
        box-shadow: 0 8px 32px rgba(0, 0, 0, 0.4);
    }
    .hero-title {
        font-size: 2.4rem;
        font-weight: 800;
        background: linear-gradient(90deg, #38bdf8, #818cf8, #e879f9);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0px;
    }
    .hero-sub {
        color: #94a3b8;
        font-size: 0.95rem;
        margin-bottom: 15px;
    }
    .google-btn {
        display: inline-block;
        width: 100%;
        text-align: center;
        background: linear-gradient(90deg, #3b82f6, #8b5cf6);
        color: white !important;
        text-decoration: none !important;
        border-radius: 12px;
        font-weight: 700;
        font-size: 1.05rem;
        padding: 0.85rem 1.3rem;
        box-shadow: 0 6px 20px rgba(139, 92, 246, 0.4);
    }
    .stButton>button {
        background: linear-gradient(90deg, #3b82f6, #8b5cf6);
        color: white;
        border: none;
        border-radius: 12px;
        font-weight: 700;
        padding: 0.6rem 1.3rem;
    }
    section[data-testid="stSidebar"] {
        background-color: rgba(15, 23, 42, 0.95);
        border-right: 1px solid rgba(148, 163, 184, 0.15);
    }
</style>
""", unsafe_allow_html=True)

# ==========================================
# 2. STABLE GOOGLE OAUTH 2.0 LOGIN (NO LOOP)
# ==========================================
CLIENT_ID = st.secrets.get("GOOGLE_CLIENT_ID", "")
CLIENT_SECRET = st.secrets.get("GOOGLE_CLIENT_SECRET", "")
REDIRECT_URI = "http://localhost:8501"
AUTH_BASE = "https://" + "accounts." + "google." + "com/o/oauth2/v2/auth"
TOKEN_ENDPOINT = "https://" + "oauth2." + "googleapis." + "com/token"

if "authenticated" not in st.session_state:
    st.session_state.authenticated = False

# Handle Google Redirect Callback Code Once
if "code" in st.query_params and not st.session_state.authenticated:
    auth_code = st.query_params["code"]
    token_res = requests.post(TOKEN_ENDPOINT, data={
        "code": auth_code,
        "client_id": CLIENT_ID,
        "client_secret": CLIENT_SECRET,
        "redirect_uri": REDIRECT_URI,
        "grant_type": "authorization_code"
    }).json()
    if "access_token" in token_res:
        st.session_state.authenticated = True
        st.query_params.clear()
        st.rerun()

if not st.session_state.authenticated:
    col_l, col_m, col_r = st.columns(list((1, 2.2, 1)))
    with col_m:
        st.markdown("""
        <div class="glass-card" style="text-align:center; margin-top:60px;">
            <h1 class="hero-title">🚀 EduPredict Pro</h1>
            <p class="hero-sub">Next-Gen AI Student Academic Forecasting & Early Intervention Suite</p>
            <hr style="border-color: rgba(148,163,184,0.2);">
            <p style="color:#cbd5e1; font-size:0.95rem;">🔐 Authorized Faculty & Mentor Portal</p>
        </div>
        """, unsafe_allow_html=True)

        if CLIENT_ID and CLIENT_SECRET:
            params = urllib.parse.urlencode({
                "client_id": CLIENT_ID,
                "redirect_uri": REDIRECT_URI,
                "response_type": "code",
                "scope": "openid email profile",
                "prompt": "select_account"
            })
            login_url = f"{AUTH_BASE}?{params}"
            st.markdown(f'<a href="{login_url}" target="_self" class="google-btn">🔐 Continue with Google Account</a>', unsafe_allow_html=True)
        else:
            if st.button("🚀 Launch EduPredict Pro Dashboard", use_container_width=True):
                st.session_state.authenticated = True
                st.rerun()
    st.stop()

# ==========================================
# 3. BACKEND: MULTIPLE LINEAR REGRESSION
# ==========================================
@st.cache_resource
def load_and_train():
    df = pd.read_csv("student-mat.csv", sep=";")
    features = ["studytime", "failures", "absences", "G1", "G2"]
    model = LinearRegression()
    model.fit(df[features], df["G3"])
    return model, df

model, raw_df = load_and_train()

# ==========================================
# 4. TOP NAVIGATION HEADER
# ==========================================
h1, h2 = st.columns([6, 1])
with h1:
    st.markdown('<p class="hero-title">🚀 EduPredict Pro</p>', unsafe_allow_html=True)
    st.markdown('<p class="hero-sub">AI-Powered Academic Performance Forecasting • What-If Simulator • Batch Class Insights</p>', unsafe_allow_html=True)
with h2:
    if st.button("🚪 Logout"):
        st.session_state.authenticated = False
        st.rerun()

# ==========================================
# 5. SIDEBAR: STUDENT PARAMETERS
# ==========================================
st.sidebar.markdown("## 🎛️ Student Profile Inputs")
s_name = st.sidebar.text_input("Student Name / Roll ID", "Arjun Kumar (CS-104)")

studytime = st.sidebar.selectbox(
    "📚 Weekly Study Time",
    options=[1, 2, 3, 4],
    index=1,
    format_func=lambda x: {1: "1 - Low (< 2 hrs)", 2: "2 - Moderate (2–5 hrs)", 3: "3 - High (5–10 hrs)", 4: "4 - Intensive (> 10 hrs)"}[x]
)
failures = st.sidebar.slider("❌ Past Class Failures", 0, 4, 0)
absences = st.sidebar.slider("📅 School Absences (Days)", 0, 45, 4)
g1 = st.sidebar.slider("📝 Internal Exam 1 (G1)", 0, 20, 13)
g2 = st.sidebar.slider("📝 Internal Exam 2 (G2)", 0, 20, 14)

user_input = pd.DataFrame({
    "studytime": [studytime],
    "failures": [failures],
    "absences": [absences],
    "G1": [g1],
    "G2": [g2]
})
pred_g3 = float(np.clip(model.predict(user_input)[0], 0, 20))

# ==========================================
# 6. INTERACTIVE MULTI-TAB DASHBOARD
# ==========================================
tab1, tab2, tab3 = st.tabs(["🎯 Individual AI Forecast", "⚡ What-If Habit Simulator", "📂 Bulk Class CSV Analysis"])

# --- TAB 1: INDIVIDUAL FORECAST ---
with tab1:
    c1, c2 = st.columns([1.1, 1])

    with c1:
        st.markdown('<div class="glass-card">', unsafe_allow_html=True)
        st.subheader(f"📈 Final Exam Forecast: {s_name}")

        fig_gauge = go.Figure(go.Indicator(
            mode="gauge+number+delta",
            value=round(pred_g3, 2),
            delta={'reference': 10, 'increasing': {'color': "#4ade80"}, 'decreasing': {'color': "#f87171"}},
            number={'font': {'color': "#f8fafc", 'size': 48}},
            gauge={
                'axis': {'range': list((0, 20)), 'tickcolor': "#94a3b8"},
                'bar': {'color': "#38bdf8"},
                'bgcolor': "rgba(15, 23, 42, 0.6)",
                'steps': [
                    {'range': list((0, 10)), 'color': "rgba(239, 68, 68, 0.35)"},
                    {'range': list((10, 15)), 'color': "rgba(250, 204, 21, 0.30)"},
                    {'range': list((15, 20)), 'color': "rgba(34, 197, 94, 0.35)"}
                ],
                'threshold': {'line': {'color': "#f43f5e", 'width': 4}, 'thickness': 0.8, 'value': 10}
            }
        ))
        fig_gauge.update_layout(
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            font={'color': "#f8fafc"},
            height=300,
            margin=dict(l=20, r=20, t=25, b=10)
        )
        st.plotly_chart(fig_gauge, use_container_width=True)
        st.markdown('</div>', unsafe_allow_html=True)

    with c2:
        st.markdown('<div class="glass-card">', unsafe_allow_html=True)
        st.subheader("🕸️ 360° Academic Skill Radar")

        radar_cats = ['Study Habit', 'Attendance', 'G1 Score', 'G2 Score', 'Consistency']
        radar_vals = [
            studytime * 5,
            max(0.0, 20.0 - (absences * 0.45)),
            float(g1),
            float(g2),
            max(0.0, 20.0 - (failures * 5.0))
        ]
        fig_radar = go.Figure(data=go.Scatterpolar(
            r=radar_vals,
            theta=radar_cats,
            fill='toself',
            line=dict(color='#a855f7', width=2.5),
            fillcolor='rgba(168, 85, 247, 0.3)'
        ))
        fig_radar.update_layout(
            polar=dict(
                bgcolor="rgba(15, 23, 42, 0.5)",
                radialaxis=dict(visible=True, range=list((0, 20)), gridcolor="rgba(148,163,184,0.2)", tickfont=dict(color="#94a3b8")),
                angularaxis=dict(gridcolor="rgba(148,163,184,0.2)", tickfont=dict(color="#e2e8f0"))
            ),
            paper_bgcolor="rgba(0,0,0,0)",
            showlegend=False,
            height=300,
            margin=dict(l=35, r=35, t=25, b=10)
        )
        st.plotly_chart(fig_radar, use_container_width=True)
        st.markdown('</div>', unsafe_allow_html=True)

    # AI Mentor Action Plan & Report Export
    st.markdown('<div class="glass-card">', unsafe_allow_html=True)
    st.subheader("🧠 AI Mentor Actionable Insights")

    if pred_g3 < 10:
        st.error(f"🚨 **High Support Needed ({pred_g3:.2f} / 20):** {s_name} pass mark (10/20)-ku keela poga vaaippu irukku.")
        st.markdown("- **Immediate Step:** 1-on-1 remedial coaching & parent-mentor review schedule pannunga.\n- **Focus Area:** `G2` concepts revise panni attendance strict-a monitor pannunga.")
    elif pred_g3 < 15:
        st.warning(f"⚡ **Moderate Performance ({pred_g3:.2f} / 20):** Safe zone-la irukkaanga, aana konjam effort potta distinction (15+) edukkalaam.")
        st.markdown("- **Growth Tip:** Weekly study time-a 1 tier increase panna score nalla boost aagum.")
    else:
        st.success(f"🏆 **Top Performer ({pred_g3:.2f} / 20):** Excellent academic track! Honours & advanced technical projects-ku encourage pannalaam.")

    export_df = user_input.copy()
    export_df.insert(0, "Student_Name", s_name)

    export_df["Predicted_Final_G3"] = round(pred_g3, 2)
    export_df["Status"] = "High Support Needed" if pred_g3 < 10 else ("Moderate" if pred_g3 < 15 else "Top Performer")

    st.download_button(
        label="📥 Download Official Student Report (CSV)",
        data=export_df.to_csv(index=False).encode("utf-8"),
        file_name=f"{s_name.replace(' ', '_')}_Report.csv",
        mime="text/csv"
    )
    st.markdown('</div>', unsafe_allow_html=True)

# --- TAB 2: INTERACTIVE WHAT-IF SIMULATOR ---
with tab2:
    st.markdown('<div class="glass-card">', unsafe_allow_html=True)
    st.subheader("⚡ Interactive 'What-If' Score Improvement Simulator")
    st.write("Student-oda study habits & internal marks-a improve panna final score evlo uyarum nu live-a test pannunga:")

    sc1, sc2 = st.columns(2)
    with sc1:
        sim_study = st.select_slider("Target Weekly Study Time", options=list((1, 2, 3, 4)), value=min(4, studytime + 1))
        sim_abs = st.slider("Target Absences (Reduced)", 0, 45, max(0, absences - 3))
    with sc2:
        sim_g2 = st.slider("Target Internal Exam 2 (G2)", 0, 20, min(20, g2 + 2))

    sim_df = pd.DataFrame({
        "studytime": list((sim_study,)),
        "failures": list((failures,)),
        "absences": list((sim_abs,)),
        "G1": list((g1,)),
        "G2": list((sim_g2,))
    })
    sim_score = float(np.clip(model.predict(sim_df)[0], 0, 20))
    gain = sim_score - pred_g3

    m1, m2, m3 = st.columns(3)
    m1.metric("Current Forecast", f"{pred_g3:.2f} / 20")
    m2.metric("Simulated New Forecast", f"{sim_score:.2f} / 20", delta=f"{gain:+.2f} pts")
    m3.metric("Projected Status", "✅ On Track" if sim_score >= 10 else "⚠️ At Risk")
    st.markdown('</div>', unsafe_allow_html=True)

# --- TAB 3: BULK CLASS ANALYSIS ---
with tab3:
    st.markdown('<div class="glass-card">', unsafe_allow_html=True)
    st.subheader("📂 Bulk Class Prediction (Entire Batch Analysis)")
    st.write("Full class CSV file upload pannunga, illana keela irukkura sample class button click panni instant-a test pannunga:")

    uploaded_file = st.file_uploader("Upload Class CSV (`studytime`, `failures`, `absences`, `G1`, `G2`)", type=list(("csv",)))
    batch_df = None

    if uploaded_file is not None:
        batch_df = pd.read_csv(uploaded_file, sep=None, engine="python")
    elif st.button("✨ Load Sample Class Data (30 Students)"):
        req_cols = list(("studytime", "failures", "absences", "G1", "G2"))
        batch_df = raw_df[req_cols].head(30).copy()
        batch_df.insert(0, "Student_ID", [f"STU-{101+i}" for i in range(len(batch_df))])

    if batch_df is not None:
        req_cols = list(("studytime", "failures", "absences", "G1", "G2"))
        if all(col in batch_df.columns for col in req_cols):
            batch_df["Predicted_G3"] = np.round(np.clip(model.predict(batch_df[req_cols]), 0, 20), 2)
            batch_df["Status"] = np.where(batch_df["Predicted_G3"] < 10, "High Support Needed", "On Track")

            fig_pie = px.pie(
                batch_df,
                names="Status",
                title="Class Performance Risk Breakdown",
                color="Status",
                color_discrete_map={"High Support Needed": "#ef4444", "On Track": "#22c55e"},
                hole=0.45
            )
            fig_pie.update_layout(paper_bgcolor="rgba(0,0,0,0)", font=dict(color="#f8fafc"), height=320)
            st.plotly_chart(fig_pie, use_container_width=True)

            st.dataframe(batch_df, use_container_width=True)
            st.download_button(
                label="📥 Download Full Class Predictions (CSV)",
                data=batch_df.to_csv(index=False).encode("utf-8"),
                file_name="Class_Bulk_Predictions.csv",
                mime="text/csv"
            )
        else:
            st.error(f"CSV file-la indha columns kandippa irukkanum: {req_cols}")
    st.markdown('</div>', unsafe_allow_html=True)
