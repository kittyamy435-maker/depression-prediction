# -*- coding: utf-8 -*-
"""
Streamlit交互前端网页【治愈美化完整版｜学生视角 + 修复多余输入框】
终端运行命令： streamlit run app.py
"""
import streamlit as st
import joblib
import pandas as pd
import warnings
warnings.filterwarnings("ignore")

# ---------------------- 侧边栏输入函数 ----------------------
def get_input_data():
    st.sidebar.header("📝 录入学生特征信息")
    Age = st.sidebar.number_input("Age 年龄", min_value=15, max_value=30, value=21)
    Current_semester = st.sidebar.number_input("Current_semester 当前学期", min_value=1, max_value=12, value=3)
    CGPA = st.sidebar.number_input("CGPA 成绩", min_value=0.0, max_value=4.0, value=3.3, step=0.01)
    Cost_without_study = st.sidebar.number_input("Cost_without_study 非学习开销", min_value=0, max_value=30000, value=12000)

    Gender = st.sidebar.selectbox("Gender 性别", ["Male", "Female"])
    Family_background = st.sidebar.selectbox("Family_background 家庭背景", ["Middle class", "Lower Middle class", "Rich class"])
    Relationship_status = st.sidebar.selectbox("Relationship_status 感情状态",["Single","Complicated","In a Relationship"])
    Marital_status = st.sidebar.selectbox("Marital_status 婚姻状态", ["Unmarried", "Married", "Separated"])
    Living_style = st.sidebar.selectbox("Living_style 居住方式", ["Bachelor", "Family"])
    friend_circle = st.sidebar.selectbox("friend_circle 社交圈子", ["Yes", "No"])
    Health_condition = st.sidebar.selectbox("Health_condition 健康状况", ["Critical", "Abnormal", "Good", "Normal"])
    Home_division = st.sidebar.selectbox("Home_division 家庭居住地", ["Urban", "Rural"])

    input_df = pd.DataFrame({
        "Age":[Age],
        "Current_semester":[Current_semester],
        "CGPA":[CGPA],
        "Cost_without_study":[Cost_without_study],
        "Gender":[Gender],
        "Family_background":[Family_background],
        "Relationship_status":[Relationship_status],
        "Marital_status":[Marital_status],
        "Living_style":[Living_style],
        "friend_circle":[friend_circle],
        "Health_condition":[Health_condition],
        "Home_division":[Home_division]
    })
    return input_df

# ---------------------- 页面基础配置 + 美化CSS（新增隐藏多余input） ----------------------
st.set_page_config(page_title="学生抑郁倾向测评系统", page_icon="🧠")

st.markdown(
    """
    <style>
/* 同时隐藏 chat输入框 + text输入框，专治这个顽固长条 */
div[data-testid="stChatInput"] {
    display: none !important;
}
div[data-testid="stTextInput"] {
    display: none !important;
}
input[type="text"] {
    display: none !important;
}

/* 额外：顺便隐藏顶部装饰、跑马小人（很多版本自带的顶部条） */
div[data-testid="stDecoration"] {
    display: none !important;
}

.stApp {
    background: linear-gradient(120deg, #fff9f1 0%, #f5f0ff 50%, #eefaff 100%);
}
.block-container {
    padding-top: 2rem;
    padding-bottom: 2rem;
    max-width: 980px;
}
h1 {
    color: #5a4b7a;
    text-align: center;
    font-size: 36px;
    font-weight: 800;
    letter-spacing: 1px;
    margin-bottom: 8px;
}
.subtitle {
    text-align: center;
    color: #8a7fa3;
    font-size: 16px;
    margin-bottom: 24px;
}
.banner-card {
    background: linear-gradient(135deg, #ffe4f1, #e8f3ff, #f3ecff);
    border-radius: 24px;
    padding: 28px 30px;
    text-align: center;
    box-shadow: 0 15px 35px rgba(180, 160, 220, 0.18);
    margin-bottom: 24px;
}
.banner-card h2 {
    color: #6b5b94;
    margin-bottom: 8px;
}
.banner-card p {
    color: #6d6487;
    font-size: 15px;
}
.info-card, .result-card, .suggestion-card {
    background-color: #ffffff;
    border-radius: 22px;
    padding: 22px 24px;
    box-shadow: 0 12px 28px rgba(120, 110, 160, 0.12);
    margin-top: 14px;
    margin-bottom: 18px;
}
.info-card {
    border-top: 5px solid #ffd6e7;
}
.result-card {
    border-top: 5px solid #d9c7ff;
}
.suggestion-card {
    border-top: 5px solid #c9f0e1;
}
.tip-item {
    background: linear-gradient(90deg, #fef7fb, #ffffff);
    border-radius: 16px;
    padding: 14px 16px;
    margin-top: 10px;
    border: 1px solid #f3e1ef;
}
.success-card {
    background: linear-gradient(135deg, #eafff1, #f0fff7);
    border-radius: 22px;
    padding: 22px 24px;
    border-top: 5px solid #86efac;
    box-shadow: 0 12px 28px rgba(130, 230, 170, 0.18);
}
.warning-card {
    background: linear-gradient(135deg, #fff3e4, #fffaf0);
    border-radius: 22px;
    padding: 22px 24px;
    border-top: 5px solid #ffc98a;
    box-shadow: 0 12px 28px rgba(255, 180, 110, 0.22);
}
button[kind="primary"] {
    background: linear-gradient(90deg, #b79bff, #7ab6ff);
    border: none;
    color: white;
    font-weight: 700;
    padding: 12px 24px;
    border-radius: 999px;
    box-shadow: 0 10px 24px rgba(140, 110, 220, 0.35);
}
button[kind="primary"]:hover {
    background: linear-gradient(90deg, #9b7dff, #5b9bff);
}
.footer-note {
    text-align: center;
    color: #9a8fb5;
    font-size: 13px;
    margin-top: 30px;
}
</style>

    """,
    unsafe_allow_html=True
)

# ---------------------- 加载模型与评估指标 ----------------------
model_dict = {
    "逻辑回归": joblib.load("./models/best_logistic_regression.pkl"),
    "K近邻": joblib.load("./models/best_knn.pkl"),
    "决策树": joblib.load("./models/best_decision_tree.pkl"),
    "随机森林": joblib.load("./models/best_random_forest.pkl"),
    "支持向量机": joblib.load("./models/best_svm.pkl"),
}
df_metrics = pd.read_csv("./results/model_evaluation_metrics.csv")

# 获取F1分数最高的最优模型
best_model_name = df_metrics.sort_values("F1分数", ascending=False).iloc[0]["模型"]
best_model = model_dict[best_model_name]

# ---------------------- 页面主体内容 ----------------------
st.title("🧠 学生抑郁倾向测评系统")
st.markdown('<div class="subtitle">照顾情绪，从一次温柔的自我觉察开始</div>', unsafe_allow_html=True)

st.markdown(
    """
    <div class="banner-card">
    <h2>🌸 欢迎进行情绪状态测评</h2>
    <p>请你根据近期真实情况填写信息。测评结果仅作为情绪状态参考，不能替代专业心理诊断。</p>
    <p style="margin-top:8px;">如果你正感到明显痛苦或难以支撑，请及时联系学校心理咨询中心或专业心理医师。</p>
    </div>
    """,
    unsafe_allow_html=True
)

input_data = get_input_data()

st.markdown("<h3 style='color:#5a4b7a;'>📋 已录入信息预览</h3>", unsafe_allow_html=True)
st.markdown('<div class="info-card">', unsafe_allow_html=True)
st.dataframe(input_data, hide_index=True)
st.markdown('</div>', unsafe_allow_html=True)

predict_btn = st.button("🔍 开始测评", type="primary")

if predict_btn:
    pred = best_model.predict(input_data)[0]

    st.divider()
    st.markdown("<h3 style='color:#5a4b7a;'>📌 测评结果</h3>", unsafe_allow_html=True)

    if pred == 1:
        st.markdown(
            """
            <div class="warning-card">
            <strong>⚠️ 筛查提示</strong><br>
            本次测评显示你有较高的抑郁倾向风险。近期的你可能正在经历情绪低落、疲惫、压力过大或对很多事情失去兴趣。请别忽视这些信号。
            </div>

            <div class="suggestion-card">
            <strong>💡 给你的建议</strong>

            <div class="tip-item">
            1. 允许自己难过，也允许自己休息。不用要求自己必须一直坚强、高效、状态良好。
            </div>

            <div class="tip-item">
            2. 试着把感受告诉一个信任的人。朋友、家人、老师或心理咨询老师，都可能成为你的支持。
            </div>

            <div class="tip-item">
            3. 尽快联系学校心理咨询中心。心理咨询是正常的求助方式，不是“有问题”。
            </div>

            <div class="tip-item">
            4. 先照顾睡眠、饮食和身体状态。稳定的生活节奏，会慢慢帮助情绪恢复。
            </div>

            <div class="tip-item">
            5. 如果持续情绪低落，请一定寻求专业心理医师帮助。你不需要独自面对。
            </div>
            </div>
            """,
            unsafe_allow_html=True
        )
    else:
        st.markdown(
            """
            <div class="success-card">
            <strong>✅ 筛查提示</strong><br>
            本次测评暂未发现明显抑郁倾向风险。请继续保持对自己情绪的关注，别等到很累的时候才休息。
            </div>

            <div class="suggestion-card">
            <strong>💛 想对你说</strong>

            <div class="tip-item">
            你现在状态不错，请继续好好照顾自己。累了就停，难了就求助，这并不丢人。
            </div>

            <div class="tip-item">
            保持规律作息，适量运动，多和让你感到舒服的人相处。
            </div>

            <div class="tip-item">
            如果之后出现持续情绪低落、失眠、食欲变化或提不起劲，请主动寻求心理支持。
            </div>
            </div>
            """,
            unsafe_allow_html=True
        )

st.markdown(
    f"""
    <div class="footer-note">
    后台使用模型：【{best_model_name}】｜ 本项目从5个模型中选择F1指标最优模型进行预测
    </div>
    """,
    unsafe_allow_html=True
)
