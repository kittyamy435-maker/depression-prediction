# -*- coding: utf-8 -*-
"""
Streamlit交互前端网页【治愈美化完整版｜增加批量上传导出】
终端运行命令： streamlit run app.py
"""
import streamlit as st
import joblib
import pandas as pd
import os
import warnings
warnings.filterwarnings("ignore")

# ---------------------- 加载模型与评估指标（缓存 + 文件容错） ----------------------
@st.cache_resource
def load_models_and_metrics():
    model_dict = {}
    model_dir = "./models"
    if not os.path.exists(model_dir):
        return model_dict, None, ""
    name_map = {
        "best_logistic_regression.pkl": "逻辑回归",
        "best_knn.pkl": "K近邻",
        "best_decision_tree.pkl": "决策树",
        "best_random_forest.pkl": "随机森林",
        "best_svm.pkl": "支持向量机",
    }
    for file in os.listdir(model_dir):
        if file in name_map:
            full_path = os.path.join(model_dir, file)
            model_dict[name_map[file]] = joblib.load(full_path)
    metrics_path = "./results/model_evaluation_metrics.csv"
    df_metrics = None
    best_name = ""
    if os.path.exists(metrics_path):
        df_metrics = pd.read_csv(metrics_path)
        best_name = df_metrics.sort_values("F1分数", ascending=False).iloc[0]["模型"]
    return model_dict, df_metrics, best_name

model_dict, df_metrics, best_model_name = load_models_and_metrics()

# ---------------------- 固定特征顺序 ----------------------
FEATURE_ORDER = [
    "Age", "Current_semester", "CGPA", "Cost_without_study",
    "Gender", "Family_background", "Relationship_status",
    "Marital_status", "Living_style", "friend_circle",
    "Health_condition", "Home_division"
]

# ---------------------- 页面基础配置 + 美化CSS ----------------------
st.set_page_config(page_title="学生抑郁倾向测评系统", page_icon="🧠")
st.markdown(
    """
    <style>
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
    .extreme-tip {
        background: #fff2f2;
        border-radius:16px;
        padding:14px 18px;
        margin-top:12px;
        border:1px solid #ffbaba;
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

# ---------------------- 侧边栏总导航 ----------------------
st.sidebar.title("🧭 功能导航")
page = st.sidebar.radio("页面选择", ["单人测评页面", "批量数据测评", "实验可视化页面"])

# 模型选择区（放在导航下面）
st.sidebar.markdown("---")
st.sidebar.info("💡 如果你需要换一个模型预测，可以在这里选择，默认使用F1最优模型")
selected_model = None
selected_model_name = None
if model_dict:
    model_list = list(model_dict.keys())
    select_idx = model_list.index(best_model_name) if best_model_name in model_list else 0
    selected_model_name = st.sidebar.selectbox("选择预测模型", model_list, index=select_idx)
    selected_model = model_dict[selected_model_name]

# ---------------------- 单人测评输入函数 ----------------------
def get_single_input_data():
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
    Home_division = st.sidebar.selectbox("Home_division 家庭居住地",
        ["Dhaka", "Chittagong", "Rajshahi", "Khulna", "Barisal", "Sylhet", "Rangpur", "Mymensingh"])

    input_df = pd.DataFrame([{
        "Age":Age,
        "Current_semester":Current_semester,
        "CGPA":CGPA,
        "Cost_without_study":Cost_without_study,
        "Gender":Gender,
        "Family_background":Family_background,
        "Relationship_status":Relationship_status,
        "Marital_status":Marital_status,
        "Living_style":Living_style,
        "friend_circle":friend_circle,
        "Health_condition":Health_condition,
        "Home_division":Home_division
    }])[FEATURE_ORDER]
    return input_df

# ===================== 页面1：单人测评页面 =====================
if page == "单人测评页面":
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
    if not model_dict:
        st.error("模型加载失败，请检查models文件夹内的pkl文件！")
    else:
        input_data = get_single_input_data()
        st.markdown("<h3 style='color:#5a4b7a;'>📋 已录入信息预览</h3>", unsafe_allow_html=True)
        st.markdown('<div class="info-card">', unsafe_allow_html=True)
        st.dataframe(input_data, hide_index=True)
        st.markdown('</div>', unsafe_allow_html=True)

        predict_btn = st.button("🔍 开始测评", type="primary")
        if predict_btn:
            pred = selected_model.predict(input_data)[0]
            pred_prob = selected_model.predict_proba(input_data)[0][1]
            st.divider()
            st.markdown("<h3 style='color:#5a4b7a;'>📌 测评结果</h3>", unsafe_allow_html=True)
            st.markdown(f"<div class='result-card'><strong>抑郁风险概率：{pred_prob*100:.2f} %</strong></div>", unsafe_allow_html=True)

            if pred_prob >= 0.85 or pred_prob <= 0.10:
                st.markdown(
                    """
                    <div class="extreme-tip">
                    ⚠️ 提示：该预测概率比较极端，这仅为模型统计预测结果，不能作为确诊依据，务必以专业心理医师评估为准。
                    </div>
                    """,
                    unsafe_allow_html=True
                )

            if pred == 1:
                st.markdown(
                    """
                    <div class="warning-card">
                    <strong>⚠️ 筛查提示</strong><br>
                    本次测评显示你有抑郁倾向风险。近期的你可能正在经历情绪低落、疲惫、压力过大或对很多事情失去兴趣。请别忽视这些信号。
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
            当前使用模型：【{selected_model_name}】｜ 默认优先选用F1指标最优模型进行预测
            </div>
            """,
            unsafe_allow_html=True
        )

# ===================== 页面2：批量数据测评 =====================
elif page == "批量数据测评":
    st.title("📁 批量数据测评与结果导出")
    st.markdown('<div class="subtitle">上传CSV文件，批量预测并导出测评结果</div>', unsafe_allow_html=True)
    st.markdown(
        """
        <div class="banner-card">
        <h2>📌 使用说明</h2>
        <p>上传CSV文件，文件必须包含全部特征列：Age,Current_semester,CGPA,Cost_without_study,Gender,Family_background,Relationship_status,Marital_status,Living_style,friend_circle,Health_condition,Home_division</p>
        <p>批量预测结果仅作为统计参考，不可作为诊断依据。</p>
        </div>
        """,
        unsafe_allow_html=True
    )
    if not model_dict:
        st.error("模型加载失败，请检查models文件夹！")
    else:
        uploaded_file = st.file_uploader("拖拽或者点击上传CSV文件", type="csv")
        if uploaded_file is not None:
            try:
                df_raw = pd.read_csv(uploaded_file)
                # 校验列是否齐全
                missing_cols = [c for c in FEATURE_ORDER if c not in df_raw.columns]
                if missing_cols:
                    st.error(f"❌ 缺少必要特征列：{missing_cols}")
                else:
                    st.success("✅ 文件读取成功！")
                    st.subheader("原始数据预览")
                    st.dataframe(df_raw.head(10), hide_index=True)
                    # 重排特征顺序
                    df_input = df_raw[FEATURE_ORDER].copy()
                    # 批量预测
                    y_pred = selected_model.predict(df_input)
                    y_prob = selected_model.predict_proba(df_input)[:,1]
                    # 拼接结果
                    # 拼接结果（方案A：英文列名，彻底杜绝乱码，推荐）
                    df_result = df_raw.copy()
                    df_result["depression_label"] = y_pred
                    df_result["depression_prob"] = y_prob
                    df_result["depression_prob_percent"] = y_prob * 100

                       # 导出
                    csv_out = df_result.to_csv(index=False, encoding="utf-8-sig")
                    st.download_button(
                    label="📥 下载测评结果CSV",
                    data=csv_out,
                    file_name="batch_depression_predict_result.csv",
                    mime="text/csv"
                    )
                    st.caption("说明：depression_label=预测标签(1高风险/0低风险)；depression_prob=0~1概率；depression_prob_percent=百分比概率")

                    st.markdown(
                        """
                        <div class="extreme-tip">
                        ⚠️ 重要提醒：批量预测为模型统计输出，所有结果仅用于科研筛查参考，不能替代专业心理评估。
                        </div>
                        """,
                        unsafe_allow_html=True
                    )
            except Exception as e:
                st.error(f"读取文件失败：{str(e)}")

# ===================== 页面3：实验可视化页面 =====================
else:
    st.title("📊 模型实验结果可视化")
    st.markdown('<div class="subtitle">5种分类模型测试集指标对比与ROC曲线</div>', unsafe_allow_html=True)
    if df_metrics is not None:
        st.subheader("📑 各模型评估指标表")
        st.dataframe(df_metrics, use_container_width=True, hide_index=True)
    else:
        st.info("未读取到指标文件：./results/model_evaluation_metrics.csv")

    st.markdown("<br>", unsafe_allow_html=True)
    img_compare = "./visualizations/model_metrics_compare.png"
    if os.path.exists(img_compare):
        st.subheader("📈 模型指标对比柱状图")
        st.image(img_compare, use_container_width=True)
    else:
        st.info("指标对比图缺失：./visualizations/model_metrics_compare.png")

    st.markdown("<br>", unsafe_allow_html=True)
    img_roc = "./visualizations/roc_top3_zoom.png"
    if os.path.exists(img_roc):
        st.subheader("📉 Top3模型 ROC曲线（含局部放大）")
        st.image(img_roc, use_container_width=True)
    else:
        st.info("ROC曲线图缺失：./visualizations/roc_top3_zoom.png")
