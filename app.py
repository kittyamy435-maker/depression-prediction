# -*- coding: utf-8 -*-
"""
Streamlit交互前端网页【优化版】
终端运行命令： streamlit run app.py
功能：后台加载训练完成的最优模型，学生抑郁状态预测
"""
import streamlit as st
import joblib
import pandas as pd
import warnings
warnings.filterwarnings("ignore")

# ---------------------- 加载模型与指标文件 ----------------------
model_dict = {
    "逻辑回归": joblib.load("./models/best_logistic_regression.pkl"),
    "K近邻": joblib.load("./models/best_knn.pkl"),
    "决策树": joblib.load("./models/best_decision_tree.pkl"),
    "随机森林": joblib.load("./models/best_random_forest.pkl"),
    "支持向量机": joblib.load("./models/best_svm.pkl")
}
df_metrics = pd.read_csv("./results/model_evaluation_metrics.csv")

# 获取F1分数最高的最优模型（后台默认使用）
best_model_name = df_metrics.sort_values("F1分数", ascending=False).iloc[0]["模型"]
best_model = model_dict[best_model_name]

# ---------------------- 侧边栏：输入学生特征 ----------------------
def get_input_data():
    st.sidebar.header("📝 录入学生特征信息")
    Age = st.sidebar.number_input("Age 年龄", min_value=15, max_value=30, value=21)
    Current_semester = st.sidebar.number_input("Current_semester 当前学期", min_value=1, max_value=12, value=4)
    CGPA = st.sidebar.number_input("CGPA 成绩", min_value=0.0, max_value=4.0, value=3.3, step=0.01)
    Cost_without_study = st.sidebar.number_input("Cost_without_study 非学习开销", min_value=0, max_value=30000, value=12000)

    Gender = st.sidebar.selectbox("Gender 性别", ["Male","Female"])
    Family_background = st.sidebar.selectbox("Family_background 家庭背景", ["Middle class","Lower Middle class","Rich class"])
    Relationship_status = st.sidebar.selectbox("Relationship_status 感情状态",["Single","Complicated","In a Relationship"])
    Marital_status = st.sidebar.selectbox("Marital_status 婚姻状态",["Unmarried","Married","Separated"])
    Living_style = st.sidebar.selectbox("Living_style 居住方式",["Bachelor","Family"])
    friend_circle = st.sidebar.selectbox("friend_circle 社交圈子",["Yes","No"])
    Health_condition = st.sidebar.selectbox("Health_condition 健康状况",["Critical","Abnormal","Good","Normal"])

    # 地区下拉 + 提示
    st.sidebar.markdown("""
> ⚠️提示：训练数据仅包含下列地区，不在列表内的地区会造成预测异常，本模型仅对该批地域样本有效
""")
    Home_division = st.sidebar.selectbox("Home_division 所属地区",
        ["Chittagong","Dhaka","Rajshahi","Khulna","Sylhet","Barisal","Mymensingh","Rangpur"])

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

def main():
    st.set_page_config(page_title="学生抑郁状态预测系统", page_icon="🔍")
    st.title("🔍 学生抑郁状态预测系统")
    st.markdown(f"""
本系统使用实验对比后**综合性能最优模型：{best_model_name}**进行预测。

> 📢重要声明：本工具仅为机器学习模型辅助预测，**不能作为医学诊断依据**。
""")

    # 折叠高级选项，需要调试才展开，普通用户看不见
    with st.expander("⚙️高级设置（调试使用，一般无需修改）"):
        use_other_model = st.checkbox("手动切换其他模型进行对比")
        if use_other_model:
            select_model_name = st.selectbox("选择模型", df_metrics["模型"].tolist())
            working_model = model_dict[select_model_name]
            info_row = df_metrics[df_metrics["模型"] == select_model_name].iloc[0]
            st.info(f"""当前手动选用模型指标：
F1:{info_row['F1分数']:.4f}  AUC:{info_row['ROC-AUC']:.4f}""")
        else:
            working_model = best_model

    st.subheader("1. 在左侧侧边栏录入学生全部特征")
    input_df = get_input_data()
    st.dataframe(input_df, hide_index=True)

    st.subheader("2. 执行预测")
    if st.button("🔎开始预测", type="primary"):
        pred = working_model.predict(input_df)[0]
        prob_array = working_model.predict_proba(input_df)[0]

        if pred == 1:
            res_text = "⚠️预测结果：该学生存在抑郁倾向"
            prob = prob_array[1]
            st.error(res_text)
        else:
            res_text = "✅预测结果：该学生无抑郁倾向"
            prob = prob_array[0]
            st.success(res_text)

        st.markdown(f"""
**模型输出预测概率：{prob:.4f}**

> 注意：该数值仅为模型计算输出，概率等于1.0不代表绝对事实，模型存在过拟合风险，仅供参考。
""")

if __name__ == "__main__":
    main()