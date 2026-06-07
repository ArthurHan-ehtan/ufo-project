import streamlit as st
import pickle
import numpy as np
import pandas as pd

st.set_page_config(page_title="UFO 目击预测器", layout="centered")
st.title("🛸 UFO 目击国家预测")
st.write("输入目击信息，预测最可能的发生国家")

# 训练并缓存模型（第一次运行自动训练）
@st.cache_resource
def get_model():
    url = "https://raw.githubusercontent.com/planetsig/ufo-reports/master/csv-data/ufo-scrubbed-geocoded-time-standardized.csv"
    df = pd.read_csv(url, header=None, names=[
        "datetime", "city", "state", "country", "shape",
        "duration (seconds)", "duration (hours/min)", "comments",
        "date posted", "latitude", "longitude"
    ])
    df = df[["duration (seconds)", "shape", "latitude", "longitude", "country"]].dropna()
    df = df[df["country"].isin(["us", "ca", "uk", "au"])]

    from sklearn.preprocessing import LabelEncoder
    le_shape = LabelEncoder()
    df["shape"] = le_shape.fit_transform(df["shape"])
    le_country = LabelEncoder()
    df["country"] = le_country.fit_transform(df["country"])

    X = df[["duration (seconds)", "shape", "latitude", "longitude"]]
    y = df["country"]

    from sklearn.ensemble import RandomForestClassifier
    model = RandomForestClassifier(n_estimators=100)
    model.fit(X, y)
    return model, le_shape, le_country

model, le_shape, le_country = get_model()

# 输入
st.subheader("输入目击信息")
duration = st.number_input("目击时长（秒）", min_value=1, max_value=10000, value=60)
shape = st.selectbox("UFO 形状", le_shape.classes_)
latitude = st.number_input("纬度", min_value=-90.0, max_value=90.0, value=38.0)
longitude = st.number_input("经度", min_value=-180.0, max_value=180.0, value=-97.0)

# 预测
if st.button("开始预测", type="primary"):
    shape_encoded = le_shape.transform([shape])[0]
    input_data = np.array([[duration, shape_encoded, latitude, longitude]])
    pred_idx = model.predict(input_data)[0]
    country = le_country.inverse_transform([pred_idx])[0]
    st.success(f"✅ 预测结果：该目击事件最可能发生在 **{country.upper()}**")
