
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os

# --------------------------------
# PAGE CONFIGURATION
# --------------------------------

st.set_page_config(
    page_title="Stock Price Prediction",
    page_icon="📈",
    layout="wide"
)

# --------------------------------
# LOAD SAVED MODEL
# --------------------------------

@st.cache_resource
def load_model():
    model = joblib.load("stock_price_model.pkl")
    selected_features = joblib.load("selected_features.pkl")
    return model, selected_features

model, selected_features = load_model()

# --------------------------------
# APPLICATION HEADER
# --------------------------------

st.title("📈 Stock Price Prediction Dashboard")

st.markdown(
    "### Apple (AAPL) - Next Trading Day Closing Price Prediction"
)

st.write(
    "This application uses an optimized Ridge Regression "
    "model to predict the next trading day's closing price."
)

st.divider()

# --------------------------------
# SIDEBAR
# --------------------------------

st.sidebar.title("Project Information")

st.sidebar.info(
    """
    **Machine Learning Model:** Ridge Regression

    **Optimization:** GridSearchCV

    **Feature Selection:** Random Forest

    **Stock:** Apple (AAPL)

    **Prediction:** Next Trading Day Closing Price
    """
)

# --------------------------------
# UPLOAD DATASET
# --------------------------------

st.sidebar.subheader("Upload Stock Dataset")

uploaded_file = st.sidebar.file_uploader(
    "Upload all_stocks_5yr.csv",
    type=["csv"]
)

if uploaded_file is not None:
    df = pd.read_csv(uploaded_file)

elif os.path.exists("all_stocks_5yr.csv"):
    df = pd.read_csv("all_stocks_5yr.csv")

else:
    st.warning("Please upload your all_stocks_5yr.csv dataset.")
    st.stop()

# --------------------------------
# DATA PREPROCESSING
# --------------------------------

required_columns = [
    "date", "open", "high", "low",
    "close", "volume", "Name"
]

if not all(col in df.columns for col in required_columns):
    st.error("Dataset is missing required columns.")
    st.stop()

df["date"] = pd.to_datetime(df["date"], errors="coerce")

df = df.dropna(subset=required_columns)

# Select Apple stock
stock_df = df[df["Name"] == "AAPL"].copy()

if stock_df.empty:
    st.error("No AAPL stock records found in the dataset.")
    st.stop()

stock_df = stock_df.sort_values("date").reset_index(drop=True)

# --------------------------------
# FEATURE ENGINEERING
# --------------------------------

stock_df["daily_return"] = stock_df["close"].pct_change()

stock_df["MA_5"] = (
    stock_df["close"].rolling(window=5).mean()
)

stock_df["MA_10"] = (
    stock_df["close"].rolling(window=10).mean()
)

stock_df["MA_20"] = (
    stock_df["close"].rolling(window=20).mean()
)

stock_df["lag_1"] = stock_df["close"].shift(1)

stock_df["lag_2"] = stock_df["close"].shift(2)

stock_df["lag_3"] = stock_df["close"].shift(3)

stock_df.replace([np.inf, -np.inf], np.nan, inplace=True)

stock_df.dropna(inplace=True)

if stock_df.empty:
    st.error("Not enough historical data to generate predictions.")
    st.stop()

# --------------------------------
# PREPARE INPUT FEATURES
# --------------------------------

available_features = [
    feature for feature in selected_features
    if feature in stock_df.columns
]

if len(available_features) != len(selected_features):
    st.error("Some required model features are missing.")
    st.stop()

latest_data = stock_df[selected_features].iloc[[-1]]

# --------------------------------
# MAKE PREDICTION
# --------------------------------

prediction = model.predict(latest_data)[0]

latest_close = stock_df["close"].iloc[-1]

latest_date = stock_df["date"].iloc[-1]

prediction_change = prediction - latest_close

percentage_change = (
    (prediction - latest_close) / latest_close
) * 100

# --------------------------------
# DISPLAY STOCK INFORMATION
# --------------------------------

st.subheader("📊 Stock Market Overview")

col1, col2, col3 = st.columns(3)

col1.metric(
    "Latest Closing Price",
    f"${latest_close:,.2f}"
)

col2.metric(
    "Predicted Next Closing Price",
    f"${prediction:,.2f}",
    f"{prediction_change:+,.2f}"
)

col3.metric(
    "Predicted Price Change",
    f"{percentage_change:+.2f}%"
)

st.caption(
    f"Latest available trading date: {latest_date.strftime('%d-%m-%Y')}"
)

st.divider()

# --------------------------------
# HISTORICAL STOCK PRICE CHART
# --------------------------------

st.subheader("📈 Historical Closing Price")

chart_data = stock_df[["date", "close"]].tail(100)

chart_data = chart_data.set_index("date")

st.line_chart(
    chart_data,
    y="close"
)

# --------------------------------
# PREDICTION VISUALIZATION
# --------------------------------

st.subheader("🔮 Next Trading Day Prediction")

prediction_chart = pd.DataFrame({
    "Price Type": [
        "Latest Closing Price",
        "Predicted Closing Price"
    ],
    "Price": [
        latest_close,
        prediction
    ]
})

st.bar_chart(
    prediction_chart.set_index("Price Type")
)

# --------------------------------
# RECENT STOCK DATA
# --------------------------------

st.subheader("📋 Recent Stock Records")

st.dataframe(
    stock_df[
        ["date", "open", "high", "low", "close", "volume"]
    ].tail(10).sort_values("date", ascending=False),
    use_container_width=True
)

# --------------------------------
# MODEL INPUT FEATURES
# --------------------------------

with st.expander("View Model Input Features"):
    st.dataframe(latest_data, use_container_width=True)

# --------------------------------
# FOOTER
# --------------------------------

st.divider()

st.caption(
    "Stock Price Prediction | Machine Learning Project | "
    "Optimized Ridge Regression"
)

st.warning(
    "This is an educational machine learning prediction, "
    "not a guaranteed stock market forecast or investment recommendation."
)
