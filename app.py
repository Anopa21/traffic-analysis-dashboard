
import streamlit as st
import pandas as pd
import plotly.express as px

st.set_page_config(
    page_title="Smart City Traffic Dashboard",
    layout="wide"
)

@st.cache_data
def load_data():
    df = pd.read_csv("traffic_cleaned.csv")
    df["date_time"] = pd.to_datetime(df["date_time"])
    return df

df = load_data()

st.title("🚦 Smart City Traffic Analysis Dashboard")
st.write(
    "An interactive analysis of traffic patterns "
    "on Interstate 94, Minneapolis–St. Paul."
)

st.sidebar.header("Dashboard Filters")

years = sorted(df["year"].dropna().unique())
weather = sorted(df["weather_main"].dropna().unique())

selected_years = st.sidebar.multiselect(
    "Select Year",
    years,
    default=years
)

selected_weather = st.sidebar.multiselect(
    "Select Weather Condition",
    weather,
    default=weather
)

filtered_df = df[
    (df["year"].isin(selected_years)) &
    (df["weather_main"].isin(selected_weather))
]

if filtered_df.empty:
    st.warning("No records match your selected filters.")
    st.stop()

st.subheader("Traffic Overview")

col1, col2, col3, col4 = st.columns(4)

col1.metric("Total Records", f"{len(filtered_df):,}")
col2.metric("Average Traffic", f"{filtered_df['traffic_volume'].mean():,.0f}")
col3.metric("Maximum Traffic", f"{filtered_df['traffic_volume'].max():,}")
col4.metric("Minimum Traffic", f"{filtered_df['traffic_volume'].min():,}")

st.divider()

st.subheader("1. Average Traffic by Hour")

hour_data = filtered_df.groupby("hour")["traffic_volume"].mean().reset_index()

fig1 = px.line(
    hour_data,
    x="hour",
    y="traffic_volume",
    markers=True,
    title="Average Traffic Volume by Hour"
)
st.plotly_chart(fig1, use_container_width=True)

st.subheader("2. Average Traffic by Day")

day_order = [
    "Monday", "Tuesday", "Wednesday", "Thursday",
    "Friday", "Saturday", "Sunday"
]

day_data = filtered_df.groupby("day")["traffic_volume"].mean().reindex(day_order).reset_index()

fig2 = px.bar(
    day_data,
    x="day",
    y="traffic_volume",
    title="Average Traffic Volume by Day"
)
st.plotly_chart(fig2, use_container_width=True)

st.subheader("3. Average Traffic by Weather")

weather_data = filtered_df.groupby("weather_main")["traffic_volume"].mean().reset_index()

fig3 = px.bar(
    weather_data,
    x="weather_main",
    y="traffic_volume",
    title="Average Traffic by Weather Condition"
)
st.plotly_chart(fig3, use_container_width=True)

st.subheader("4. Average Traffic by Month")

month_data = filtered_df.groupby("month")["traffic_volume"].mean().reset_index()

fig4 = px.line(
    month_data,
    x="month",
    y="traffic_volume",
    markers=True,
    title="Average Traffic Volume by Month"
)
st.plotly_chart(fig4, use_container_width=True)

st.subheader("5. Traffic Volume Distribution")

fig5 = px.histogram(
    filtered_df,
    x="traffic_volume",
    nbins=30,
    title="Distribution of Traffic Volume"
)
st.plotly_chart(fig5, use_container_width=True)

st.subheader("6. Correlation Heatmap")

numeric_data = filtered_df[
    ["temp", "rain_1h", "snow_1h", "clouds_all", "hour", "traffic_volume"]
]

correlation = numeric_data.corr()

fig6 = px.imshow(
    correlation,
    text_auto=".2f",
    aspect="auto",
    title="Correlation Between Numerical Variables"
)
st.plotly_chart(fig6, use_container_width=True)

st.divider()

st.caption(
    "Dataset: Metro Interstate Traffic Volume | "
    "Source: UCI Machine Learning Repository"
)
