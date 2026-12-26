import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

st.set_page_config(page_title="Customer Segmentation", page_icon="🛍️", layout="wide")
COLS = ["Annual Income", "Spending Score"]


@st.cache_resource
def load_model():
    return joblib.load("kmeans_model.pkl")


@st.cache_data
def load_data():
    return pd.read_csv("customer_segments.csv")


model, df = load_model(), load_data()
mean = df[COLS].mean()
std = df[COLS].std()


def describe(center):
    """Name a segment from where its centre sits compared with the average."""
    def level(value, i):
        z = (value - mean.iloc[i]) / std.iloc[i]
        return "High" if z > 0.5 else "Low" if z < -0.5 else "Medium"

    income, spend = level(center[0], 0), level(center[1], 1)
    ideas = {
        ("High", "High"): "Offer premium products and a VIP loyalty plan.",
        ("High", "Low"): "Show quality and value with personalised offers.",
        ("Low", "High"): "Promote deals, combos and reward points.",
        ("Low", "Low"): "Use discounts and budget-friendly ranges.",
    }
    name = f"{income} income, {spend.lower()} spending"
    return name, ideas.get((income, spend), "Upsell with seasonal offers.")


names = {i: describe(c)[0] for i, c in enumerate(model.cluster_centers_)}
df["Segment"] = df["Cluster"].map(names)


def predict(values):
    return model.predict(np.asarray(values, dtype=float))


def chart(point=None):
    fig = px.scatter(df, x=COLS[0], y=COLS[1], color="Segment", height=520)
    fig.update_traces(marker_size=10)
    if point:
        fig.add_scatter(x=[point[0]], y=[point[1]], mode="markers", name="This customer",
                        marker=dict(size=22, symbol="star", color="black",
                                    line=dict(width=2, color="white")))
    fig.update_layout(legend=dict(orientation="h", y=-0.2), margin=dict(t=10))
    st.plotly_chart(fig, use_container_width=True)


st.title("🛍️ Customer Segmentation")
st.caption("Find which group a shopper belongs to and how to reach them.")
one, many, overview = st.tabs(["Check a customer", "Upload CSV", "Segments"])

with one:
    left, right = st.columns([1, 2], gap="large")
    with left:
        income = st.slider("Annual income (k$)", 0, 200, 60)
        score = st.slider("Spending score (1–100)", 1, 100, 50)
        cluster = int(predict([[income, score]])[0])
        name, idea = describe(model.cluster_centers_[cluster])
        with st.container(border=True):
            st.subheader(name)
            st.write(idea)
    with right:
        chart((income, score))

with many:
    st.write("Upload a CSV with columns **Annual Income** and **Spending Score**.")
    file = st.file_uploader("CSV file", type="csv")
    if file:
        data = pd.read_csv(file)
        # also accept the original Mall Customers column names
        data = data.rename(columns={"Annual Income (k$)": COLS[0],
                                    "Spending Score (1-100)": COLS[1]})
        if not set(COLS) <= set(data.columns):
            st.error("Columns not found. Rename them to Annual Income and Spending Score.")
        else:
            data = data.dropna(subset=COLS)
            if data.empty:
                st.error("No complete rows found in this file.")
            else:
                data["Segment"] = [names[int(c)] for c in predict(data[COLS].values)]
                st.dataframe(data, use_container_width=True)
                st.download_button("Download results", data.to_csv(index=False),
                                   "segmented_customers.csv", "text/csv")

with overview:
    a, b = st.columns(2)
    a.metric("Customers", len(df))
    b.metric("Segments", model.n_clusters)
    summary = df.groupby("Segment")[COLS].mean().round(1)
    summary["Customers"] = df["Segment"].value_counts()
    st.dataframe(summary, use_container_width=True)
    chart()
