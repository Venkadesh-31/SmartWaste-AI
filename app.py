
import os
import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px

from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, r2_score


# ==========================================
# 1. PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="SmartWaste AI",
    page_icon="♻️",
    layout="wide"
)


# ==========================================
# 2. PROJECT DIRECTORIES
# ==========================================

os.makedirs("dataset", exist_ok=True)
os.makedirs("models", exist_ok=True)

DATA_PATH = "dataset/waste_data.csv"


# ==========================================
# 3. CREATE DEMONSTRATION DATASET
# ==========================================

def create_dataset():

    np.random.seed(42)

    number_of_records = 600

    population = np.random.randint(
        5000, 100000, number_of_records
    )

    households = population / np.random.uniform(
        3.5, 5.0, number_of_records
    )

    commercial_activity = np.random.randint(
        10, 100, number_of_records
    )

    season_index = np.random.randint(
        1, 5, number_of_records
    )

    recycling_rate = np.random.uniform(
        10, 80, number_of_records
    )

    waste = (
        population * 0.55
        + households * 0.15
        + commercial_activity * 12
        + season_index * 250
        + np.random.normal(0, 1500, number_of_records)
    )

    data = pd.DataFrame({
        "Population": population,
        "Households": households,
        "Commercial_Activity": commercial_activity,
        "Season_Index": season_index,
        "Recycling_Rate": recycling_rate,
        "Waste_kg_per_day": np.maximum(waste, 100)
    })

    return data


# ==========================================
# 4. LOAD DATASET
# ==========================================

if not os.path.exists(DATA_PATH):

    data = create_dataset()

    data.to_csv(DATA_PATH, index=False)

else:

    data = pd.read_csv(DATA_PATH)


# ==========================================
# 5. TRAIN MACHINE LEARNING MODEL
# ==========================================

features = [
    "Population",
    "Households",
    "Commercial_Activity",
    "Season_Index",
    "Recycling_Rate"
]

X = data[features]
y = data["Waste_kg_per_day"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

model = RandomForestRegressor(
    n_estimators=100,
    random_state=42
)

model.fit(X_train, y_train)

test_predictions = model.predict(X_test)

mae = mean_absolute_error(y_test, test_predictions)
r2 = r2_score(y_test, test_predictions)


# ==========================================
# 6. APPLICATION HEADER
# ==========================================

st.title("♻️ SmartWaste AI")

st.subheader(
    "AI-Based Smart Waste Management System"
)

st.write(
    "Predict waste generation, simulate urban waste "
    "management and support sustainable city planning."
)

st.info(
    "Prototype notice: The current dataset is simulated "
    "for demonstration. Replace it with verified municipal "
    "data before making real-world decisions."
)

st.divider()


# ==========================================
# 7. SIDEBAR INPUTS
# ==========================================

st.sidebar.header("City Information")

population = st.sidebar.number_input(
    "Population",
    min_value=1000,
    max_value=1000000,
    value=50000,
    step=1000
)

households = st.sidebar.number_input(
    "Number of Households",
    min_value=100,
    max_value=250000,
    value=12000,
    step=100
)

commercial = st.sidebar.slider(
    "Commercial Activity",
    min_value=10,
    max_value=100,
    value=50
)

season = st.sidebar.selectbox(
    "Season",
    options=[1, 2, 3, 4],
    format_func=lambda x: {
        1: "Season 1",
        2: "Season 2",
        3: "Season 3",
        4: "Season 4"
    }[x]
)

recycling = st.sidebar.slider(
    "Recycling Rate (%)",
    min_value=0,
    max_value=100,
    value=40
)


# ==========================================
# 8. WASTE PREDICTION
# ==========================================

input_data = pd.DataFrame(
    [[population, households, commercial,
      season, recycling]],
    columns=features
)

predicted_waste = model.predict(input_data)[0]

landfill_waste = predicted_waste * (
    1 - recycling / 100
)

recycled_waste = predicted_waste * recycling / 100


# ==========================================
# 9. DASHBOARD METRICS
# ==========================================

st.header("Waste Management Dashboard")

col1, col2, col3 = st.columns(3)

col1.metric(
    "Predicted Daily Waste",
    f"{predicted_waste:,.0f} kg"
)

col2.metric(
    "Estimated Recycled Waste",
    f"{recycled_waste:,.0f} kg"
)

col3.metric(
    "Estimated Landfill Waste",
    f"{landfill_waste:,.0f} kg"
)

st.divider()


# ==========================================
# 10. WASTE COMPOSITION CHART
# ==========================================

st.subheader("Waste Distribution")

waste_chart_data = pd.DataFrame({
    "Category": ["Recycled", "Landfill"],
    "Waste (kg)": [
        recycled_waste,
        landfill_waste
    ]
})

fig = px.pie(
    waste_chart_data,
    names="Category",
    values="Waste (kg)",
    title="Estimated Waste Distribution",
    hole=0.4
)

st.plotly_chart(fig, use_container_width=True)


# ==========================================
# 11. MACHINE LEARNING PERFORMANCE
# ==========================================

st.subheader("Machine Learning Performance")

col1, col2 = st.columns(2)

col1.metric(
    "Mean Absolute Error",
    f"{mae:,.2f} kg"
)

col2.metric(
    "R² Score",
    f"{r2:.3f}"
)

st.caption(
    "Evaluation uses a held-out test portion of the "
    "simulated demonstration dataset."
)


# ==========================================
# 12. WHAT-IF SCENARIO ANALYSIS
# ==========================================

st.divider()

st.header("What-If Scenario Analysis")

st.write(
    "Explore how population growth and recycling "
    "improvements change estimated waste outcomes."
)

growth = st.slider(
    "Population Growth (%)",
    0,
    50,
    20
)

new_recycling = st.slider(
    "New Recycling Rate (%)",
    0,
    100,
    60
)

scenario_population = population * (1 + growth / 100)

scenario_households = households * (1 + growth / 100)

scenario_input = pd.DataFrame(
    [[scenario_population, scenario_households,
      commercial, season, new_recycling]],
    columns=features
)

scenario_waste = model.predict(scenario_input)[0]

scenario_landfill = scenario_waste * (
    1 - new_recycling / 100
)

scenario_recycled = scenario_waste * (
    new_recycling / 100
)

col1, col2, col3 = st.columns(3)

col1.metric(
    "Scenario Total Waste",
    f"{scenario_waste:,.0f} kg"
)

col2.metric(
    "Scenario Recycled Waste",
    f"{scenario_recycled:,.0f} kg"
)

col3.metric(
    "Scenario Landfill Waste",
    f"{scenario_landfill:,.0f} kg"
)

comparison = pd.DataFrame({
    "Scenario": ["Current", "What-If"],
    "Total Waste": [predicted_waste, scenario_waste],
    "Landfill Waste": [landfill_waste, scenario_landfill]
})

scenario_chart = px.bar(
    comparison,
    x="Scenario",
    y=["Total Waste", "Landfill Waste"],
    barmode="group",
    title="Current vs What-If Scenario"
)

st.plotly_chart(
    scenario_chart,
    use_container_width=True
)


# ==========================================
# 13. DIGITAL TWIN CITY SIMULATION
# ==========================================

st.divider()

st.header("Digital Twin - Virtual City")

st.write(
    "Explore predicted waste quantities in different "
    "virtual city zones."
)

zone_names = [
    "Residential Zone",
    "Commercial Zone",
    "Industrial Zone",
    "Market Zone"
]

zone_factors = [0.35, 0.25, 0.25, 0.15]

zone_data = pd.DataFrame({
    "City Zone": zone_names,
    "Predicted Waste (kg)": [
        predicted_waste * factor
        for factor in zone_factors
    ]
})

zone_chart = px.bar(
    zone_data,
    x="City Zone",
    y="Predicted Waste (kg)",
    color="City Zone",
    title="Virtual City Waste Distribution"
)

st.plotly_chart(
    zone_chart,
    use_container_width=True
)

st.dataframe(
    zone_data,
    use_container_width=True,
    hide_index=True
)


# ==========================================
# 14. DATASET EXPLORATION
# ==========================================

st.divider()

st.header("Waste Dataset")

st.write("Demonstration dataset preview:")

st.dataframe(
    data.head(20),
    use_container_width=True
)

st.download_button(
    label="Download Waste Dataset",
    data=data.to_csv(index=False),
    file_name="waste_data.csv",
    mime="text/csv"
)


# ==========================================
# 15. FOOTER
# ==========================================

st.divider()

st.markdown(
    """
    <div style="text-align:center;">
        <h4>SmartWaste AI</h4>
        <p>Smarter Waste Management for a Greener Tomorrow</p>
        <p>Machine Learning | Digital Twin | Circular Economy</p>
    </div>
    """,
    unsafe_allow_html=True
)
