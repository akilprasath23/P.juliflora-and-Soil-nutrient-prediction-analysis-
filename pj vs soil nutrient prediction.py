# pj soil nutrient aki.py — Professional Interactive ANN Dashboard (CSIR-NEERI Demo)
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

from sklearn.model_selection import train_test_split, KFold, cross_validate
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPRegressor
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error

# ------------------------------------------------------------------------------
# 1. PAGE CONFIG & CUSTOM PROFESSIONAL STYLING
# ------------------------------------------------------------------------------
st.set_page_config(
    page_title="Prosopis Soil Nutrient ANN | CSIR-NEERI",
    page_icon="🌿",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
    .main-header {
        background: linear-gradient(135deg, #0F3D2E 0%, #1B6B4F 100%);
        padding: 1.6rem 2rem;
        border-radius: 12px;
        color: white;
        margin-bottom: 1.5rem;
        box-shadow: 0 4px 14px rgba(0, 0, 0, 0.12);
    }
    .main-header h1 {
        margin: 0;
        font-size: 1.85rem;
        font-weight: 700;
        letter-spacing: -0.3px;
    }
    .main-header p {
        margin: 0.4rem 0 0 0;
        font-size: 0.98rem;
        opacity: 0.9;
    }
    div[data-testid="stMetric"] {
        background-color: #F8FAF9;
        border: 1px solid #DCE5E0;
        border-left: 4px solid #1B6B4F;
        padding: 14px 18px;
        border-radius: 10px;
        box-shadow: 0 2px 6px rgba(0,0,0,0.04);
    }
    div[data-testid="stMetricLabel"] {
        font-weight: 600;
        color: #34495E;
    }
</style>
""", unsafe_allow_html=True)

st.markdown("""
<div class="main-header">
    <h1>Prosopis juliflora Soil Nutrient Predictor</h1>
    <p>Empirical Artificial Neural Network (ANN) &amp; Scenario Simulator &nbsp;|&nbsp; Ecological Restoration Analytics</p>
</div>
""", unsafe_allow_html=True)

# ------------------------------------------------------------------------------
# 2. CACHED DATA SIMULATION, MODEL TRAINING & 5-FOLD CV
# ------------------------------------------------------------------------------
@st.cache_resource
def train_all_models():
    np.random.seed(123)
    n_plots = 300

    density   = np.round(np.random.uniform(50, 1200, size=n_plots), 0)
    soil_temp = np.round(np.random.uniform(22, 40,   size=n_plots), 1)
    microbes  = np.round(np.random.uniform(50, 450,  size=n_plots), 0)
    temp_effect = np.exp(-((soil_temp - 30.0) ** 2) / (2 * 5.0 ** 2))

    soil_data = pd.DataFrame({
        "Plot_ID":          [f"Plot_{i}" for i in range(1, n_plots + 1)],
        "Prosopis_Density": density,
        "Soil_Temp_C":      soil_temp,
        "Microbial_CFU":    microbes,
        "Nitrogen_mg_kg":   75   + (0.045  * density + 0.09  * microbes) * (0.5 + 0.8 * temp_effect) + np.random.normal(0, 5.0,  size=n_plots),
        "Phosphorus_mg_kg": 3.5  + (0.0038 * density + 0.007 * microbes) * (0.5 + 0.8 * temp_effect) + np.random.normal(0, 0.45, size=n_plots),
        "Potassium_mg_kg":  80   + (0.030  * density + 0.06  * microbes) * (0.5 + 0.7 * temp_effect) + np.random.normal(0, 4.0,  size=n_plots),
        "OC_percent":       0.28 + (0.00025 * density + 0.0004 * microbes) * (0.5 + 0.8 * temp_effect) + np.random.normal(0, 0.03, size=n_plots),
    })

    features = ["Prosopis_Density", "Soil_Temp_C", "Microbial_CFU"]
    nutrients = {
        "Nitrogen_mg_kg":   ("Available Nitrogen", "mg/kg"),
        "Phosphorus_mg_kg": ("Available Phosphorus", "mg/kg"),
        "Potassium_mg_kg":  ("Available Potassium", "mg/kg"),
        "OC_percent":       ("Soil Organic Carbon", "%"),
    }

    train_idx, test_idx = train_test_split(soil_data.index, test_size=0.20, random_state=123)
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(soil_data.loc[train_idx, features])
    X_test_scaled  = scaler.transform(soil_data.loc[test_idx, features])

    ann_models, test_results, comp_rows, cv_rows = {}, {}, [], []
    kf = KFold(n_splits=5, shuffle=True, random_state=123)

    for col, (label, unit) in nutrients.items():
        y_train = soil_data.loc[train_idx, col]
        y_test  = soil_data.loc[test_idx,  col]

        ann = MLPRegressor(
            hidden_layer_sizes=(32, 16), activation="relu", solver="lbfgs",
            alpha=0.01, max_iter=1000, random_state=123
        )
        ann.fit(X_train_scaled, y_train)
        y_pred_ann = ann.predict(X_test_scaled)

        mlr = LinearRegression().fit(X_train_scaled, y_train)
        y_pred_mlr = mlr.predict(X_test_scaled)

        ann_models[col] = ann
        test_results[col] = pd.DataFrame({
            "Actual": y_test.values,
            "ANN_Predicted": y_pred_ann,
            "MLR_Predicted": y_pred_mlr,
        })

        comp_rows.append({
            "Nutrient": f"{label} ({unit})",
            "MLR R²":   round(r2_score(y_test, y_pred_mlr), 3),
            "ANN R²":   round(r2_score(y_test, y_pred_ann), 3),
            "MLR RMSE": round(np.sqrt(mean_squared_error(y_test, y_pred_mlr)), 3),
            "ANN RMSE": round(np.sqrt(mean_squared_error(y_test, y_pred_ann)), 3),
        })

        pipe = Pipeline([
            ("scaler", StandardScaler()),
            ("ann", MLPRegressor(
                hidden_layer_sizes=(32, 16), activation="relu", solver="lbfgs",
                alpha=0.01, max_iter=1000, random_state=123
            ))
        ])
        scores = cross_validate(
            pipe, soil_data[features], soil_data[col], cv=kf,
            scoring=("r2", "neg_root_mean_squared_error", "neg_mean_absolute_error")
        )
        bias = np.mean(y_pred_ann - y_test.values)
        cv_rows.append({
            "Nutrient": f"{label} ({unit})",
            "5-Fold CV R²": f"{scores['test_r2'].mean():.3f} ± {scores['test_r2'].std():.3f}",
            "CV RMSE": round(-scores["test_neg_root_mean_squared_error"].mean(), 3),
            "CV MAE":  round(-scores["test_neg_mean_absolute_error"].mean(), 3),
            "Test Bias": round(bias, 3),
        })

    return soil_data, features, nutrients, scaler, ann_models, test_results, pd.DataFrame(comp_rows), pd.DataFrame(cv_rows)

soil_data, features, nutrients, scaler, ann_models, test_results, comp_df, cv_df = train_all_models()

# ------------------------------------------------------------------------------
# 3. SIDEBAR: PRESETS + INTERACTIVE CONTROLS
# ------------------------------------------------------------------------------
st.sidebar.header("Scenario Controls")

preset = st.sidebar.selectbox(
    "Quick Field Presets",
    [
        "Custom",
        "Cleared Control (0 trees/ha)",
        "Optimal Monsoon Stand (750 trees/ha, 30°C)",
        "Heat-Stressed Summer (750 trees/ha, 39°C)",
        "Extreme Thicket Extrapolation (1450 trees/ha)",
    ],
)

preset_vals = {
    "Custom":                                        (750, 30.0, 250),
    "Cleared Control (0 trees/ha)":                  (0,   30.0, 150),
    "Optimal Monsoon Stand (750 trees/ha, 30°C)":    (750, 30.0, 300),
    "Heat-Stressed Summer (750 trees/ha, 39°C)":     (750, 39.0, 300),
    "Extreme Thicket Extrapolation (1450 trees/ha)": (1450, 30.0, 350),
}
def_d, def_t, def_m = preset_vals[preset]

density_in  = st.sidebar.slider("Prosopis Density (trees/ha)", 0, 1500, def_d, step=25)
temp_in     = st.sidebar.slider("Soil Temperature (°C)", 20.0, 42.0, def_t, step=0.5)
microbes_in = st.sidebar.slider("Microbial Count (× 10⁵ CFU/g)", 50, 450, def_m, step=10)

st.sidebar.divider()
if density_in > 1200 or density_in < 50:
    st.sidebar.warning("**Extrapolation Warning:** Density is outside the 50–1,200 trees/ha training domain. Reliability decreases without mechanistic constraints.")
else:
    st.sidebar.success("**Interpolation Zone:** Inputs are within the validated training domain.")

# Helper to predict a single scenario
def predict_point(d, t, m):
    df_in = pd.DataFrame({"Prosopis_Density": [d], "Soil_Temp_C": [t], "Microbial_CFU": [m]})
    x_sc = scaler.transform(df_in)
    return {col: ann_models[col].predict(x_sc)[0] for col in nutrients}

curr_preds = predict_point(density_in, temp_in, microbes_in)
base_preds = predict_point(0, 30.0, 150)  # Baseline: cleared land

# ------------------------------------------------------------------------------
# 4. LIVE KPI CARDS (WITH DELTA VS. CLEARED BASELINE)
# ------------------------------------------------------------------------------
c1, c2, c3, c4 = st.columns(4)
cards = [
    (c1, "Nitrogen_mg_kg",   "{:.2f}", "mg/kg"),
    (c2, "Phosphorus_mg_kg", "{:.2f}", "mg/kg"),
    (c3, "Potassium_mg_kg",  "{:.2f}", "mg/kg"),
    (c4, "OC_percent",       "{:.3f}", "%"),
]
for container, col, fmt, unit in cards:
    label = nutrients[col][0]
    val = curr_preds[col]
    delta = val - base_preds[col]
    container.metric(
        label=label,
        value=f"{fmt.format(val)} {unit}",
        delta=f"{delta:+.2f} {unit} vs. cleared" if unit != "%" else f"{delta:+.3f}% vs. cleared",
    )

st.markdown("")

# ------------------------------------------------------------------------------
# 5. INTERACTIVE TABS
# ------------------------------------------------------------------------------
tab1, tab2, tab3, tab4 = st.tabs([
    "Interactive Response Curves",
    "3D Ecosystem Surface",
    "Validation & Model Comparison",
    "Batch CSV Predictor",
])

# --- TAB 1: INTERACTIVE 2x2 PLOTLY RESPONSE CURVES ---
with tab1:
    st.caption(f"Live ANN curves at **Temp = {temp_in}°C** and **Microbes = {microbes_in} × 10⁵ CFU/g**. Shaded regions mark the extrapolation zone.")

    x_grid = pd.DataFrame({
        "Prosopis_Density": np.linspace(0, 1500, 150),
        "Soil_Temp_C":      temp_in,
        "Microbial_CFU":    microbes_in,
    })
    X_grid_scaled = scaler.transform(x_grid[features])

    fig = make_subplots(
        rows=2, cols=2,
        subplot_titles=[f"{lbl} ({u})" for lbl, u in nutrients.values()],
        horizontal_spacing=0.08, vertical_spacing=0.14,
    )

    positions = [(1, 1), (1, 2), (2, 1), (2, 2)]
    for (r, c), (col, (lbl, u)) in zip(positions, nutrients.items()):
        y_curve = ann_models[col].predict(X_grid_scaled)

        # Extrapolation shading (>1200 trees/ha)
        fig.add_vrect(
            x0=1200, x1=1500, row=r, col=c,
            fillcolor="rgba(231, 76, 60, 0.08)", line_width=0,
        )
        # Observed field plots
        fig.add_trace(
            go.Scatter(
                x=soil_data["Prosopis_Density"], y=soil_data[col],
                mode="markers", name="Observed",
                marker=dict(color="rgba(127, 140, 141, 0.35)", size=6),
                showlegend=(r == 1 and c == 1),
                hovertemplate="Density: %{x} trees/ha<br>Observed: %{y:.2f}<extra></extra>",
            ),
            row=r, col=c,
        )
        # ANN smooth curve
        fig.add_trace(
            go.Scatter(
                x=x_grid["Prosopis_Density"], y=y_curve,
                mode="lines", name="ANN Prediction",
                line=dict(color="#1B6B4F", width=2.8),
                showlegend=(r == 1 and c == 1),
                hovertemplate="Density: %{x:.0f} trees/ha<br>ANN: %{y:.2f}<extra></extra>",
            ),
            row=r, col=c,
        )
        # Current live point
        fig.add_trace(
            go.Scatter(
                x=[density_in], y=[curr_preds[col]],
                mode="markers", name="Selected Scenario",
                marker=dict(color="#C0392B", size=12, line=dict(color="white", width=2)),
                showlegend=(r == 1 and c == 1),
                hovertemplate=f"<b>Current Scenario</b><br>Density: {density_in}<br>Predicted: {curr_preds[col]:.2f} {u}<extra></extra>",
            ),
            row=r, col=c,
        )
        fig.update_xaxes(title_text="Prosopis Density (trees/ha)", row=r, col=c)

    fig.update_layout(
        height=640, template="plotly_white",
        legend=dict(orientation="h", yanchor="bottom", y=1.04, xanchor="right", x=1),
        margin=dict(l=40, r=20, t=60, b=40),
    )
    st.plotly_chart(fig, use_container_width=True)

# --- TAB 2: ROTATABLE 3D SURFACE PLOT ---
with tab2:
    st.subheader("3D Non-Linear Interaction: Prosopis Density × Soil Temperature")
    selected_col = st.selectbox(
        "Select Soil Nutrient to Explore in 3D",
        options=list(nutrients.keys()),
        format_func=lambda k: f"{nutrients[k][0]} ({nutrients[k][1]})",
    )

    d_vals = np.linspace(50, 1200, 35)
    t_vals = np.linspace(22, 40, 35)
    D, T = np.meshgrid(d_vals, t_vals)
    grid_3d = pd.DataFrame({
        "Prosopis_Density": D.ravel(),
        "Soil_Temp_C":      T.ravel(),
        "Microbial_CFU":    microbes_in,
    })
    Z = ann_models[selected_col].predict(scaler.transform(grid_3d)).reshape(D.shape)

    fig_3d = go.Figure(data=[
        go.Surface(z=Z, x=D, y=T, colorscale="Viridis", opacity=0.92, colorbar_title=nutrients[selected_col][1]),
        go.Scatter3d(
            x=[density_in], y=[temp_in], z=[curr_preds[selected_col]],
            mode="markers",
            marker=dict(size=7, color="#E74C3C", line=dict(color="white", width=2)),
            name="Current Scenario",
        ),
    ])
    fig_3d.update_layout(
        height=600, template="plotly_white",
        scene=dict(
            xaxis_title="Prosopis Density (trees/ha)",
            yaxis_title="Soil Temp (°C)",
            zaxis_title=f"{nutrients[selected_col][0]} ({nutrients[selected_col][1]})",
        ),
        margin=dict(l=0, r=0, t=20, b=0),
    )
    st.plotly_chart(fig_3d, use_container_width=True)

# --- TAB 3: VALIDATION & MODEL COMPARISON ---
with tab3:
    col_left, col_right = st.columns([1.15, 1])

    with col_left:
        st.subheader("ANN vs. Multiple Linear Regression (Test R²)")
        fig_bar = go.Figure(data=[
            go.Bar(name="Multiple Linear Regression", x=comp_df["Nutrient"], y=comp_df["MLR R²"], marker_color="#95A5A6"),
            go.Bar(name="Artificial Neural Network",  x=comp_df["Nutrient"], y=comp_df["ANN R²"], marker_color="#1B6B4F"),
        ])
        fig_bar.update_layout(
            barmode="group", height=360, template="plotly_white",
            yaxis=dict(title="Test Set R²", range=[0, 1.05]),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
            margin=dict(l=20, r=20, t=40, b=20),
        )
        st.plotly_chart(fig_bar, use_container_width=True)

    with col_right:
        st.subheader("5-Fold Cross-Validation & Bias")
        st.dataframe(cv_df, use_container_width=True, hide_index=True)
        st.subheader("Holdout Test Set Metrics")
        st.dataframe(comp_df, use_container_width=True, hide_index=True)

    st.divider()
    st.subheader("Interactive Residual Diagnostics (Observed − Predicted)")
    fig_res = make_subplots(
        rows=1, cols=4,
        subplot_titles=[lbl for lbl, _ in nutrients.values()],
        horizontal_spacing=0.06,
    )
    for idx, (col, (lbl, u)) in enumerate(nutrients.items(), start=1):
        df_r = test_results[col]
        res = df_r["Actual"] - df_r["ANN_Predicted"]
        fig_res.add_trace(
            go.Scatter(
                x=df_r["ANN_Predicted"], y=res, mode="markers",
                marker=dict(color="#2980B9", size=7, opacity=0.75),
                showlegend=False,
                hovertemplate="Predicted: %{x:.2f}<br>Residual: %{y:.2f}<extra></extra>",
            ),
            row=1, col=idx,
        )
        fig_res.add_hline(y=0, line_dash="dash", line_color="#C0392B", row=1, col=idx)
        fig_res.update_xaxes(title_text="Predicted", row=1, col=idx)

    fig_res.update_yaxes(title_text="Residual", row=1, col=1)
    fig_res.update_layout(height=320, template="plotly_white", margin=dict(l=30, r=20, t=40, b=30))
    st.plotly_chart(fig_res, use_container_width=True)

# --- TAB 4: BATCH CSV UPLOAD & EXPORT ---
with tab4:
    st.subheader("Run Batch Predictions on Field Data")
    sample_csv = pd.DataFrame({
        "Plot_ID":          ["Site_A", "Site_B", "Site_C"],
        "Prosopis_Density": [200, 650, 1100],
        "Soil_Temp_C":      [29.5, 31.0, 36.5],
        "Microbial_CFU":    [180, 290, 210],
    })

    st.download_button(
        label="Download Sample CSV Template",
        data=sample_csv.to_csv(index=False).encode("utf-8"),
        file_name="prosopis_field_template.csv",
        mime="text/csv",
    )

    uploaded = st.file_uploader("Upload your field CSV (must contain Prosopis_Density, Soil_Temp_C, Microbial_CFU)", type=["csv"])
    if uploaded is not None:
        user_df = pd.read_csv(uploaded)
        if all(f in user_df.columns for f in features):
            x_u = scaler.transform(user_df[features])
            out_df = user_df.copy()
            out_df["Pred_Nitrogen_mg_kg"]   = np.round(ann_models["Nitrogen_mg_kg"].predict(x_u), 2)
            out_df["Pred_Phosphorus_mg_kg"] = np.round(ann_models["Phosphorus_mg_kg"].predict(x_u), 2)
            out_df["Pred_Potassium_mg_kg"]  = np.round(ann_models["Potassium_mg_kg"].predict(x_u), 2)
            out_df["Pred_OC_percent"]       = np.round(ann_models["OC_percent"].predict(x_u), 3)

            st.success(f"Generated ANN predictions for {len(out_df)} field plots.")
            st.dataframe(out_df, use_container_width=True, hide_index=True)
            st.download_button(
                label="Download Predictions CSV",
                data=out_df.to_csv(index=False).encode("utf-8"),
                file_name="prosopis_ann_predictions.csv",
                mime="text/csv",
            )
        else:
            st.error(f"Missing required columns. Your CSV must include: {', '.join(features)}")