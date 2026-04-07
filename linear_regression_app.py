import streamlit as st
import numpy as np
import plotly.graph_objects as go

st.set_page_config(page_title="Linear Regression", page_icon="📈")

st.title("📈 Linear Regression Visualizer")
st.write("Move the sliders to see how the line fits the data!")

# ── Sidebar Controls ──────────────────────────
st.sidebar.header("Controls")
m = st.sidebar.slider("Slope (m)", -5.0, 10.0, 2.0, step=0.1)
b = st.sidebar.slider("Intercept (b)", -10.0, 20.0, 5.0, step=0.1)
noise = st.sidebar.slider("Noise Level", 0.1, 10.0, 2.5, step=0.1)
show_best = st.sidebar.checkbox("Show Best Fit Line", value=True)

# ── Generate Data ─────────────────────────────
np.random.seed(42)
X = np.random.uniform(0, 10, 80)
y = 2 * X + 5 + np.random.normal(0, noise, 80)

# ── Predictions & MSE ─────────────────────────
y_pred = m * X + b
mse = np.mean((y - y_pred) ** 2)

# Best fit (OLS)
m_best = np.cov(X, y)[0, 1] / np.var(X)
b_best = np.mean(y) - m_best * np.mean(X)
y_best = m_best * X + b_best

# ── Plot ──────────────────────────────────────
X_sorted = np.sort(X)

fig = go.Figure()

# Data points
fig.add_trace(go.Scatter(
    x=X, y=y, mode='markers',
    marker=dict(color='steelblue', size=7, opacity=0.7),
    name='Data Points'
))

# Your line
fig.add_trace(go.Scatter(
    x=X_sorted, y=m * X_sorted + b,
    mode='lines', line=dict(color='red', width=3),
    name=f'Your Line (m={m}, b={b})'
))

# Best fit line
if show_best:
    fig.add_trace(go.Scatter(
        x=X_sorted, y=m_best * X_sorted + b_best,
        mode='lines', line=dict(color='green', width=2, dash='dash'),
        name=f'Best Fit (m={m_best:.2f}, b={b_best:.2f})'
    ))

# Residuals
for xi, yi, ypi in zip(X, y, y_pred):
    fig.add_shape(type='line',
                  x0=xi, x1=xi, y0=yi, y1=ypi,
                  line=dict(color='orange', width=1))

fig.update_layout(
    title="Scatter Plot with Regression Line",
    xaxis_title="X", yaxis_title="y",
    height=500, template='plotly_dark'
)

st.plotly_chart(fig, use_container_width=True)

# ── MSE Display ───────────────────────────────
col1, col2 = st.columns(2)
col1.metric("Your MSE", f"{mse:.2f}")
col2.metric("Best Possible MSE", f"{np.mean((y - y_best)**2):.2f}")

st.info("💡 The **orange lines** are the errors (residuals). Lower MSE = better fit!")