import requests
import plotly.graph_objects as go
import streamlit as st

API_URL = "http://127.0.0.1:8000"

st.set_page_config(page_title="RoutePulse AI", page_icon="🚚", layout="wide")
st.title("🚚 RoutePulse AI — Delivery Delay Risk Intelligence")
st.markdown("Predict whether an order will arrive late **before it ships** and get proactive fulfillment actions.")

# Load valid dropdown options from FastAPI
@st.cache_data(ttl=60)
def load_options():
    try:
        res = requests.get(f"{API_URL}/options", timeout=5)
        if res.status_code == 200:
            return res.json()
    except Exception:
        pass
    return None

options = load_options()

if not options:
    st.error("Cannot reach FastAPI server at http://127.0.0.1:8000. Start it first with: `uvicorn api.main:app --reload --port 8000`")
    st.stop()

with st.sidebar:
    st.header("📦 Order Details")
    payment_type = st.selectbox("Payment Type", options["Type"])
    shipping_mode = st.selectbox("Shipping Mode", options["Shipping Mode"])
    category_name = st.selectbox("Product Category", options["Category Name"])
    market = st.selectbox("Market Region", options["Market"])
    customer_segment = st.selectbox("Customer Segment", options["Customer Segment"])

    st.divider()
    scheduled_days = st.slider("Scheduled Days to Ship", 0, 10, 2)
    quantity = st.slider("Order Quantity", 1, 20, 1)
    product_price = st.number_input("Product Price ($)", min_value=1.0, value=120.0, step=10.0)
    discount_rate = st.slider("Discount Rate", 0.0, 0.30, 0.05, step=0.01)

    predict_btn = st.button("🔍 Predict Late Risk", use_container_width=True)

col1, col2 = st.columns([1.2, 1])

with col1:
    if predict_btn:
        payload = {
            "payment_type": payment_type,
            "shipping_mode": shipping_mode,
            "category_name": category_name,
            "market": market,
            "customer_segment": customer_segment,
            "scheduled_days": scheduled_days,
            "quantity": quantity,
            "product_price": product_price,
            "discount_rate": discount_rate,
        }
        try:
            res = requests.post(f"{API_URL}/predict", json=payload, timeout=10)
            if res.status_code == 200:
                data = res.json()
                prob = data["late_delivery_probability"]
                risk = data["risk_level"]
                action = data["recommended_action"]

                fig = go.Figure(go.Indicator(
                    mode="gauge+number",
                    value=prob,
                    number={"suffix": "%"},
                    title={"text": "Late Delivery Probability"},
                    gauge={
                        "axis": {"range": [0, 100]},
                        "bar": {"color": "#ef4444" if risk == "HIGH" else "#f59e0b" if risk == "MEDIUM" else "#22c55e"},
                        "steps": [
                            {"range": [0, 45], "color": "#dcfce7"},
                            {"range": [45, 70], "color": "#fef3c7"},
                            {"range": [70, 100], "color": "#fee2e2"},
                        ],
                    },
                ))
                fig.update_layout(height=320)
                st.plotly_chart(fig, use_container_width=True)

                if risk == "HIGH":
                    st.error(f"**Risk Level: {risk}** — {action}")
                elif risk == "MEDIUM":
                    st.warning(f"**Risk Level: {risk}** — {action}")
                else:
                    st.success(f"**Risk Level: {risk}** — {action}")
            else:
                st.error(f"API Error: {res.text}")
        except Exception as e:
            st.error(f"Request failed: {e}")
    else:
        st.info("Configure order details in the sidebar and click **Predict Late Risk**.")

with col2:
    st.subheader("🧭 Operational Thresholds")
    st.markdown("""
    * **LOW (< 45%):** Proceed with standard fulfillment.
    * **MEDIUM (45%–69%):** Send proactive ETA buffer alert to customer.
    * **HIGH (≥ 70%):** Upgrade carrier or dispatch from nearest regional hub.
    """)
    st.caption("Model: LightGBM Classifier trained on DataCo Smart Supply Chain dataset.")