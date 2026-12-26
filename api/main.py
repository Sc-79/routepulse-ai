import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

app = FastAPI(title="RoutePulse AI API", version="1.0.0")

try:
    artifact = joblib.load("models/routepulse_lgbm.joblib")
    model = artifact["model"]
    cat_cols = artifact["cat_cols"]
    num_cols = artifact["num_cols"]
    categories = artifact["categories"]
except Exception as e:
    model = None
    print(f"Warning: Model not loaded yet ({e})")

class OrderInput(BaseModel):
    payment_type: str = Field(..., example="DEBIT")
    shipping_mode: str = Field(..., example="First Class")
    category_name: str = Field(..., example="Cleats")
    market: str = Field(..., example="USCA")
    customer_segment: str = Field(..., example="Consumer")
    scheduled_days: int = Field(..., ge=0, le=10)
    quantity: int = Field(..., ge=1, le=50)
    product_price: float = Field(..., ge=0)
    discount_rate: float = Field(..., ge=0.0, le=0.5)

@app.get("/options")
def get_options():
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    return categories

@app.post("/predict")
def predict_delay(order: OrderInput):
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")

    row = pd.DataFrame([{
        "Type": order.payment_type,
        "Shipping Mode": order.shipping_mode,
        "Category Name": order.category_name,
        "Market": order.market,
        "Customer Segment": order.customer_segment,
        "Days for shipment (scheduled)": order.scheduled_days,
        "Order Item Quantity": order.quantity,
        "Order Item Product Price": order.product_price,
        "Order Item Discount Rate": order.discount_rate,
    }])

    for col in cat_cols:
        row[col] = pd.Categorical(row[col], categories=categories[col])

    prob = float(model.predict_proba(row)[0, 1])
    risk_level = "HIGH" if prob >= 0.70 else "MEDIUM" if prob >= 0.45 else "LOW"
    action = (
        "Upgrade carrier or dispatch from nearest regional hub immediately."
        if risk_level == "HIGH"
        else "Send proactive ETA buffer alert to customer."
        if risk_level == "MEDIUM"
        else "Proceed with standard fulfillment."
    )

    return {
        "late_delivery_probability": round(prob * 100, 2),
        "risk_level": risk_level,
        "recommended_action": action,
    }