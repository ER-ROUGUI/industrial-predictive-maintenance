import os
import numpy as np
import onnxruntime as rt
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field



# Input Schema (Matches your X_train features exactly)
class MachineData(BaseModel):
    Air_temperature: float = Field(..., description="Air temperature")
    Process_temperature: float = Field(..., description="Process temperature")
    Rotational_speed: int = Field(..., description="Rotational speed")
    Torque: float = Field(..., description="Torque")
    Tool_wear: int = Field(..., description="Tool wear")
    Type_M: int = Field(..., description="Type M")
    Type_H: int = Field(..., description="Type H")

    class Config:
        populate_by_name = True


# 1. Initialize FastAPI
app = FastAPI(
    title="Predictive Maintenance API",
    description="Real-time inference service for industrial machine failure detection.",
    version="1.0.0"
)

MODEL_PATH = "onnx_models/xgboost_maintenance_model.onnx"
if not os.path.exists(MODEL_PATH):
    raise RuntimeError(f"Model not found at {MODEL_PATH}")

# 2. Load the ONNX model

session = rt.InferenceSession(MODEL_PATH)



@app.get("/health")
def health_check():
    """Confirms the API and model are loaded."""
    return {"status": "healthy", "model_loaded": True}


@app.post("/predict", tags=["Inference"])
async def predict_failure(data: MachineData):
    try:
        # Convert Pydantic model to the flat list for the model
        # ORDER MATTERS: It must match the order of columns in X_train_scaled
        features = [
            data.Air_temperature, data.Process_temperature, data.Rotational_speed, 
            data.Torque, data.Tool_wear, data.Type_M, data.Type_H
        ]
        
        input_array = np.array([features], dtype=np.float32)
        
        # Run Inference
        input_name = session.get_inputs()[0].name
        label_name = session.get_outputs()[0].name
        
        raw_prediction = session.run([label_name], {input_name: input_array})[0]
        
        prediction = int(raw_prediction[0])
        return {
            "prediction": prediction,
            "status": "FAILURE" if prediction == 1 else "NORMAL",
            "confidence": "High"
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))