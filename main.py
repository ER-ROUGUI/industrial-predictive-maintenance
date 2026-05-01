import yaml
import pickle
import numpy as np
import pandas as pd
import sys
import onnxruntime as rt
from pathlib import Path
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from contextlib import asynccontextmanager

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


ml_models = {}

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Loads ML artifacts using the dedicated API config."""

    print("Loading ML artifacts into memory...")
    
    PROJECT_ROOT = Path(__file__).resolve().parent
    
    config_path = PROJECT_ROOT / "configs" / "api_config.yaml"
    with open(config_path, 'r') as file:
        config = yaml.safe_load(file)
        
    MODEL_PATH = PROJECT_ROOT / config['artifacts']['onnx_path']
    PROCESSOR_PATH = PROJECT_ROOT / config['artifacts']['processor_path']
    
    if not MODEL_PATH.exists() or not PROCESSOR_PATH.exists():
        raise RuntimeError(f"CRITICAL: Artifacts not found at {MODEL_PATH} or {PROCESSOR_PATH}")

    # Load ONNX Model
    ml_models["onnx_session"] = rt.InferenceSession(str(MODEL_PATH))
    
    sys.path.insert(0, str(PROJECT_ROOT / "src"))

    # Load Data Processor
    with open(PROCESSOR_PATH, "rb") as f:
        ml_models["processor"] = pickle.load(f)
        
    print("Artifacts loaded successfully! API is ready.")
    
    yield
    
    ml_models.clear()
    print("Memory cleared.")
    
app = FastAPI(
    title="Predictive Maintenance API",
    description="Real-time inference service for industrial machine failure detection.",
    version="1.0.0",
    lifespan=lifespan
)


@app.get("/health")
def health_check():
    """Confirms the API and model are loaded."""
    return {
        "status": "healthy", 
        "onnx_loaded": "onnx_session" in ml_models,
        "processor_loaded": "processor" in ml_models
    }


@app.post("/predict", tags=["Inference"])
async def predict_failure(data: MachineData):
    try:
        input_dict = data.model_dump() # use dict() if on older Pydantic
        df = pd.DataFrame([input_dict])

        rename_map = {
            "Air_temperature": "Air temperature K",
            "Process_temperature": "Process temperature K",
            "Rotational_speed": "Rotational speed rpm",
            "Torque": "Torque Nm",
            "Tool_wear": "Tool wear min"
            # Type_M and Type_H already match perfectly, so we leave them out
        }

        df = df.rename(columns=rename_map)
        
        numerical_cols = [col for col in df.columns if not col.startswith('Type_')]
        
        processor = ml_models["processor"]
        df_clean = processor.preprocess_for_inference(df, numerical_cols)
        
        input_array = df_clean.values.astype(np.float32)
        
        # Run Inference
        session = ml_models["onnx_session"]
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
        raise HTTPException(status_code=500, detail=f"Inference error: {str(e)}")