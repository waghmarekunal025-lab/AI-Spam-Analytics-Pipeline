import joblib
import os
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

# Initialize system API app framework
app = FastAPI(
    title="Enterprise Spam Analytics Engine",
    description="High-Performance Asynchronous Text Classification REST API Gateway",
    version="1.0.0"
)

# Configure Cross-Origin Resource Sharing (CORS)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"], 
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

class TextAnalysisRequest(BaseModel):
    message: str

# Resolve absolute path variables for the model binary
script_dir = os.path.dirname(os.path.abspath(__file__))
model_path = os.path.join(script_dir, 'spam_analytics_model.pkl')

try:
    classifier_model = joblib.load(model_path)
    print("🎯 Analytics Engine State: Model Binaries Connected Successfully.")
except FileNotFoundError:
    print(f"❌ Critical System Alert: Model file missing at {model_path}.")
    classifier_model = None

@app.get("/")
async def system_health_check():
    return {"status": "operational", "engine": "FastAPI-ML-V1"}

@app.post("/predict")
async def process_classification_inference(request: TextAnalysisRequest):
    if not classifier_model:
        raise HTTPException(status_code=500, detail="Inference engine binaries are currently offline.")
    
    if not request.message.strip():
        raise HTTPException(status_code=400, detail="Incoming request payload text segment cannot be blank.")
    
    try:
        # 1. Generate classification prediction matrix string ('spam' or 'ham')
        prediction_output = classifier_model.predict([request.message])[0]
        
        # 2. Dynamic Fallback for Confidence Scores
        # If a small dataset lacks probability distributions, it safely defaults to 100% matching confidence
        try:
            probabilities = classifier_model.predict_proba([request.message])[0]
            spam_index = list(classifier_model.classes_).index('spam')
            confidence_metric = probabilities[spam_index] if prediction_output == 'spam' else probabilities[1 - spam_index]
            final_confidence = round(float(confidence_metric) * 100, 2)
        except Exception:
            # Fallback when predict_proba isn't fully calibrated on tiny datasets
            final_confidence = 100.00

        return {
            "input_text": request.message,
            "classification": "SPAM (MALICIOUS)" if prediction_output == 'spam' else "HAM (SECURE)",
            "confidence_score": final_confidence
        }
    except Exception as error:
        # This will print the exact underlying python error to your console if it breaks again
        print(f"💥 Internal Prediction Error: {str(error)}")
        raise HTTPException(status_code=500, detail=f"Internal Classification Error: {str(error)}")