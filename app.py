from fastapi import FastAPI
from pydantic import BaseModel
from utils.preprocessing import preprocess_input
import joblib

# Load KMeans model
model = joblib.load("models/final_kmeans_model.joblib")

# Initialize FastAPI app
app = FastAPI(title="KMeans Budget Clustering API", version="1.0")

# Input schema
class BudgetClusterInput(BaseModel):
    approved_budget: float
    utilization_rate: float
    variance: float

@app.get("/")
def home():
    return {"message": "Welcome to the Budget Clustering API"}

@app.post("/predict_cluster")
def predict_cluster(data: BudgetClusterInput):
    scaled_input = preprocess_input({
        "approved_budget": data.approved_budget,
        "utilization_rate": data.utilization_rate,
        "variance": data.variance
    })
    cluster = int(model.predict(scaled_input)[0])
    return {"Cluster": cluster, "Meaning": f"This record belongs to cluster {cluster}"}
