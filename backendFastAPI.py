from fastapi import FastAPI 
from fastapi.responses import JSONResponse
from schema.User_validation import Diabetes
from model.Predict import model , model_version , predict_newpoint



app=FastAPI(debug=True)


@app.get("/Home")
def home():
    return {
        "message" : "WELCOMR TO THE WEB PAGE ",
        "About" : "WE HERE PROVIDE A HEALTH FACILILY , LOGIN FOR MORE DETAILS "
    }


@app.get("/health")
def health_check():
    return {
        "status " : "OK",
        "Model " : "Diabetes prediction ",
        "Version" : model_version,
        "Modal loaded" : model is not None
    }

@app.post("/predict")
def predict_data(input_obj : Diabetes):
    input_df={
        "Pregnancies":int(input_obj.Pregnancies),
        "Glucose":int(input_obj.Glucose),
        "BloodPressure":int(input_obj.BloodPressure),
        "BMI":float(input_obj.BMI),
        "DiabetesPedigreeFunction":float(input_obj.DiabetesPedigreeFunction),
        "Age":int(input_obj.Age)

    }
   
    try:
        predictions=predict_newpoint(input_df)
        return JSONResponse(status_code=200 , content={"message":predictions,})
    except Exception as e:
        return JSONResponse(status_code=500,content=str(e))

    




