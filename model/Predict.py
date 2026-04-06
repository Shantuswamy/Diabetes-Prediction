import pickle
import pandas as pd


with open("model/Diabetes_model.pkl","rb") as file:
    model=pickle.load(file)


model_version="1.0.0"

class_labels=model.classes_.tolist()

def predict_newpoint(newinput:dict):
    df=pd.DataFrame([newinput])
    # 

    predictions=int(model.predict(df)[0])

    probablities=model.predict_proba(df)[0]
    confidence=round(max(probablities)*100,2)
    


    result = "Diabetec" if predictions == 1 else "Non-diabetec"

    return {
        "Predictions" : predictions,
        "label" : result,
        "confidence" : confidence,
        "class labels":round(probablities.tolist()[1],2)
    }