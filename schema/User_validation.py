from pydantic import BaseModel,Field
from typing import  Annotated,Optional







class Diabetes(BaseModel):
    Pregnancies:Annotated[Optional[int],Field(default=0)]
    Glucose:Annotated[int,Field(...,description="Glucose level of the person" , examples=[60],gt=0)]
    BloodPressure:Annotated[int,Field(...,description="Blood Pressure of the person",examples=[60],gt=0)]
    BMI:Annotated[float,Field(...,description="BMI of the person")]
    DiabetesPedigreeFunction:Annotated[float,Field(...,description="Diabetes Pedigree Function of the person")]
    Age:Annotated[int,Field(...,description="age of the person",gt=10)]