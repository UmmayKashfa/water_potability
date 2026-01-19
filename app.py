import pandas as pd
import numpy as np
import gradio as gr
import pickle

#main logic
with open("water_portability_pipeline.pkl","rb") as file:
    model = pickle.load(file)

#main logic
def predict_potability(ph,Hardness,Solids,Chloramines,Sulfate,
                    Conductivity,Organic_carbon,Trihalomethanes, 
                    Turbidity):
    input_df = pd.DataFrame([[
        ph,Hardness,Solids,Chloramines,Sulfate,
        Conductivity,Organic_carbon,Trihalomethanes, 
        Turbidity
    ]],
      columns=[
        'ph','Hardness','Solids','Chloramines','Sulfate',
        'Conductivity','Organic_carbon','Trihalomethanes', 
        'Turbidity'
    ])
    
    # Predict
    prediction = model.predict(input_df)[0]
    
    # Return formatted result (Clipped 0-5)
    return f"Predicted Water Potability: {np.clip(prediction, 0, 1)}"

#App Interface

inputs = [
    gr.Number(label="ph"),
    gr.Number(label="Hardness"),
    gr.Number(label="Solids"),
    gr.Number(label="Chloramines"),
    gr.Number(label="Sulfate"),
    gr.Number(label="Conductivity"),
    gr.Number(label="Organic_carbon"),
    gr.Number(label="Trihalomethanes"),
    gr.Number(label="Turbidity")

]

app = gr.Interface(
    fn=predict_potability,
      inputs=inputs,
        outputs="text", 
        title="Water Potability")

app.launch(share=True)