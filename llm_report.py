import pandas as pd
import json
from typing import TypedDict

from langchain_ollama import ChatOllama
from langchain_openai import ChatOpenAI
from langchain_core.messages import SystemMessage, HumanMessage
from dotenv import load_dotenv

from modelling import ss, le, rf

"""**LLM**"""

load_dotenv(override=True)

def predict_customer(transactions, total_spend, avg_order, tickets):

  input = pd.DataFrame({
    "Transactions": [transactions],
    "Total_Spend_GBP": [total_spend],
    "Avg_Order_GBP": [avg_order],
    "Support_Tickets": [tickets] })

  input_transformed=ss.transform(input)

  prediction=rf.predict(input_transformed)
  output=le.inverse_transform(prediction)
  prob={str(category):round(float(probability),3) for category,probability in zip(le.classes_,rf.predict_proba(input_transformed)[0])}
 

  #output into LLm & generate structured output with json file

  #llm = ChatOpenAI(model="gpt-4.1-mini")
  llm = ChatOllama(model="llama3.2", temperature=0)

  class structure(TypedDict):
    Transactions:int
    Total_Spend_GBP:int
    Avg_Order_GBP: int
    Support_Tickets: int
    summary:str

  structured_llm=llm.with_structured_output(structure)

  prompt="""You're the summary writer. A classification model predicted a customer category.
You will be given the features, the predicted category and the probabilities.
Return the feature values unchanged and write a short one-sentence summary explaining the data and output."""

  final_output=structured_llm.invoke([SystemMessage(content=prompt), HumanMessage(content=f"Features: {input.iloc[0].to_dict()}\nPredicted category: {output[0]}\nProbability: {prob}")])


  with open("report.json", "w") as f:
    json.dump(final_output, f, indent=2)

  print(final_output)
