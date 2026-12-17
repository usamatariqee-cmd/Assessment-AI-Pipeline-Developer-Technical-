#Import all the reuired libraries
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use("Agg")
import seaborn as sb
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import cross_val_score
from sklearn.metrics import accuracy_score
from typing import TypedDict

from langchain_ollama import ChatOllama
from langchain_openai import ChatOpenAI
import json
from langchain_core.messages import SystemMessage, HumanMessage
from dotenv import load_dotenv

"""**Data Analysis**"""

data=pd.read_csv('customer_transactions.csv')

data.head()

print('Data size=',data.size)
print('Data shape=',data.shape)
print('Rows=',data.shape[0], ',Cols=',data.shape[1])

data.describe().round(0)

data.info()

data.isnull().sum()

data['Plan_Tier'].value_counts()

"""###**---Plot the data---**

##Tier_Plan distribution
"""

#To show the relationship bw plan_tier vs no.of transactions
plt.figure(figsize=(10,8))
sb.barplot(data=data, x='Plan_Tier', y='Transactions', hue='Plan_Tier')

plt.title('Transactions by Plan Tier', fontsize=14, fontweight='bold')
plt.xlabel('Plan Categories')
plt.ylabel('Number of Transactions')
plt.legend(title='Plan_Tier Categories')

ax = plt.gca()
ax.set_axisbelow(True)

plt.grid(axis='y', linestyle='--', alpha=0.5)
plt.show()

"""##Data Distribution"""

#To show the data distribution
plt.figure(figsize=(10,8))
ax=0
for col in data.describe():
  ax+=1
  plt.subplot(2,2,ax)
  sb.histplot(x=data[col], kde=True)
  plt.title(f'{col} distribution')
  plt.subplots_adjust(hspace=0.5)

"""##Data Outliers"""

#To show the data distribution
plt.figure(figsize=(10,8))
ax=0
for col in data.describe():
  ax+=1
  plt.subplot(2,2,ax)
  sb.boxplot(x=data[col])
  plt.title(f'{col} distribution')
  plt.subplots_adjust(hspace=0.5)

"""#Relationship between Input and Output"""

#Relationship between Plean_Tier vs other cols
plt.figure(figsize=(10,8))
ax=0
for col in data.describe():
  ax+=1
  plt.subplot(2,2,ax)
  sb.scatterplot(x=data['Plan_Tier'], y=data[col], hue=data['Plan_Tier'])
  plt.title(f'Plan_tier Vs {col}')
  plt.subplots_adjust(hspace=0.5 , wspace=0.5)

"""##**Data Cleaning**

##Handling Null values
"""

data.isnull().sum()

print(data.isnull().mean()*100)

#There is just 1 Null value is present in the Avg_Order_GBP column
Avg_order=data['Avg_Order_GBP'].fillna(data['Avg_Order_GBP'].mean())

#To show the data distribution before and after Null value in col Avg_order_GBP
plt.figure(figsize=(10,5))

plt.subplot(1,2,1)
sb.histplot(x=data['Avg_Order_GBP'], kde=True)
plt.title(f'Avg_Order_GBP distribution with Null value')


plt.subplot(1,2,2)
sb.histplot(x=Avg_order, kde=True)
plt.title(f'Avg_Order_GBP distribution without Null value')
plt.subplots_adjust(wspace=0.5)

"""
######Conclusion: Avg_Order_GBP contained one missing value (about 5% of the data), which was imputed with the column mean. Comparing the distributions before and after imputation showed that the overall shape, skew and range were preserved, with only a marginal increase in the central peak, which is expected because the imputed value equals the mean. Given the very small proportion of imputed data, mean imputation is unlikely to have any meaningful effect on model training, so the imputed dataset was used for modelling."""

data['Avg_Order_GBP']=Avg_order

#Updated data with no null values
data.isnull().mean()

"""##Handle the Outliers

###Outliers
####We have seen above through box plots there are outliers in 2 columns (transcations & Total_Spend)
"""

#Find the outliers using limits: lower=Q1-1.5*IQR , Upper=Q3+1.5*IQR
# 1:Transactions
Q1_trans=data['Transactions'].quantile(0.25)
Q3_trans=data['Transactions'].quantile(0.75)
IQR_trans=Q3_trans-Q1_trans
lower_trans=Q1_trans-1.5*IQR_trans
upper_trans=Q3_trans+1.5*IQR_trans
print('---------Transaction Col---------', 'Q1=',Q1_trans,'\nQ3=',Q3_trans, '\nIQR=',IQR_trans)

# 2:Total_Spend_GBP
Q1_spend=data['Total_Spend_GBP'].quantile(0.25)
Q3_spend=data['Total_Spend_GBP'].quantile(0.75)
IQR_spend=Q3_spend-Q1_spend
lower_spend=Q1_spend-1.5*IQR_spend
upper_spend=Q3_spend+1.5*IQR_spend
print('---------Spend Col---------', 'Q1=',Q1_spend,'\nQ3=',Q3_spend, '\nIQR=',IQR_spend)
print("********************************/n")

outliers=data[(data['Transactions']<lower_trans) | (data['Transactions']>upper_trans) | (data['Total_Spend_GBP']>upper_spend) | (data['Total_Spend_GBP']<lower_spend)]
outliers

#Perform capping due to less data
#1: Transaction-col
new_trans_col=np.where(data['Transactions']>upper_trans, upper_trans, np.where(data['Transactions']<lower_trans, lower_trans, data['Transactions']))
new_spend_col=np.where(data['Total_Spend_GBP']>upper_spend, upper_spend, np.where(data['Total_Spend_GBP']<lower_spend, lower_spend, data['Total_Spend_GBP']))

data['Transactions']=new_trans_col
data['Total_Spend_GBP']=new_spend_col

#To show the data distribution after removing outliers
plt.figure(figsize=(10,3))
plt.subplot(1,2,1)
sb.boxplot(x=data['Transactions'])
plt.title(f'Transaction')

plt.subplot(1,2,2)
sb.boxplot(x=data['Total_Spend_GBP'])
plt.title(f'Total_Spend_GBP')
plt.subplots_adjust(hspace=0.5)

data.head(5)

"""##**Feature Engineering**

###Extract the Feature & Target columns
"""

X=data[['Transactions',	'Total_Spend_GBP'	,'Avg_Order_GBP'	,'Support_Tickets']]
Y=data['Plan_Tier']

"""###Train Test Split"""

x_train, x_test, y_train, y_test=train_test_split(X,Y,random_state=42, test_size=0.4)

"""###StandardScaler"""

ss=StandardScaler()
#feature trandformation
x_train_tranformed=ss.fit_transform(x_train)
x_test_tranformed=ss.fit_transform(x_test)

"""###Encode Categorical cols/values into Numerical"""

#Only 1 col(Plan_Tier) need to encode into numerical
le=LabelEncoder()
y_train_tranformed=le.fit_transform(y_train)
y_test_tranformed=le.fit_transform(y_test)

"""##**Model Building**"""

lr=LogisticRegression()
kn=KNeighborsClassifier()
rf=RandomForestClassifier()

models=[('lr', lr) , ('kn', kn) , ('rf', rf)]
print("---------Model's Accuracy Score--------------")
for model in models:
  result=cross_val_score(model[1], x_train_tranformed, y_train_tranformed, cv=3, scoring='accuracy')
  print(model[0], np.round(np.mean(result)*100,1))
print("---------------------------------------------/n")
"""###Select the Random Forest model for model building due to its high accuracy score"""

rf.fit(x_train_tranformed, y_train_tranformed)
prediction=rf.predict(x_test_tranformed)

print("--------------------------------------------")
print('Model_Accuracy_score=', accuracy_score(y_test_tranformed, prediction)*100,'%')
print("--------------------------------------------/n")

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


#----------------Prediction--------------
predict_customer(25	,3000	,50 ,2)

