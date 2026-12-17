import numpy as np
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import cross_val_score
from sklearn.metrics import accuracy_score

from data_cleaning import data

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
x_test_tranformed=ss.transform(x_test)  # FIX: was fit_transform (refit scaler on test data)

"""###Encode Categorical cols/values into Numerical"""

#Only 1 col(Plan_Tier) need to encode into numerical
le=LabelEncoder()
y_train_tranformed=le.fit_transform(y_train)
y_test_tranformed=le.transform(y_test)  # FIX: was fit_transform

"""##**Model Building**"""

lr=LogisticRegression()
kn=KNeighborsClassifier()
rf=RandomForestClassifier()

models=[('lr', lr) , ('kn', kn) , ('rf', rf)]
print("---------Model's Accuracy Score--------------")
for model in models:
  result=cross_val_score(model[1], x_train_tranformed, y_train_tranformed, cv=3, scoring='accuracy')
  print(model[0], np.round(np.mean(result)*100,1))
print("---------------------------------------------\n")  # FIX: was /n
"""###Select the Random Forest model for model building due to its high accuracy score"""

rf.fit(x_train_tranformed, y_train_tranformed)
prediction=rf.predict(x_test_tranformed)

print("--------------------------------------------")
print('Model_Accuracy_score=', accuracy_score(y_test_tranformed, prediction)*100,'%')
print("--------------------------------------------\n")  # FIX: was /n
