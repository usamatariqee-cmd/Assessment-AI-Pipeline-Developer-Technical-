import numpy as np
import matplotlib.pyplot as plt
import seaborn as sb

from data_analysis import data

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
print("********************************\n")  # FIX: was /n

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
