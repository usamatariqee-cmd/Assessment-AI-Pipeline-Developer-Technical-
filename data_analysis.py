#Import all the reuired libraries
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use("Agg")
import seaborn as sb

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
