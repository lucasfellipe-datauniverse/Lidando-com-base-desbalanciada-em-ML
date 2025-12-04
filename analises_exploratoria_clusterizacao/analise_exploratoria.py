# aqui foi feita uma analise exploratoria para entender as distribuicoes e voolume dos dados
# tambem entender o quao desbalanceada esta a base

# %%
from tkinter import Y
import pandas as pd
import matplotlib.pyplot as plt

# %%
dados_km = pd.read_csv('C:\dtf\CSs\practice\ml_scoring_credit\data\default_of_credit_card_clients.csv')
dados_km.head()

# %%
dados_km.describe()

# %%
def box_plot_cols(table):
    for col in table.columns:
        plt.boxplot(table[f'{col}'])
        plt.title(col)
        plt.show()  

# %%
xs = dados_km.iloc[:,1:24]
box_plot_cols(xs)

# %%
plt.boxplot(x=dados_km['default payment next month'], y=dados_km['PAY_AMT4'])
plt.show()

# %%
dados_km.columns
