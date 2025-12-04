# aqui foi feito o modelagem/treinamento do modelo
# usando ClassWeight como tecnica de balanceamento

# %%
import pandas as pd
from sklearn import model_selection
from sklearn import ensemble
from sklearn import metrics
from sklearn import pipeline
import mlflow
from scipy.stats import randint, uniform
from funcoes import report_metrics


# %%
dados = pd.read_csv('C:\dtf\CSs\practice\ml_scoring_credit\data\default_of_credit_card_clients.csv')
dados.head()

# %%
dados.describe()

# %%
x = dados.iloc[:,1:24]
y = dados['default payment next month']

# %%
xtrain, xtest, ytrain, ytest = model_selection.train_test_split(x, 
                                                                y,
                                                                random_state = 42,
                                                                test_size =  0.3,
                                                                stratify = y                                                                
                                                                )

# %%
mlflow.set_tracking_uri(uri='http://127.0.0.1:8080')
mlflow.set_experiment(experiment_id=581735083217820918)
mlflow.autolog()

# %%
params = {
'max_depth':randint(5,20),  
'min_samples_leaf':randint(1,10),  
#'max_features':['sqrt', 'log2', 0.5, 0.8], 
'n_estimators':randint(500, 1500),  
'ccp_alpha':uniform(0.00, 0.03) 
}

# %%
with mlflow.start_run():
    model = ensemble.RandomForestClassifier(random_state=42, class_weight='balanced')

    #grid_model = model_selection.GridSearchCV(
    #        model,
    #        param_grid=params,
    #        cv=5,
    #        scoring='recall',
    #        return_train_score=True,
    #        n_jobs=-1                
    #)

    grid_model = model_selection.RandomizedSearchCV(model,                                        
                                        param_distributions=params,
                                        n_iter=30,   
                                        scoring='recall',
                                        return_train_score=True,
                                        n_jobs=-1,
                                        cv=5                                                                          
                                        )

    grid_model.fit(xtrain, ytrain)
    y_train_proba = grid_model.predict_proba(xtrain)
    y_test_proba = grid_model.predict_proba(xtest)

    report = {}
    report.update(report_metrics(ytrain, y_train_proba, 'treino'))
    report.update(report_metrics(ytest, y_test_proba, 'teste'))
    
    mlflow.log_metrics(report) # forçando o log dos meus resultados(alem dos padrões do autolog)
    
    results = pd.DataFrame(grid_model.cv_results_)
    best_index = results["rank_test_score"].idxmin()
    # best_mean_train_recall, best_mean_test_recall melhor recall medio dos folds de treino e teste respectivamente
    # best_std... desvio padrao da media do recall
    mlflow.log_metric("best_mean_train_recall", results.loc[best_index, "mean_train_score"])
    mlflow.log_metric("best_mean_test_recall", results.loc[best_index, "mean_test_score"])
    mlflow.log_metric("best_std_train_recall", results.loc[best_index, "std_train_score"])
    mlflow.log_metric("best_std_test_recall", results.loc[best_index, "std_test_score"])
