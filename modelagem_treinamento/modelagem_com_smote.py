# %%
import pandas as pd
from sklearn import model_selection
from sklearn import ensemble
from sklearn import metrics
from sklearn.model_selection import StratifiedKFold
import mlflow
from scipy.stats import randint, uniform
from imblearn.over_sampling import SMOTE
from sklearn.model_selection import StratifiedKFold
from imblearn.pipeline import Pipeline as pipe_balanced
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
with mlflow.start_run():
    base_model = ensemble.RandomForestClassifier(random_state=42)

    # pipeline correto (do imblearn!)
    workflow = pipe_balanced([
        ('smote', SMOTE(random_state=42)),
        ('model', base_model)
    ])

    # hiperparâmetros
    params = {
       'model__n_estimators': randint(500, 1500), 
       'model__max_depth': randint(5, 25),
       'model__ccp_alpha': uniform(0.00, 0.03) 
    }

    # cross-validation estratificada
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    # Random Search
    grid_model = model_selection.RandomizedSearchCV(
        estimator=workflow,
        param_distributions=params,
        n_iter=30,
        scoring='recall',
        return_train_score=True,
        n_jobs=-1,
        cv=cv,
        random_state=42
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

# %%
results.head()


