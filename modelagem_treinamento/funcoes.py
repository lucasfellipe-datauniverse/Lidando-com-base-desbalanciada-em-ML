# %%
# funcao que calcula varias metricas desejadas para avaliacao do modelo
# retorna um report com todas elas, podendo se quiser ser logadas no mlflow como nesse caso
def report_metrics(y_true, y_prob_pred, name_experiment, cohoart=0.5):
    y_pred = (y_prob_pred[:,1]>cohoart).astype(int)

    precision = metrics.precision_score(y_true, y_pred)
    accuracy = metrics.accuracy_score(y_true, y_pred)
    recall = metrics.recall_score(y_true,y_pred)
    auc = metrics.roc_auc_score(y_true, y_prob_pred[:,1])       

    report = {
    f'{name_experiment}_precision':precision,       
    f'{name_experiment}_accuracy':accuracy,
    f'{name_experiment}_recall':recall,
    f'{name_experiment}_auc':auc,        
    }
    
    return report