import pandas as pd
from sklearn.linear_model import Lasso
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
 
"""Se traen aquí los modelos óptimos de la investigación """

df_train = pd.read_csv("train_clean.csv")
df_test = pd.read_csv("test_clean.csv")
    
def obtener_predicciones_modelo1(df_train,df_test):


    X_train = df_train.drop(columns=['T3']).values.astype(float)
    y_train = df_train['T3'].values.astype(float)
    X_test = df_test.values.astype(float)

    modelo = Lasso(alpha=0.1)
    modelo.fit(X_train, y_train)

    predicciones = modelo.predict(X_test)
    
    predicciones = np.clip(predicciones, 0, 20) #(por si algún valor menor que 0 o mayor que 20)

    #se redondea 
    predicciones = np.round(predicciones, decimals=1)


    return predicciones.tolist()

def obtener_predicciones_modelo2(df_train,df_test):

    X_train = df_train.drop(columns=['T3', 'T1', 'T2']).values.astype(float)
    y_train = df_train['T3'].values.astype(float)
    X_test = df_test.drop(columns=['T1', 'T2']).values.astype(float)

    hgb_model = HistGradientBoostingRegressor(
        max_iter=1000,
        learning_rate=0.1,
        max_depth=2,
        random_state=1
    )

    hgb_model.fit(X_train, y_train)

    y_pred = hgb_model.predict(X_test)

    y_pred = np.clip(y_pred, 0, 20)

    y_pred = np.round(y_pred, decimals=1)

    return y_pred.tolist()


predicciones_modelo1 = obtener_predicciones_modelo1(df_train,df_test)
predicciones_modelo2 = obtener_predicciones_modelo2(df_train,df_test)

submission = pd.DataFrame({
    'Modelo_i': predicciones_modelo1,
    'Modelo_ii': predicciones_modelo2
})

submission.to_csv('predicciones_finales.csv', index=False)
