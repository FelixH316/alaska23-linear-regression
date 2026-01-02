import pandas as pd

# Leyendo los datos
datos = pd.read_csv("../datasets/precios_casas.csv")
datos.head(2)

# Cuales factores fueron colectados
datos.info()

datos = datos.drop(columns="Id")
datos.info()

"""
CORRELACIÓN
¿Cuáles factores están relacionados con el precio de la casa?
    ¿Cómo es esa relación? El coeficiente de correlación de Pearson
    nos permite medir la realación lineal entre variables, ofreciendo
    una escala que varía de -1 a 1, la cual interpretamos según su intesidad
    y dirección:

    -1: correlación negativa perfecta, a medida que una variable aumenta, la otra disminuye.
    0 : no hay relación lineal entre las variables.
    +1: correlación positiva perfecta, a medida que una variable aumenta, la otra también aumenta.
"""
corr = datos.corr()

corr["precio_de_venta"]

"""
ACTIVIDAD
¿Cuáles factores estan más correlacionados?
1° capacidad_carros_garage
2° area_primer_piso
3° cantidad_banos
.
A° calidad_de_cocina_excelente
P° area_segundo_piso
U° tiene_segundo_piso
"""

"""
RELACIONANDO VARIABLES
"""
# Importando los paquetes para la visualización
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px

# ¿Cómo se relaciona el área construida y el precio del inmueble?
plt.scatter(datos['area_primer_piso'], datos['precio_de_venta'])
plt.axline(xy1=(40,300000), xy2=(175,1500000), color='red')
plt.title("Relación entre el precio y el área")
plt.xlabel("Área en m")
plt.ylabel("Precio en USD")
plt.show()

"""
MEJOR RECTA
"""

# ¿Cuál es la recta que mejor se ajusta a esta relación?
px.scatter(datos, x='area_primer_piso', y='precio_de_venta', trendline_color_override='red', trendline='ols')

"""
**********
SECTION 2
**********
"""

"""
EXPLICANDO LA RECTA
Ajustamos una recta entre los m^2 del primer psio y el precio de la casa.
Queremos explicar el precio de la casa a partir de su tamaño, por eso 
decimos que:

    ¬ Variable explicativa/independiente: Área del primer piso
    ¬ Variable de respuesta/dependiente: Precio de la casa
"""
sns.distplot(datos["precio_de_venta"],kde=True, color="green")
plt.title("Distribución del precio de venta de las casas")
plt.show()


"""
SEPARANDO DATOS PARA ENTRENAMIENTO Y PARA PRUEBA
El conjunto de entrenamiento se utiliza para ajustar el modelo, mientras
que el conjunto de prueba se usa para evaluar su desempeño ...
predecir precios de viviendas no vistos durante el entrenamiento, lo
que ayuda a generalizar el modelo.
"""
from sklearn.model_selection import train_test_split

y = datos["precio_de_venta"]
X = datos.drop(columns="precio_de_venta")

# test_size 30% from the dataset
# random_state garantiza la reproductibilidad de la segregación de los datos, es semilla
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=230)

# Datos de entrenamiento para usar la ecuación
df_train = pd.DataFrame(X_train)        # Creamos un dataframe de entrenamiento con las vars independ
df_train["precio_de_venta"] = y_train   # Y le agregamos la columan de variables dependientes

# import ols
from statsmodels.formula.api import ols

# ajustando el primer modelo
modelo_0 = ols("precio_de_venta ~ area_primer_piso", data=df_train).fit()

"""
ANALIZANDO LOS COEFICIENTES
Intensidad, dirección y significancia
"""
# Visualizando los parámetros
modelo_0.params
# Cuando el área es 0 el valor es: 152,909.2883 USD
# Por cada m^2 el precio aumenta: 6793.6416 USD

# El resumen del modelo
print(modelo_0.summary())
# std err: es el desvio estandar
# P > |t|: es el valor P y debe tender a 0 para garantizar que le modelo explica el precio de la casa

"""
EXPLICABILIDAD DEL MODELO
¿En qué medida la variación del área explica los diversos precios de
    las casas?

En este caso, recurrimos a la métrica R^2, el coeficiente de determinación.
    El R^2 varía de 0 a 1, donde 1 indica un ajuste perfecto del modelo
    a los datos, es decir, todas las variaciones en la variable dependiente
    son explicadas por las variables independientes en el modelo. Por otro
    lado, un R^2 de 0 indica que el modelo no explica ninguna variabilidad
    en la variable dependiente."""
# Observando el R^2
explicabilidad = modelo_0.rsquared
# Es decir un 37.728% del precio de la casa es explicado por el área del 1er piso
# Por tanto hay un 62.xxx% que depende de otras variables que tendremos que considerar
# Para acercarnos al 100%

"""
ENTENDIENDO EL RESÍDUO
"""
# ¿Quiénes son los residuos?
modelo_0.resid
# El residuo es la diferencia el valor de un punto de nuestro dataset de
#   la variable dependiente y el punto más cercano de nuestra grafica
#   (recta en este caso), entonces entre más cercano a 0 mejor y por tanto
#   la distribución de residuos la deberiamos ver cercana a 0 para descernir
#   un buen modelo de uno malo.

# ¿Cómo están distribuidos?
modelo_0.resid.hist()
plt.title("Distribución de los residuos")
plt.show()
# Vemos que tenemos cerca de 450 inmuebles negativos, esto quiere decir
#   que este modelo no es muy bueno, porque esta muy dispareja la distribución
#   de residuos, también hay que considerar el tamaño del dataset y que el residuo
#   en el eje X esta en 1x10^6.

"""
OBTENIENDO EL R^2 DE LA PREVISIÓN
"""
# Definiendo la 'Y' prevista
y_predict = modelo_0.predict(X_test)
# Usando datos que el modelo nunca vio, porque no entreno con ellos

# Importando el r2_score
from sklearn.metrics import r2_score

print(f"El coeficiente de determinación R^2 para el modelo con los datos \nde prueba es de: {round(r2_score(y_test, y_predict), 2)}")
# Entonces la explicabilidad es de 39% por tanto no es bueno,
#   considerando que solo usamos el área del primer piso

"""
**********
SECTION 3
**********
"""

"""
AÑADIENDO OTRAS CARACTERÍSTICAS
El modelo con un solo factor nos mostró un R^2 de 0.38 es decir,
    aproximadamente el 38% de la variación observada en los precios
    de las casas puede explicarse por la variación en el área.

Esto indica que aún existe una cantidad significativa de variación
    que no está siendo capturada por este modelo específico.
    Analizaremos otros factores para explicar el precio de las casas.
"""

"""
ANALIZANDO FACTORES
"""
# ¿Cuáles otras características podrían explicar el precio de los inmuebles?
sns.pairplot(datos)
# Esto es útil para ver como se relacionan las variables entre si a través de
#   diagramas de dispersión

# Vamos a analizar solamente algunas y_vars contra "precio_de_venta"
sns.pairplot(datos, y_vars=["area_primer_piso",
                            "area_segundo_piso",
                            "cantidad_banos"],
                    x_vars="precio_de_venta")

"""
AÑADIENDO FACTORES AL MODELO
"""
# Importando la api de statsmodels
import statsmodels.api as sm

# Añadiendo una constante
X_train = sm.add_constant(X_train)
X_train.head()

X_train.columns

# Creando el modelo de regresión (con todas las variables): saturado
modelo_1 = sm.OLS(y_train, X_train[['const', 'area_primer_piso', 'tiene_segundo_piso', 'area_segundo_piso',
                                    'cantidad_banos', 'capacidad_carros_garage',
                                    'calidad_de_cocina_excelente']]).fit()
# Ordinary Least Squares

# Modelo sin el área del segundo piso
modelo_2 = sm.OLS(y_train, X_train[['const', 'area_primer_piso',
                                    'tiene_segundo_piso',
                                    'cantidad_banos', 
                                    'capacidad_carros_garage',
                                    'calidad_de_cocina_excelente']]).fit()

# Modelo sin la información del garage y sin el área del 2do piso
modelo_3 = sm.OLS(y_train, X_train[['const', 'area_primer_piso',
                                    'tiene_segundo_piso',
                                    'cantidad_banos',
                                    'calidad_de_cocina_excelente']]).fit()

# Resumen de modelos
modelos = [modelo_0, modelo_1, modelo_2, modelo_3]
for i, j in enumerate(modelos):
    print(f"\n*********************************************************\n\r\
            ********* El modelo {i} tiene el siguiente resumen **********\n\r\
            *********************************************************")
    print(j.summary(), "\n\n")

# Only R^2
for i, j in enumerate(modelos):
    # print(type(j))
    print(f"El coeficiente de determinación R^2 del modelo {i}: {j.rsquared.round(2)}")
# Es mejor escoger solo una variable, en caso de multicolinearidad
#   como en el caso de tiene_segundo_piso y area_segundo_piso
#   tipo pleonasmo, es mejor usar variables que tienen efectos
#   aislados, por tanto el modelo_1 y modelo_2 se tiene que
#   descartar por sus coeficientes en dichas variables

"""
COMPARANDO LOS MODELOS
"""
# ¿Cuántos parámetros tiene el modelo?
modelo_3.params

"""
**********
SECTION 4
**********
"""

"""
PRECIFICANDO LAS CASAS
Obteniendo el R^2 de la previsión
"""
# Añadiendo una constate en X_test
X_test = sm.add_constant(X_test)
X_test.head(2)

# Previsión con el modelo 3
prevision_3 = modelo_3.predict(X_test[['const', 'area_primer_piso',
                                    'tiene_segundo_piso',
                                    'cantidad_banos',
                                    'calidad_de_cocina_excelente']])

# ¿Cuál es el R^2 de la previsión?
print(f"El coeficiente de R^2 de la base de previsión es: {modelo_3.rsquared.round(2)}")

# ¿Cuál es el R^2 del entrenamiento?
print(f"El coeficiente de R^2 con respecto a la base de entrenamiento es: {round(r2_score(y_test, prevision_3), 2)}")
# La idea es que nuestra prevision a la manera que se hizo con los datos de entrenamiento,
#   quiere decir que nuestro modelo esta generalizando bien con datos que no ha visto
#   entonces podemos seguir avanzando con este modelo.

"""
PRECIFICANDO UNA CASA
Ahora compararemos nuestro modelo cuanto predice para una casa nueva en
    base a sus caracteristicas
"""
# Nuevo inmueble
datos.columns
nuevo_inmueble = pd.DataFrame({"const":[1], # add constant 
                               "area_primer_piso": [120],
                               "tiene_segundo_piso": [1],
                               "cantidad_banos": [2],
                               "calidad_de_cocina_excelente": [0]})

# ¿Cuál es el precio del inmueble de acuerdo al modelo 0?
modelo_0.predict(nuevo_inmueble["area_primer_piso"]).round(2)

# ¿Cuál es el precio del inmuble de acuerdo con el modelo 3?
modelo_3.predict(nuevo_inmueble).round(2)
modelo_3.params

"""
PRECIFICANDO VARIAS CASAS
"""
# Leyendo varias casas
nuevas_casas = pd.read_csv("../datasets/nuevas_casas.csv", sep=';')
nuevas_casas.head(5)
nuevas_casas.drop(columns="Casa", inplace=True)
nuevas_casas.head(5)

# Añandiendo una constante
nuevas_casas = sm.add_constant(nuevas_casas)

# ¿Cuál es el precio de estas nuevas casas?
precio_casas = pd.DataFrame()
precio_casas["Precio de Venta"] = modelo_3.predict(nuevas_casas).round(2)
precio_casas

nuevas_casas["precio_de_venta"] = modelo_3.predict(nuevas_casas).round(2)
nuevas_casas

"""
**********
SECTION 5
**********
"""

"""
5° INVESTIGANDO EL MODELO
MULTICOLINEARIDAD
Cuando dos o más cosas que estás intentando estudiar son tan parecidas
    que es difícil determinar cuánto está influyendo cada una de ellas
    en el resultado
"""
# Importar el VIF de statsmodel
from statsmodels.stats.outliers_influence import variance_inflation_factor as vif
explicativas_1 = ['const', 'area_primer_piso', 'tiene_segundo_piso',
                  'area_segundo_piso', 'cantidad_banos', 
                  'capacidad_carros_garage', 'calidad_de_cocina_excelente']
explicativas_2 = ['const', 'area_primer_piso', 'tiene_segundo_piso',
                  'cantidad_banos', 'capacidad_carros_garage', 
                  'calidad_de_cocina_excelente']
explicativas_3 = ['const', 'area_primer_piso', 'tiene_segundo_piso',
                  'cantidad_banos', 'calidad_de_cocina_excelente']

# VIF 1
vif_1 = pd.DataFrame()
vif_1["variables"] = explicativas_1
vif_1["vif"] = [vif(X_train[explicativas_1], i) for i in range(len(explicativas_1))]
vif_1
# Cuando el valor de VIF es superior a 5 existe colinearidad
# Cuando es menor a 5 no existe colinearidad

# VIF 3
vif_3 = pd.DataFrame()
vif_3["variables"] = explicativas_3
vif_3["vif"] = [vif(X_train[explicativas_3], i) for i in range(len(explicativas_3))]
vif_3

"""
ANÁLISIS DE RESIDUOS
Residuos: La discrepancia entre los valores reales y los valores que el
    modelo predice para los mismos puntos de datos.
"""
# Previsión de los valores de entrenamiento X_train[explicativas_3]
y_previsto_train = modelo_3.predict(X_train[explicativas_3])

# Generando un scatter plot entre y_previsto e y_train
fig = px.scatter(x=y_previsto_train, y=y_train, title="Valor previsto vs Real",
                 labels={'x': 'Valor Previsto', 'y': 'Valor Real'})
fig.show()

# Residuos
residuos = modelo_3.resid
fig = px.scatter(x=y_previsto_train, y=residuos, title="Valor previsto vs Residuos",
                 labels={'x': 'Valor Previsto', 'y': 'Residuos'})
fig.show()

# Despues de 1.5 M, empezamos a tener una varianza de errores que no es
#   constante, indica que no existe heterocedasticidad y que mi modelo
#   no esta funcionando de la forma más adecuada