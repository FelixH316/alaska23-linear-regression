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
