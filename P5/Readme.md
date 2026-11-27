## Práctica 5. Detección y caracterización de caras

**Autores:**  [Naiara Díaz Hernández](https://github.com/Naiara262005) y [Alejandro José Martel Torres](https://github.com/AlejandroMartel1)
### Contenidos

[Descripción del trabajo](#descripción-del-trabajo)  
[Equipo de pruebas](#equipo-de-pruebas)  
[Tarea 1. Modelo biométrico: reconocimiento de emociones](#tarea-1-modelo-biométrico-reconocimiento-de-emociones)  
[Tarea 2. Prototipo 1: ¡Imita la emoción!](#tarea-2-prototipo-1-imita-la-emoción)  
[Tarea 3. Prototipo 2: Cara prestada](#tarea-3-prototipo-2-cara-prestada)  
[Extras](#extras)  
[Reflexión final](#reflexión-final)  
[Fuentes y herramientas utilizadas](#fuentes-y-herramientas-utilizadas)

### Descripción del trabajo

La práctica 5 propone desarrollar dos prototipos que reaccionen a la información extraída de la cara. El primero debe apoyarse en un modelo biométrico entrenado por nosotros, con una aplicación distinta al ejemplo de clasificación por género, y el segundo es de temática libre. El trabajo se reparte en dos archivos. El cuaderno entregado (*P5.ipynb*) reúne el entrenamiento y la evaluación del modelo, todas las cifras de este documento salen de la ejecución del mismo. Los dos prototipos están en *prototipos.py*, junto con las funciones de detección, recorte y clasificación que comparten. El cuaderno evalúa esas mismas funciones, de modo que lo que medimos en él es exactamente lo que se ejecuta después con la webcam.

- **Tarea 1:** modelo de reconocimiento de emociones entrenado con FER-2013 y FER+. Entrenamos un modelo clásico (descriptores HOG y LBP con una SVM) y una red convolucional propia, en ambos casos con las mismas imágenes y con dos versiones distintas de las etiquetas.
- **Tarea 2:** *¡Imita la emoción!*, un juego para una o dos personas en el que nuestro modelo puntúa lo bien que cada jugador pone la emoción que aparece en pantalla.
- **Tarea 3:** *Cara prestada*, un prototipo que sustituye en tiempo real la cara de quien use el filtro por la de una persona que no existe, de forma que sigue sus gestos, y que también puede intercambiar las caras de dos personas.
- **Extras:** comparativa entre el modelo clásico y la red neuronal (resultados, facilidad y velocidad) y comparativa con `DeepFace.analyze`.

Todo lo que genera el cuaderno se guarda en la carpeta `resultados/`, que contiene las figuras que aparecen en este documento. En `modelos/` están el modelo de landmarks de MediaPipe, nuestra red entrenada y su historial de entrenamiento, y en `imagenes/`, las caras que usa el segundo prototipo.

<br>
<br>
<p align="center">
  <img src="gif/gif-imita-emocion.gif" width="360">
  <img src="gif/gif-cara-prestada.gif" width="360">
  <br>
  <em>Representación de ambos prototipos.</em>
</p>
<br>

Para reproducir el trabajo hacen falta dos ficheros que no subimos al repositorio: `fer2013.csv`, de la [competición de Kaggle *Challenges in Representation Learning: Facial Expression Recognition*](https://www.kaggle.com/c/challenges-in-representation-learning-facial-expression-recognition-challenge/data), y `fer2013new.csv`, del [repositorio de FER+ de Microsoft](https://github.com/microsoft/FERPlus), que deben colocarse en `data/fer2013/` y `data/ferplus/` respectivamente.

Además, como el repositorio se comparte, desde el principio decidimos no utilizar imágenes de nuestras propias caras en ninguna fase del trabajo. El modelo se entrena y se evalúa únicamente con FER-2013, las caras prestadas pertenecen a personas que no existen (están generadas por IA) y los prototipos no guardan ninguna imagen.

### Equipo de pruebas

Como los tiempos cambian mucho de un equipo a otro, indicamos dónde se ha ejecutado cada parte. El cuaderno, incluido el entrenamiento de la red neuronal, se ejecutó en un entorno en la nube con 2 núcleos de CPU, mientras que los prototipos los probamos en nuestro ordenador. Ninguno de los dos tiene GPU, así que todo funciona solo con la CPU. Los resultados de los modelos no dependen del equipo, pero los tiempos sí, y los que damos en este documento corresponden al entorno en la nube, bastante más modesto que nuestro ordenador.

<div align="center">

| Elemento | Cuaderno | Prototipos |
|:---:|:---:|:---:|
| Plataforma | Entorno en la nube (Linux) | Windows 11 |
| CPU | Intel Xeon @ 2.10 GHz (2 núcleos lógicos) | Intel Core i7-12700 |
| RAM | 7.8 GB | 32 GB |
| GPU | No | No |

| Software | Python 3.13.18, TensorFlow 2.21.0 (Keras 3.15.1), scikit-learn 1.9.1, scikit-image 0.26.0, MediaPipe 0.10.32, OpenCV 5.1.0, DeepFace 0.0.105 | Python 3.13, TensorFlow 2.21.0 (Keras 3.15.1), MediaPipe 1.2.3, OpenCV 5.1.0 |

</div>

En nuestro ordenador, con Windows, nos encontramos un problema de instalación que conviene mencionar: TensorFlow no se podía instalar hasta que activamos las rutas largas del sistema (`LongPathsEnabled`), porque algunos archivos internos del paquete tienen rutas de más de 260 caracteres.


### Tarea 1. Modelo biométrico: reconocimiento de emociones

Para el modelo biométrico elegimos el reconocimiento de emociones, porque nos permitía crear un prototipo interactivo y porque su dataset de referencia, FER-2013, tiene una particularidad que nos permitió plantear algo más que el simple entrenamiento de un clasificador.

**Dataset**

FER-2013 contiene 35887 caras en escala de grises, recogidas de internet y etiquetadas con 7 emociones. Cada imagen la etiquetó una sola persona, y se sabe que el dataset tiene bastantes errores. Años después, Microsoft publicó FER+, que vuelve a etiquetar exactamente las mismas imágenes con los votos de 10 anotadores. FER+ no incluye imágenes, solo los votos, ordenados igual que `fer2013.csv`, así que en el cuaderno comprobamos que las dos tablas tienen el mismo número de filas y la misma partición en cada una de ellas antes de unirlas.

A cada imagen le asignamos en FER+ la emoción más votada, descartando las 1776 en las que hay empate. Lo primero que hicimos fue comparar las dos versiones, y el resultado nos sorprendió: solo coinciden en el 64.5 % de las imágenes.

<p align="center">
  <img src="resultados/1_fer_vs_ferplus.png" width="750">
  <br>
  <em>Etiqueta original de FER-2013 (filas) frente a la emoción más votada en FER+ (columnas), en porcentaje de cada fila.</em>
</p>

Además, los desacuerdos no son aleatorios, sino muy sistemáticos. Solo el 14 % de las caras etiquetadas como miedo siguen siendo miedo para los 10 anotadores, y la mayoría de las caras tristes (51 %) y casi un tercio de las enfadadas (30 %) son, según FER+, caras neutrales. Esto nos llevó a plantear la práctica como un experimento: entrenar los mismos modelos, con las mismas imágenes, cambiando únicamente las etiquetas.

<p align="center">
  <img src="resultados/1_desacuerdos.png" width="800">
  <br>
  <em>Ejemplos en los que las dos versiones no coinciden. En todos ellos, al menos 7 de los 10 anotadores de FER+ eligieron la misma emoción.</em>
</p>

Trabajamos con cinco emociones: enfado, alegría, tristeza, sorpresa y neutral. Descartamos el asco porque solo tiene 547 imágenes en todo FER-2013, y el miedo porque es la emoción peor etiquetada y, además, resulta difícil de poner a propósito en un juego. Tampoco usamos las categorías de FER+ que no existen en FER-2013 (desprecio, desconocido y «no es una cara»). Para que cualquier diferencia entre modelos se deba a las etiquetas y no a las imágenes, nos quedamos solo con las imágenes en las que ambas versiones asignan una de estas cinco emociones. Son 28284 imágenes, el 78.8 % del total, y en ellas las dos etiquetas coinciden en el 75.0 % de los casos. Mantuvimos la partición original del dataset:

<div align="center">

| Partición | Uso | Imágenes |
|:---:|:---:|:---:|
| Training | entrenamiento | 22607 |
| PublicTest | validación (elección de hiperparámetros y de modelo) | 2858 |
| PrivateTest | test (una sola evaluación, al final) | 2819 |

</div>

Las mismas imágenes de entrenamiento quedan repartidas de forma muy distinta según la versión de las etiquetas. Con FER+, enfado y tristeza pierden casi la mitad de sus ejemplos, mientras que neutral pasa a ser la clase más numerosa:

<div align="center">

| Etiquetas | Enfado | Alegría | Tristeza | Sorpresa | Neutral |
|:---:|:---:|:---:|:---:|:---:|:---:|
| FER-2013 | 3497 | 7078 | 4379 | 2941 | 4712 |
| FER+ | 1973 | 7290 | 2473 | 2799 | 8072 |

</div>

Como las clases quedan desequilibradas, todos los modelos se entrenan con pesos por clase y, además de la tasa de acierto (*accuracy*), medimos la F1 macro, que da el mismo peso a las cinco emociones. Para evaluar usamos siempre FER+ como referencia, porque recoge el voto de 10 personas. También separamos en el test las caras claras, aquellas en las que al menos 8 de los 10 anotadores coinciden (el 62 % del test), de las ambiguas, ya que no tiene la misma importancia fallar una cara que cualquiera reconoce sin dudar que una en la que ni siquiera los anotadores se ponen de acuerdo.

**Modelo clásico: HOG + LBP con SVM**

Partimos del esquema del cuaderno de clase, que consiste en describir cada cara con un vector de características y clasificarlo con una SVM. En una primera versión del cuaderno comparamos varios descriptores, entrenando con 6000 caras y midiendo sobre la partición de validación:

<div align="center">

| Descriptor | Accuracy (val) | F1 macro (val) |
|:---:|:---:|:---:|
| Píxeles + PCA | 0.560 | 0.478 |
| HOG, bloques de 1×1 | 0.619 | 0.523 |
| HOG, bloques de 2×2 | 0.675 | 0.589 |
| LBP uniforme, rejilla de 6×6 | 0.552 | 0.460 |
| LBP `nri_uniform`, rejilla de 4×4 | 0.674 | 0.572 |
| **HOG + LBP** | **0.714** | **0.622** |

</div>

La combinación de ambos descriptores gana con claridad, y creemos que se debe a que se complementan. HOG (9 orientaciones, celdas de 8×8 y bloques de 2×2, 900 valores) describe la forma de cejas, ojos y boca, mientras que LBP (8 vecinos, radio 1 y una rejilla de 4×4, 944 valores) describe la textura de la piel, es decir, las arrugas y los pliegues que aparecen con cada expresión.

Los 1844 valores resultantes pasan por un `StandardScaler`, una PCA y una SVM de kernel RBF con pesos por clase. Los hiperparámetros los buscamos con `GridSearchCV`, con validación cruzada de 3 particiones sobre esas 6000 caras, y lo hicimos por separado para cada versión de las etiquetas, ya que de lo contrario la comparación favorecería a la versión con la que se hubieran ajustado. Con las etiquetas de FER-2013 se eligió una PCA de 150 componentes, C = 3 y gamma = 0.001, y con las de FER+, una PCA de 250 componentes, C = 1 y gamma = 0.001. En el cuaderno final dejamos una rejilla más pequeña, de 12 combinaciones, que incluye las ganadoras de la búsqueda inicial, para que se ejecute en pocos minutos. Con esos hiperparámetros entrenamos sobre las 22607 caras dos modelos que solo se diferencian en las etiquetas.

**Red neuronal propia y lo que nos costó que aprendiera**

Nuestro primer intento siguió la arquitectura más habitual para FER-2013, con dos convoluciones por bloque, *batch normalization* y *dropout* en cada bloque. En CPU cada época tardaba unas cinco veces más que con la red que acabamos usando, y en entrenamientos cortos no llegaba a aprender: seguía prediciendo casi siempre la misma clase y se quedaba en una F1 de 0.35 en validación tras 8 épocas. Para aislar el problema probamos versiones más sencillas con el mismo número de épocas. Con una sola convolución por bloque y sin *batch normalization*, la red aprendía desde la primera época y alcanzaba una F1 de 0.62 en la octava con 4 bloques (0.605 con 3).

Más adelante, al comprobar que esta red no sobreajustaba, volvimos a probar una versión más grande, con dos convoluciones por bloque pero sin *batch normalization* (1.47 millones de parámetros). Esta vez la pérdida se mantuvo en 1.609 durante las 8 épocas, que es exactamente ln 5: la red asignaba un 20 % a cada emoción y no aprendía nada. Probablemente las redes más profundas necesitarían una tasa de aprendizaje menor y muchas más épocas, algo que en CPU no nos podíamos permitir, así que nos quedamos con la versión sencilla.

La red final tiene cuatro bloques de convolución 3×3 con activación ReLU y *max pooling*, con 32, 64, 128 y 256 filtros, seguidos de una capa densa de 128 neuronas con *dropout* del 50 % antes y después, y una salida *softmax* con las cinco emociones. En total suma 683525 parámetros. El aumento de datos forma parte de la propia red y solo actúa durante el entrenamiento (volteo horizontal, giros de unos ±15°, zoom y desplazamientos). Además de reducir el sobreajuste, prepara a la red para las imágenes de la webcam, en las que la cara nunca está perfectamente centrada.

Con esta red repetimos el experimento de las etiquetas en tres variantes. La variante A se entrena con las etiquetas de FER-2013, y la B, con la emoción más votada en FER+. La C aprende el reparto completo de votos: si 6 anotadores ven tristeza y 4 neutral, el objetivo de la red es 60 % y 40 %. Esta última es una de las formas de entrenamiento que proponen los autores de FER+, y encaja especialmente bien con el juego, en el que la puntuación sale de la probabilidad que da la red. Las tres variantes se entrenan del mismo modo: optimizador Adam, lotes de 64 imágenes, validación sobre PublicTest y pesos por clase. La tasa de aprendizaje se divide entre 2 cuando la validación no mejora en 3 épocas, y el entrenamiento se detiene si no mejora en 8, recuperando los pesos de la mejor época.

<div align="center">

| Variante | Épocas | Minutos | F1 macro (val) |
|:---:|:---:|:---:|:---:|
| A. FER-2013 | 39 | 28 | 0.665 |
| B. FER+ (mayoría) | 38 | 23 | 0.717 |
| **C. FER+ (distribución)** | 49 | 29 | **0.727** |

</div>

<p align="center">
  <img src="resultados/3_cnn_curvas.png" width="850">
  <br>
  <em>Accuracy en entrenamiento y en validación de las tres variantes. La línea discontinua marca la mejor época de cada una.</em>
</p>

Las tres variantes se detienen solas y ninguna sobreajusta, ya que las curvas de entrenamiento y validación avanzan juntas hasta el final. Esto indica que a la red le falta capacidad más que datos, lo que cuadra con lo que acabamos de contar: nos habría gustado una red algo mayor, pero las que probamos no llegaban a aprender en CPU.

**Evaluación sobre test**

La evaluación final se hizo sobre PrivateTest, con caras que los modelos no han visto ni durante el entrenamiento ni al elegir los hiperparámetros:

<div align="center">

| Modelo | Etiquetas | Accuracy | F1 macro | Caras claras | Caras ambiguas | Accuracy (ref. FER-2013) |
|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| SVM | FER-2013 | 0.658 | 0.630 | 0.766 | 0.484 | **0.671** |
| SVM | FER+ | 0.740 | 0.700 | 0.831 | **0.594** | 0.625 |
| CNN | FER-2013 | 0.686 | 0.659 | 0.785 | 0.526 | **0.694** |
| CNN | FER+ (mayoría) | 0.748 | 0.713 | 0.846 | 0.589 | 0.673 |
| **CNN** | **FER+ (distribución)** | **0.760** | **0.723** | **0.870** | 0.582 | 0.678 |

</div>

Salvo la última columna, todas las métricas se calculan con FER+ como referencia. El resultado que más nos llamó la atención es que las etiquetas importan más que el modelo. Con las mismas imágenes, pasar de las etiquetas de FER-2013 a las de FER+ mejora entre 6 y 8 puntos con cualquiera de los dos modelos, mientras que cambiar la SVM por la CNN mejora solo 1 o 2 puntos.

Para saber si estas diferencias son reales o podrían deberse al azar aplicamos el test de McNemar, que compara dos modelos sobre las mismas caras teniendo en cuenta solo aquellas en las que uno acierta y el otro falla:

<div align="center">

| Comparación | Caras que solo acierta cada uno | p-valor |
|:---:|:---:|:---:|
| SVM: etiquetas FER-2013 → FER+ | 182 / 414 | ≈ 10⁻²¹ |
| CNN: etiquetas FER-2013 → FER+ (mayoría) | 189 / 363 | ≈ 10⁻¹³ |
| Con FER+: SVM → CNN (mayoría) | 310 / 331 | 0.43 |
| Con FER+: SVM → CNN (distribución) | 298 / 354 | 0.03 |
| CNN: mayoría → distribución | 181 / 216 | 0.09 |

</div>

El cambio de etiquetas es claramente significativo en los dos modelos. El cambio de modelo, en cambio, solo lo es con la CNN que aprende la distribución de votos, y por poco (p = 0.03). La última columna de la tabla de resultados nos dejó, además, una lección sobre la evaluación. Si hubiéramos medido con las etiquetas de FER-2013, el modelo entrenado con ellas parecería el mejor (0.671 frente a 0.625 en la SVM). Un test con etiquetas ruidosas premia al modelo que ha aprendido ese mismo ruido, así que disponer de una referencia fiable es tan importante como entrenar bien.

<p align="center">
  <img src="resultados/4_matrices.png" width="900">
  <br>
  <em>Matrices de confusión en test (referencia FER+, en porcentaje de cada fila) de las dos SVM, de la CNN elegida y de DeepFace.</em>
</p>

Las matrices de confusión muestran de dónde sale la diferencia. La SVM entrenada con FER-2013 clasifica como tristeza el 27 % de las caras neutrales, que es el mismo error que vimos en las etiquetas, mientras que con FER+ ese porcentaje baja al 10 %. En todos los modelos, alegría y sorpresa son las emociones más fáciles y tristeza la más difícil. La CNN elegida confunde el 28 % de las caras tristes con neutrales, una confusión parecida a la que tienen los propios anotadores de FER+ con muchas caras que FER-2013 consideraba tristes.

Para los prototipos elegimos la CNN entrenada con la distribución de votos, que es la mejor tanto en validación (F1 de 0.727) como en test.


### Tarea 2. Prototipo 1: ¡Imita la emoción!

El primer prototipo es un juego para una o dos personas. En cada ronda aparece un emoji con una emoción y, tras una cuenta atrás de 3 segundos, los jugadores disponen de 2.5 segundos para ponerla. Nuestra CNN puntúa a cada uno, y gana quien más puntos acumule en 5 rondas. El jugador 1 es el que aparece a la izquierda de la imagen y el jugador 2, el de la derecha. El juego se controla con el teclado: la barra espaciadora inicia la partida, la tecla A activa un modo anónimo que tapa cada cara con el emoji de la emoción detectada, y Q o Esc cierran el programa.

Para cada fotograma se aplican los siguientes pasos:

1. MediaPipe Face Landmarker localiza hasta dos caras y sus 478 puntos.
2. Cada cara se endereza y se recorta a 48×48 píxeles en escala de grises, con los ojos en la misma posición que en las caras de FER-2013. Este paso es clave para que el modelo funcione con la webcam, y lo explicamos con detalle a continuación.
3. La CNN calcula la probabilidad de cada emoción, y esas probabilidades se suavizan con una media móvil (0.6 del valor anterior y 0.4 del nuevo) para que un fotograma aislado, como un parpadeo, no decida la ronda.
4. La puntuación de cada ronda es la mayor probabilidad que la CNN ha asignado a la emoción pedida durante esos 2.5 segundos, multiplicada por 100. De este modo, poner la cara a medias da también medios puntos.
5. Se dibujan la cara de cada jugador con la emoción detectada, sus barras de probabilidad (con la emoción pedida en verde), el emoji de la ronda y el marcador.

**El recorte alineado y un error que cometimos al evaluarlo**

El modelo aprendió con caras de FER-2013, que vienen recortadas de una forma concreta. Si la cara de la webcam le llega con otro encuadre, el modelo falla aunque sea bueno. En lugar de fijar ese encuadre a ojo, decidimos medirlo: aplicamos MediaPipe a 1500 caras de entrenamiento, ampliadas a 192 píxeles porque MediaPipe no está pensado para imágenes de 48, y calculamos dónde quedan los ojos. MediaPipe encontró la cara en el 91 % de ellas. En mediana, los ojos quedan al 40 % de la altura de la imagen y separados un 36 % de su ancho, y esos son los valores que usa el prototipo (`OJOS_Y` y `DISTANCIA_OJOS` en *prototipos.py*). La inclinación mediana es prácticamente nula, aunque varía bastante, y hay caras giradas más de 50°.

A partir de esos valores, la función `recortar_cara` gira la imagen para que los ojos queden en horizontal, y la escala y desplaza para que caigan exactamente en esa posición:

<p align="center">
  <img src="resultados/5_recorte.png" width="850">
  <br>
  <em>Una de las caras de la práctica girada 0°, 15°, 30° y 45°, con sus landmarks, y el recorte de 48×48 que recibe el modelo, que sale siempre igual.</em>
</p>

Para comprobar si la alineación aportaba algo, giramos 1000 caras de test y comparamos el acierto de la CNN con y sin alinear. En la primera versión del experimento cometimos un error: cuando MediaPipe no encontraba la cara, contábamos un fallo para la versión alineada. Como MediaPipe no encuentra el 10 % de estas caras ampliadas, la alineación parecía empeorar el resultado incluso con la cabeza recta (71.3 % frente a 77.9 %). En realidad estábamos midiendo un fallo de detección, no de alineación. Al comparar las dos versiones sobre las mismas caras, que es la comparación justa, el resultado cambió por completo:

<div align="center">

| Giro de la cabeza | Caras encontradas | Sin alinear | Alineada |
|:---:|:---:|:---:|:---:|
| 0° | 89.9 % | 79.1 % | 79.3 % |
| 15° | 89.3 % | 76.3 % | **79.6 %** |
| 30° | 87.0 % | 66.8 % | **78.7 %** |
| 45° | 81.5 % | 44.9 % | **77.8 %** |

</div>

<p align="center">
  <img src="resultados/5_alineacion.png" width="500">
  <br>
  <em>Acierto de la CNN según el giro de la cabeza, con y sin alineación.</em>
</p>

Con la cabeza recta, los dos recortes aciertan lo mismo, lo que confirma que la plantilla reproduce bien el encuadre de FER-2013. A medida que la cabeza se inclina, el acierto sin alinear cae de forma muy marcada, mientras que con la alineación apenas varía. La red solo vio giros de unos ±15° durante el aumento de datos, de modo que, más allá de ese margen, necesita que los landmarks le enderecen la cara. En el juego esto tiene mucha importancia, porque al exagerar una emoción es habitual inclinar la cabeza.


**Problemas observados**

- **La tristeza es la emoción más difícil:** también lo es en el test, donde la CNN solo acierta el 53 % de las caras tristes. 

- **Fotogramas sin cara:** cuando MediaPipe no encuentra ninguna cara, el fotograma no se puntúa y el juego lo avisa en pantalla. En las caras ampliadas de FER falla un 10 % de las veces, aunque la resolución de la webcam es mucho mayor. 

- **La cámara en Windows:** con algunas webcams, el sistema de captura que OpenCV usa por defecto en Windows no entrega imágenes. Por eso la función `abrir_camara` prueba primero DirectShow y, si no consigue ninguna imagen, indica qué comprobar en lugar de cerrarse sin dar ningún mensaje.


### Tarea 3. Prototipo 2: Cara prestada

La idea del segundo prototipo surge de la referencia *Sharing Faces* del enunciado: sustituir la cara del usuario por la de otra persona en tiempo real, de forma que la cara prestada siga sus gestos. Usamos las caras de la carpeta `imagenes/`, que pertenecen a personas que no existen, y, si hay dos personas delante de la cámara, el prototipo también puede intercambiar sus caras. Se controla con el teclado: la barra espaciadora cambia de cara prestada, I intercambia las caras de dos personas, O muestra la imagen original, T dibuja la malla de triángulos, E compara la emoción de la cara real con la de la cara con el filtro, y Q o Esc cierran el programa.

Para cada fotograma se aplican los siguientes pasos:

1. MediaPipe obtiene los landmarks de la cara del usuario. Los de la cara prestada se calculan una sola vez, al arrancar.
2. Los 468 puntos de la malla (sin los del iris) se dividen en 898 triángulos mediante una triangulación de Delaunay. Usamos la misma triangulación para todas las caras, de forma que cada triángulo de la cara prestada tiene su pareja en la del usuario.
3. Cada triángulo de la cara prestada se deforma con su propia transformación afín hasta encajar en el triángulo correspondiente, de modo que la cara prestada abre la boca o levanta las cejas a la vez que el usuario. Para no deformar los 898 triángulos uno a uno, calculamos a qué triángulo pertenece cada píxel y de qué punto de la cara prestada procede, y hacemos un único `cv2.remap`.
4. La cara deformada se pega con clonado de Poisson (`cv2.seamlessClone`), que conserva los detalles de la cara prestada pero adopta el color y la iluminación de la imagen en el borde. El interior de la boca sigue siendo el del usuario, por un motivo que explicamos a continuación.

<p align="center">
  <img src="resultados/5_cara_prestada.png" width="700">
  <br>
  <em>Caras de test de FER-2013 (arriba) y las mismas caras con una de las caras prestadas (abajo), junto con la emoción que detecta la CNN en cada una.</em>
</p>

**¿Se conserva la expresión?**

La idea del prototipo es cambiar la cara sin perder la expresión, así que quisimos medirlo con nuestro clasificador, de nuevo sin utilizar caras nuestras. Tomamos hasta 120 caras de test claras de cada emoción, les aplicamos la cara prestada con la misma función `poner_cara` del prototipo y comparamos la emoción que detecta la CNN antes y después. MediaPipe encontró la cara en 527 de las 572 imágenes.

Esperábamos que la expresión se conservara bastante bien, puesto que la geometría de la cara es la del usuario. Sin embargo, la emoción solo coincidía con la de la cara original en la mitad de los casos, y la CNN pasaba a ver alegría en el 59 % de las caras, cuando sin filtro solo lo hacía en el 23 %. Al revisar los ejemplos encontramos una causa probable: las dos caras prestadas están sonriendo. La deformación traslada la geometría, es decir, la posición de los puntos, pero la textura sigue siendo la de la cara prestada, con sus arrugas junto a los ojos y sus mejillas levantadas, y una parte de la expresión está precisamente en esa textura.

Para comprobarlo planteamos un experimento de control, en el que usamos como caras prestadas 3 caras neutrales y 3 caras alegres de la partición de entrenamiento de FER, todas con al menos 9 de los 10 votos. Si la hipótesis era correcta, con las caras alegres deberíamos ver mucha más alegría que con las neutrales:

<div align="center">

| Cara prestada | Coincide con la cara original | Vista como alegría | Acierto en neutral | Acierto en tristeza | Acierto en sorpresa |
|:---:|:---:|:---:|:---:|:---:|:---:|
| Sin filtro | 100 % | 23 % | 77 % | 74 % | 95 % |
| Caras de la práctica, boca real (prototipo) | 51 % | 59 % | 17 % | 35 % | 49 % |
| Caras de la práctica, boca prestada | 37 % | 75 % | 3 % | 13 % | 18 % |
| Caras de FER neutrales | **59 %** | 20 % | **75 %** | 29 % | 52 % |
| Caras de FER alegres | 42 % | 73 % | 10 % | 18 % | 43 % |

</div>

<p align="center">
  <img src="resultados/5_fuga_expresion.png" width="800">
  <br>
  <em>Acierto de la CNN para cada emoción según la cara prestada que se utilice.</em>
</p>

El experimento confirma la hipótesis: la expresión de la cara prestada se transmite al resultado. Con caras alegres, el 73 % de las caras pasan a verse alegres y la expresión neutral casi desaparece, mientras que con caras neutrales la alegría baja al 20 % y la expresión neutral se conserva en el 75 % de los casos.

De aquí sacamos dos decisiones para el prototipo. La primera, conservar el interior de la boca real, porque sin él la sorpresa reconocida baja del 49 % al 18 % y la tristeza del 35 % al 13 %. Tiene sentido, ya que la boca abierta de la sorpresa o las comisuras caídas de la tristeza son justo lo que se pierde al pegar otra boca. La segunda, recomendar caras prestadas con gesto neutro cuando se quiera anonimizar sin perder la expresión. Basta con añadirlas a la carpeta `imagenes/`, y el cuaderno las evalúa automáticamente. Este efecto también puede observarse en directo con la tecla E, que muestra la emoción de la cara real y la de la cara con el filtro, en verde si coinciden y en rojo si no.

**Problemas observados**

- **La expresión no se conserva del todo:** incluso con caras prestadas neutrales, la emoción solo coincide en el 59 % de los casos, y tristeza y sorpresa son las más afectadas. Es la principal limitación de deformar una fotografía. Los métodos de intercambio de caras basados en redes generativas no tienen este problema, porque generan de nuevo la textura de la cara para cada gesto.
- **La cara junto al borde de la imagen:** `cv2.seamlessClone` falla si la máscara toca el borde del fotograma, algo que ocurre en cuanto el usuario se acerca a un lado de la cámara. En ese caso, la cara se mezcla con un borde difuminado, sin el ajuste de color del clonado de Poisson.


### Extras

**Comparativa entre el modelo clásico y la red neuronal**

Comparamos los dos modelos entrenados con FER+, que son los que tendría sentido utilizar en un prototipo:

<div align="center">

| | SVM con HOG + LBP | CNN propia (distribución) |
|:---:|:---:|:---:|
| Accuracy / F1 macro | 0.740 / 0.700 | **0.760 / 0.723** |
| Acierto en caras claras | 0.831 | **0.870** |
| Acierto en caras ambiguas | **0.594** | 0.582 |
| Tiempo por cara | **6.8 ms** (incluye calcular HOG y LBP) | 11.3 ms |
| Tamaño del modelo guardado | 22 MB | **8 MB** |
| Entrenamiento | unos minutos, más la búsqueda de hiperparámetros | entre 23 y 29 minutos por variante |

</div>

En resultados la CNN gana, pero por poco: la diferencia solo es significativa con la variante que aprende la distribución de votos (p = 0.03) y procede sobre todo de las caras claras, ya que en las ambiguas la SVM incluso acierta algo más. En facilidad, cada modelo planteó su propia dificultad. Con la SVM el trabajo estuvo en elegir y combinar los descriptores, pero una vez hecho se entrena en pocos minutos y sabemos qué está mirando: los bordes y las texturas de cada zona de la cara. La CNN aprende sola sus filtros, pero resultó mucho más delicada, porque dos de las tres arquitecturas que probamos no llegaron a aprender y cada entrenamiento completo cuesta alrededor de media hora.

En velocidad, en cambio, gana la SVM, con 6.8 ms por cara frente a los 11.3 ms de la CNN, midiendo una cara cada vez, como ocurre con la webcam. Aproximadamente un tercio de ese tiempo se dedica a calcular HOG y LBP, y el resto a la propia SVM, que compara cada cara con todos sus vectores de soporte; por ese mismo motivo ocupa casi el triple en disco. En cualquier caso, los dos modelos son lo bastante rápidos para trabajar en tiempo real.

Elegimos la CNN para el juego porque acierta más en las caras claras, que es justo lo que ocurre cuando alguien pone una emoción a propósito, y porque se entrenó para imitar el reparto de votos de los anotadores, lo que encaja con utilizar su probabilidad como puntuación.

**Comparativa con `DeepFace.analyze`**

Pasamos las 2819 caras de test por `DeepFace.analyze(actions=['emotion'])` sin su detector (`detector_backend='skip'`), porque las caras ya vienen recortadas. DeepFace distingue 7 emociones, así que lo evaluamos de dos formas: tal cual, contando como fallo cuando responde miedo o asco (ninguna de estas caras lo es según FER+), y dejándole elegir solo entre nuestras cinco emociones.

<div align="center">

| Modelo | Accuracy | F1 macro | Caras claras | Caras ambiguas | ms por cara |
|:---:|:---:|:---:|:---:|:---:|:---:|
| DeepFace (7 clases) | 0.598 | 0.599 | 0.710 | 0.418 | 14.8 |
| DeepFace (5 clases) | 0.644 | 0.619 | 0.742 | 0.487 | 14.8 |
| Nuestra CNN (FER-2013) | 0.686 | 0.659 | 0.785 | 0.526 | 11.3 |
| **Nuestra CNN (FER+, distribución)** | **0.760** | **0.723** | **0.870** | **0.582** | 11.3 |

</div>

DeepFace queda por debajo de todos nuestros modelos entrenados con FER+ y es, además, el más lento, con 14.8 ms por cara sin contar su detector. En su matriz de confusión, la última de la figura de la tarea 1, se ve la razón: su modelo de emociones está entrenado con FER-2013 y arrastra los mismos errores de etiquetado. Clasifica como miedo 304 caras, el 11 % del test, sobre todo tristes (24 %), enfadadas (16 %) y sorprendidas (12 %), y confunde neutral con tristeza en el 23 % de los casos, igual que nuestros modelos entrenados con FER-2013.

Para compararlo en igualdad de condiciones, lo enfrentamos a nuestra CNN entrenada con las mismas etiquetas de FER-2013. La nuestra acierta 441 caras que DeepFace falla, y DeepFace 323 que falla la nuestra (test de McNemar, p ≈ 2·10⁻⁵). No sabemos con qué particiones se entrenó el modelo de DeepFace, pero, si hubiera visto parte de nuestro test, eso le favorecería a él y no a nosotros.

Integrar DeepFace en el cuaderno nos dio además un problema que tardamos en entender. Al importarlo, `tf.keras` pasa a apuntar a la versión antigua de Keras (`tf-keras`), que no es capaz de abrir los archivos `.keras` de Keras 3, por lo que nuestra CNN dejaba de cargarse en cuanto se usaba DeepFace en el mismo cuaderno. Lo resolvimos cargando el modelo directamente con el paquete `keras` en lugar de con `tf.keras`.


### Reflexión final

Si tuviéramos que quedarnos con una idea de esta práctica, sería que los datos importan más que el modelo. Dedicamos bastante tiempo a buscar una red que aprendiera mejor, y al final la mejora más grande no la aportó ninguna arquitectura, sino cambiar las etiquetas de FER-2013 por las de FER+: entre 6 y 8 puntos, frente a los 1 o 2 que se ganan al pasar de la SVM a la CNN. Además, sin FER+ ni siquiera lo habríamos detectado, porque con las etiquetas originales como referencia el peor modelo parecía el mejor.

La segunda idea es que lo que ocurre entre la cámara y el modelo cuenta tanto como el propio modelo. El mismo clasificador acierta el 45 % o el 78 % de las caras inclinadas 45° según cómo se recorten. Y en el segundo prototipo comprobamos que un filtro aparentemente inofensivo cambia la forma en que se interpreta la emoción, porque la cara prestada transmite su propia expresión.

También nos llevamos una lección más práctica, parecida a la de la práctica anterior: antes de sacar conclusiones conviene revisar qué se está midiendo exactamente. En el experimento de la alineación, una decisión que parecía menor, como la forma de contar las caras que MediaPipe no encuentra, le daba la vuelta al resultado.


### Fuentes y herramientas utilizadas

- Enunciado y cuadernos de ejemplo de la práctica 5, Visión por Computador, ULPGC. Las caras prestadas de `imagenes/` son las proporcionadas en la práctica.
- **FER-2013:** I. Goodfellow et al., *Challenges in Representation Learning: A report on three machine learning contests*, ICONIP 2013. [Datos en Kaggle](https://www.kaggle.com/c/challenges-in-representation-learning-facial-expression-recognition-challenge/data).
- **FER+:** E. Barsoum, C. Zhang, C. Canton Ferrer y Z. Zhang, *Training Deep Networks for Facial Expression Recognition with Crowd-Sourced Label Distribution*, ICMI 2016. [Repositorio con las etiquetas](https://github.com/microsoft/FERPlus).
- **Clonado de Poisson:** P. Pérez, M. Gangnet y A. Blake, *Poisson Image Editing*, SIGGRAPH 2003, que es la base de `cv2.seamlessClone`.
- [MediaPipe Face Landmarker](https://ai.google.dev/edge/mediapipe/solutions/vision/face_landmarker) para los landmarks; [scikit-image](https://scikit-image.org/) para HOG y LBP; [scikit-learn](https://scikit-learn.org/) para la PCA, la SVM y la búsqueda de hiperparámetros; [Keras](https://keras.io/) con TensorFlow para la red neuronal; [DeepFace](https://github.com/serengil/deepface) para la comparativa; [OpenCV](https://opencv.org/) para el procesado de imagen y la captura de la cámara, y [SciPy](https://scipy.org/) para la triangulación de Delaunay y el test de McNemar.

- Se utilizó Claude como apoyo en el diseño de los experimentos, en la escritura del código del cuaderno y de los prototipos, así como, también apoyo en el análisis de algunas conclusiones del proyecto.


****
- [Challenges in Representation Learning (FER-2013)](https://arxiv.org/abs/1307.0414)
- [Training Deep Networks for Facial Expression Recognition with Crowd-Sourced Label Distribution (FER+)](https://arxiv.org/abs/1608.01041)
- [MediaPipe Face Landmarker](https://ai.google.dev/edge/mediapipe/solutions/vision/face_landmarker)
- [DeepFace](https://github.com/serengil/deepface)
