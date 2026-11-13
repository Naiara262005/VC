## Práctica 4. Detección, seguimiento y lectura de matrículas

**Autores:**  [Naiara Díaz Hernández](https://github.com/Naiara262005) y [Alejandro José Martel Torres](https://github.com/AlejandroMartel1)
### Contenidos

[Descripción del trabajo](#descripción-del-trabajo)  
[Equipo de pruebas](#equipo-de-pruebas)  
[Tarea 1. Detector de matrículas](#tarea-1-detector-de-matrículas)  
[Tarea 2. Prototipo sobre el vídeo de test](#tarea-2-prototipo-sobre-el-vídeo-de-test)  
[Tarea 3. Comparativa OCR clásico frente a VLM](#tarea-3-comparativa-ocr-clásico-frente-a-vlm)  
[Extras](#extras)  
[Reflexión final](#reflexión-final)  
[Fuentes y herramientas utilizadas](#fuentes-y-herramientas-utilizadas)

### Descripción del trabajo

El cuaderno entregado (*Desarrollo_p4.ipynb*) reúne las dos entregas de la práctica 4, la de detección y la de OCR, ya que se evalúan de forma conjunta. Lo hemos ejecutado completo en Google Colab, de principio a fin y en una sola sesión, por lo que todas las cifras de este documento salen de esa misma ejecución.

- **Tarea 1:** construcción de un dataset propio de matrículas y entrenamiento de un detector basado en YOLO11n, con el análisis de cómo evolucionó el entrenamiento y de los problemas que nos encontramos por el camino.
- **Tarea 2:** prototipo que procesa el vídeo de test: detecta y sigue personas y vehículos, localiza sus matrículas, las lee, cuenta el total de cada clase y genera el vídeo de resultados y el CSV de detección y seguimiento.
- **Tarea 3:** comparativa entre tres OCR clásicos (Tesseract, EasyOCR y PaddleOCR) y tres VLM (Florence-2-base, Florence-2-large y SmolVLM2-2.2B) en tasa de acierto y tiempo de inferencia.
- **Extras:** flujo de personas y vehículos por direcciones y anonimizado del vídeo (rostros y matrículas).

Todo lo que genera el cuaderno se guarda en la carpeta `resultados/`: el [vídeo con los resultados](resultados/video_resultado.mp4), el [vídeo anonimizado](resultados/video_anonimizado.mp4), el [CSV de detección y seguimiento](resultados/deteccion_seguimiento.csv), varios CSV auxiliares (resumen por objeto, conteos, flujo y métricas del OCR) y todas las figuras que aparecen en este documento.


### Equipo de pruebas

Como los tiempos de inferencia cambian mucho de un equipo a otro, indicamos el entorno en el que se ha hecho todo. Nuestro detector de matrículas (entrenamiento, evaluación y uso en el vídeo), el detector de personas y vehículos, EasyOCR y los tres VLM se ejecutaron en la GPU. Tesseract y PaddleOCR se ejecutaron en CPU: el primero porque no tiene versión para GPU y el segundo por un conflicto de versiones de CUDA que explicamos en la tarea 3. Hay que tener en cuenta que la CPU de Colab es modesta (2 núcleos), lo que penaliza a estos dos modelos en los tiempos.

<div align="center">

| Elemento | Valor |
|:---:|:---:|
| Plataforma | Google Colab |
| CPU | Intel Xeon @ 2.00 GHz (2 núcleos lógicos) |
| RAM | 13.6 GB |
| GPU | NVIDIA Tesla T4 (15.6 GB), CUDA 13.0 |
| Software | Python 3.13.16, torch 2.14.1, ultralytics 8.4.212 |

</div>


### Tarea 1. Detector de matrículas



**Dataset**

El dataset se creó en conjunto con gran parte de los compañeros de la asignatura, que se puede acceder pulsando sobre la siguiente palabra, [enlace](https://drive.google.com/drive/folders/1RFd6sKH_QMQcpE_w5rWmy8rKiYUY5_SI?hl=es). En total se lograron reunir 2387 imágenes de vehículos con la matrícula visible, en su mayoría fotografías tomadas con el móvil  en distintas calles, distancias y ángulos. Las matrículas se anotaron con cajas rectangulares usando un script desarrollado en Python por parte de un compañero y se exportaron a formato YOLO, repartiéndolas en entrenamiento, validación y test:

<div align="center">

| Partición | Imágenes | Matrículas anotadas |
|:---:|:---:|:---:|
| train | 1909 | 4190 |
| val | 238 | 469 |
| test | 240 | 549 |

</div>

Además de las cajas, para la tarea 3 escribimos a mano el texto de las matrículas legibles de la partición de test (330 en total), que es lo que después nos permite saber si un OCR ha acertado o no.

**Primer entrenamiento y lo que nos enseñó**

El primer intento siguió la forma más habitual: YOLO11n con los pesos de COCO como punto de partida, 30 épocas e imágenes a 640 píxeles. A primera vista el entrenamiento iba bien, ya que las pérdidas de validación bajaban a la par que las de entrenamiento y no había señales de sobreajuste. Sin embargo, el modelo se quedó en un mAP50 de 0.69 y un recall de 0.67, es decir, se le escapaba una de cada tres matrículas.

Nuestra primera idea fue que le faltaba entrenamiento, así que continuamos 20 épocas más partiendo del mejor peso. El resultado fue prácticamente el mismo (de 0.694 a 0.696), lo que nos hizo descartar esa hipótesis. Pensando en por qué fallaba, llegamos a la resolución: al reducir una foto de 12 megapíxeles a 640 píxeles de lado, una matrícula lejana queda reducida a unos pocos píxeles, y ahí ya no hay mucho que aprender.

Además, nos llamó la atención otra cosa: cada iteración tardaba unos 1.8 segundos, cuando la inferencia de la red era de apenas 3 milisegundos por imagen. La GPU pasaba casi todo el tiempo esperando a que los dos núcleos de CPU de Colab descomprimieran las fotos originales, y además el aumento de datos en mosaico carga cuatro fotos por cada muestra. Eso explica que esas primeras 30 épocas tardaran unas dos horas.

**Reentrenamiento a 1280 píxeles**

Con ese diagnóstico hicimos dos cambios. Primero, creamos una copia del dataset con todas las imágenes reducidas a 1280 píxeles de lado mayor, de forma que cada foto original se descomprime una sola vez y no en cada época. Segundo, volvimos a entrenar desde los pesos de COCO, esta vez a 1280 píxeles, durante 60 épocas, con `batch=8` y `patience=15`. La mejora confirmó que el problema era la resolución:

<div align="center">

| Entrenamiento | mAP50 (val) | mAP50-95 (val) | Recall (val) |
|:---:|:---:|:---:|:---:|
| 30 épocas a 640 px | ≈ 0.69 | ≈ 0.39 | ≈ 0.67 |
| + 20 épocas de ajuste a 640 px | ≈ 0.70 | ≈ 0.39 | ≈ 0.67 |
| **60 épocas a 1280 px** | **≈ 0.80** | **≈ 0.49** | **≈ 0.77** |

</div>

<p align="center">
  <img src="resultados/entrenamiento/results.png" width="850">
  <br>
  <em>Evolución del entrenamiento a 1280 px. A la izquierda, las pérdidas de entrenamiento y validación, que bajan juntas durante las 60 épocas sin señales de sobreajuste; a la derecha, las métricas, que se van aplanando al final.</em>
</p>

Al final de las 60 épocas las curvas ya estaban casi planas, así que no nos pareció que mereciera la pena seguir entrenando: la ganancia esperable era pequeña para el tiempo de GPU que suponía.

**Evaluación sobre test**

La evaluación final la hicimos sobre la partición de test, con imágenes que el modelo no ha visto ni durante el entrenamiento ni al elegir el mejor peso:

<div align="center">

| Modelo | Precisión | Recall | mAP50 | mAP50-95 | ms por imagen |
|:---:|:---:|:---:|:---:|:---:|:---:|
| YOLO11n a 1280 px | 0.858 | 0.734 | 0.780 | 0.452 | 13.3 |

</div>

<p align="center">
  <img src="resultados/test_YOLO11n_BoxPR_curve.png" width="450">
  <br>
  <em>Curva precisión-recall sobre test.</em>
</p>

Dicho de forma sencilla: de cada 100 cajas que el detector marca como matrícula, unas 86 lo son de verdad, y de cada 100 matrículas reales encuentra unas 73. Su punto débil sigue siendo el recall, y casi todas las que se le escapan son matrículas pequeñas, las mismas en las que, como veremos en la tarea 3, también fallan todos los OCR. Por eso en el vídeo usamos un umbral de confianza bajo (0.25): preferimos aceptar más detecciones y dejar que el seguimiento y el voto entre lecturas filtren los errores.


### Tarea 2. Prototipo sobre el vídeo de test

El prototipo procesa el [vídeo de test proporcionado](https://alumnosulpgc-my.sharepoint.com/:v:/g/personal/mcastrillon_iusiani_ulpgc_es/EXRsnr4YuQ9CrhcekTPAD8YBMHgn16KwlunFg32iZM0xVQ?e=kzuw4l). Para cada fotograma se aplican los siguientes pasos:

1. Se detectan y siguen personas, bicicletas, coches, motos, autobuses y camiones con YOLO11s (pesos de COCO) y el seguidor **ByteTrack**, con una confianza mínima de 0.35.
2. Para buscar las matrículas no pasamos el detector propio por el fotograma entero, sino por el **recorte de cada vehículo**, procesando todos los recortes a la vez. Así la matrícula ocupa una parte mucho mayor de la imagen que recibe el detector. Lo planteamos de esta forma por lo que vimos en la tarea 1: el detector pierde sobre todo las matrículas pequeñas, y en un fotograma completo del vídeo casi todas lo son.
3. Cada matrícula de al menos 50 píxeles de ancho se lee cada 3 fotogramas, con un máximo de 10 lecturas por vehículo. En una primera versión, con un límite de 35 píxeles, aparecían muchas lecturas sin sentido procedentes de matrículas lejanas, y por eso lo subimos.
4. El texto final de cada vehículo se decide por **votación** entre todas sus lecturas, dando más peso a las que tienen formato de matrícula española. Además, solo se acepta si tiene formato válido o si al menos dos lecturas coinciden exactamente.
5. Se cuentan los identificadores de seguimiento distintos de cada clase, descartando los que aparecen menos de 5 fotogramas. La clase de cada objeto se decide por mayoría entre todos los fotogramas en los que aparece, y se distingue entre objetos **en movimiento** y **parados** (más abajo explicamos por qué).
6. Se generan el vídeo con los resultados (cajas, identificadores, matrícula leída y un contador en la parte superior), el vídeo anonimizado y el CSV por fotograma, con los campos que sugiere el enunciado:

```
fotograma, tipo_objeto, confianza, identificador_tracking, x1, y1, x2, y2,
matricula_en_su_caso, confianza_matricula, mx1, my1, mx2, my2, texto_matricula
```

A estos campos añadimos una columna `lectura_ocr_fotograma` con la lectura que se hizo en ese fotograma concreto, que nos ha sido muy útil para entender cómo se comporta el voto. También se genera `resumen_por_objeto.csv`, con una fila por objeto seguido: su clase, en qué fotogramas entra y sale, su dirección, la matrícula final y todas las lecturas que la respaldan.

**Conteo**

El vídeo completo se procesa a unos 8 fotogramas por segundo en la T4 (unos 6 minutos). El conteo por clase es el siguiente:

<div align="center">

| Clase | En movimiento | Parados | Total |
|:---:|:---:|:---:|:---:|
| coche | 32 | 120 | 152 |
| persona | 19 | 17 | 36 |
| camión | 0 | 8 | 8 |
| moto | 3 | 1 | 4 |
| autobús | 1 | 0 | 1 |
| bicicleta | 1 | 0 | 1 |
| **total** | **56** | **146** | **202** |

</div>

La cifra que consideramos fiable es la de objetos en movimiento. Los 120 coches parados no son 120 coches distintos: son, sobre todo, los coches aparcados al fondo de la calle, que pierden su identificador cada vez que un vehículo en circulación pasa por delante y los tapa. Cuando vuelven a verse, el seguidor les asigna un identificador nuevo y se cuentan otra vez. Al principio contábamos todo junto y nos salían más de 150 coches, lo que claramente no tenía sentido para el vídeo; separar en movimiento y parados fue la forma de quedarnos con una cifra creíble sin esconder el problema.

<p align="center">
  <img src="resultados/video_fotogramas.png" width="850">
  <br>
  <em>Tres fotogramas del vídeo resultado: cada objeto con su caja, clase e identificador; la matrícula detectada en amarillo con el texto votado; y el recuento de objetos en movimiento en la banda superior.</em>
</p>

**Lectura de matrículas y un error que cometimos**

En la tarea 3 llegamos a la conclusión de que el OCR más fiable para el vídeo es PaddleOCR (allí explicamos por qué). Sin embargo, el vídeo y el CSV que entregamos se generaron con **SmolVLM2**. La razón es un error nuestro en la celda que elige el OCR del vídeo. La línea que debía decir:

```python
OCR_VIDEO_NAME = ... if OCR_VIDEO == 'auto' else OCR_VIDEO
```

quedó, al cambiar el modo `'auto'` por `'PaddleOCR'`, como `if OCR_VIDEO == 'PaddleOCR'`. Como `OCR_VIDEO` valía precisamente `'PaddleOCR'`, la condición se cumplía y el cuaderno elegía el modelo con más acierto en la comparativa, que es SmolVLM2. Nos dimos cuenta después de la ejecución final y ya no teníamos tiempo de GPU en Colab para repetirla, así que preferimos contarlo tal cual. Basta con dejar la comparación en `'auto'` para que el vídeo se procese con PaddleOCR.

El error, aun así, nos permitió comparar los dos modelos sobre el mismo vídeo. En una ejecución anterior con PaddleOCR (cuyas salidas conservamos en *VC_P4_completo_v2.ipynb*), el prototipo aceptó la matrícula de 26 vehículos, casi todas con formato válido. Con SmolVLM2 se aceptan 28, pero con diferencias importantes:

<div align="center">

| Vehículo | PaddleOCR | SmolVLM2 (entregado) |
|:---:|:---:|:---:|
| 65 | 3713LKC | 3713LKC |
| 103 | 0848MCG | 0848MCG |
| 451 | 1965KBP | 1965KBP |
| 359 | 1770JYG | 1770JYG |
| 83 | 4331KSZ | 55555 |
| 124 | — | 55555 |
| 435 | — | 5555SSS |
| 471 | 9733KFV | 573301 |
| 1 (autobús) | 3324HZC | 302622 |
| 461 | GC5273CM | GC5273CV |

</div>

En 10 vehículos los dos modelos coinciden, lo que da bastante confianza en esas lecturas. En el resto SmolVLM2 se equivoca en uno o dos caracteres o, lo que es más llamativo, se inventa matrículas como `55555` o `5555SSS`. Analizamos este comportamiento en la tarea 3, porque es probablemente la conclusión más interesante de la práctica.

**Problemas observados**

- **Conteo de objetos parados:** como hemos explicado, los coches aparcados se cuentan varias veces porque pierden su identificador al quedar tapados. Hay un ejemplo muy claro en los resultados: el objeto 360, clasificado como camión parado, tiene una matrícula casi idéntica a la del coche 320 (`5695LTR`). Es el mismo vehículo, que al quedar medio tapado se identificó de nuevo y además se clasificó mal. Esto nos hizo pensar que la propia matrícula podría usarse para unir identificadores duplicados, una mejora que no llegamos a implementar.
- **Las direcciones no tienen en cuenta la perspectiva:** la cámara mira a lo largo de la calle, así que la mayoría de los vehículos en realidad se acercan o se alejan, y en la imagen se mueven en diagonal. Nuestro criterio, que compara la primera y la última posición del objeto, los clasifica como `der->izq` o `izq->der`. Es coherente con lo que se ve en la imagen, pero no describe bien el movimiento real; un criterio basado en cómo cambia el tamaño de la caja lo reflejaría mejor.
- **Matrículas lejanas:** por debajo de unos 50 píxeles de ancho las lecturas eran casi siempre ruido, por eso se descartan. El filtro de aceptación eliminó la mayoría de lecturas basura que tenían las primeras versiones del prototipo, aunque, como veremos, no protege frente a los errores de un VLM.


### Tarea 3. Comparativa OCR clásico frente a VLM

**Cómo planteamos el experimento**

Siguiendo los consejos del enunciado, intentamos que las condiciones fueran exactamente las mismas para todos los modelos:

1. Se usan las mismas 330 matrículas legibles de test, con el texto que escribimos a mano. Los recortes salen de las cajas anotadas y no de las del detector, para medir solo el OCR sin mezclar fallos de detección.
2. Todos reciben el mismo recorte, con un 5 % de margen alrededor de la caja y ampliado solo si mide menos de 64 píxeles de alto.
3. A todas las lecturas se les aplica la misma limpieza (mayúsculas, solo letras y números) y la misma **corrección de formato**: si el texto no encaja con una matrícula española (cuatro números y tres consonantes, o el formato provincial antiguo como `GC1234AB`), se busca un trozo de siete caracteres que sí encaje, corrigiendo las confusiones más típicas (O y 0, I y 1, S y 5, B y 8...). Esto, por ejemplo, quita la "E" de la banda azul que varios modelos leen como parte de la matrícula.
4. Antes de medir se hacen 5 lecturas de calentamiento, y el tiempo se mide solo sobre la inferencia (sin contar la carga del modelo), sincronizando la GPU antes y después de cada lectura.

Las métricas que usamos son el **acierto exacto** (los 7 caracteres correctos, antes y después de la corrección), el **CER** (proporción de caracteres que habría que cambiar para llegar al texto correcto), el **porcentaje de lecturas con formato válido** y los tiempos (mediana y percentil 95).

**Modelos evaluados**

Todos los modelos son de los que propone el enunciado:

<div align="center">

| Modelo | Tipo | Tamaño aproximado | Dispositivo |
|:---:|:---:|:---:|:---:|
| Tesseract | Clásico | — | CPU |
| EasyOCR | Clásico | 20 M parámetros | GPU |
| PaddleOCR (solo reconocimiento, PP-OCRv6) | Clásico moderno | 20 M parámetros | CPU |
| Florence-2-base | VLM general | 0.23 B parámetros | GPU |
| Florence-2-large | VLM general | 0.77 B parámetros | GPU |
| SmolVLM2-2.2B | VLM general | 2.2 B parámetros | GPU |

</div>

PaddleOCR se ejecutó en CPU porque su versión para GPU entra en conflicto con la versión de CUDA que usa PyTorch en Colab. Lo indicamos porque sus tiempos no son directamente comparables con los de los modelos en GPU. De PaddleOCR usamos solo el módulo de reconocimiento, sin el de detección de texto, porque la matrícula ya está localizada.

**Resultados**

<div align="center">

| Modelo | Tipo | Acierto (%) | Acierto con corrección (%) | CER | Formato válido (%) | ms (mediana) | ms (p95) |
|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| Tesseract | Clásico | 6.1 | 13.0 | 0.64 | 37.0 | 138 | 238 |
| EasyOCR | Clásico | 37.9 | 45.2 | 0.27 | 70.3 | 19 | 60 |
| PaddleOCR | Clásico | 77.0 | 79.4 | 0.10 | 87.6 | 220 | 297 |
| Florence-2-base | VLM | 42.1 | 50.9 | 0.22 | 70.6 | 131 | 175 |
| Florence-2-large | VLM | 45.8 | 56.7 | 0.21 | 76.4 | 347 | 431 |
| **SmolVLM2-2.2B** | VLM | **78.8** | **80.0** | **0.08** | **91.5** | 310 | 406 |

</div>

<p align="center">
  <img src="resultados/ocr_metricas.png" width="850">
  <br>
  <em>Acierto exacto (en tono claro sin corrección y en oscuro con ella), CER medio y tiempo mediano por matrícula de los seis modelos.</em>
</p>

<p align="center">
  <img src="resultados/ocr_tiempos_tamano.png" width="850">
  <br>
  <em>Distribución de los tiempos (escala logarítmica), relación entre velocidad y acierto, y acierto según el tamaño de la matrícula.</em>
</p>

Quisimos ver también cómo influye el tamaño de la matrícula, dividiendo la muestra en tres grupos iguales según la altura del recorte:

<div align="center">

| Modelo | Pequeña (%) | Mediana (%) | Grande (%) |
|:---:|:---:|:---:|:---:|
| Tesseract | 13.4 | 18.5 | 7.3 |
| EasyOCR | 24.1 | 50.9 | 60.9 |
| PaddleOCR | **75.9** | 88.9 | 73.6 |
| Florence-2-base | 23.1 | 59.8 | 69.1 |
| Florence-2-large | 26.9 | 69.6 | 72.7 |
| SmolVLM2-2.2B | 63.0 | **92.0** | **84.5** |

</div>

**Análisis de los resultados**

El enunciado plantea la comparativa como un equilibrio entre una solución rápida (el OCR clásico) y otra más precisa pero más costosa (el VLM). Nuestros resultados cumplen esa idea solo en parte. Es cierto que el mejor modelo es un VLM: SmolVLM2 consigue un 80.0 % de acierto y el menor CER (0.08), a cambio de unos 310 ms por matrícula frente a los 19 ms de EasyOCR. Pero PaddleOCR se queda a solo 0.6 puntos, y lo hace en CPU. Los dos Florence, que también son VLM, quedan más de 20 puntos por debajo de él. Por eso creemos que la diferencia no está tanto entre "clásico" y "VLM" como entre unos modelos y otros: un OCR clásico moderno y bien elegido compite de tú a tú con un VLM de 2.200 millones de parámetros.

La tabla por tamaños nos parece igual de importante que la general. Todos los modelos empeoran con las matrículas pequeñas, pero no por igual: PaddleOCR mantiene un 75.9 %, SmolVLM2 baja al 63.0 % y el resto se queda en torno al 25 %. En las medianas y grandes, en cambio, SmolVLM2 es claramente el mejor. Nos llamó la atención que PaddleOCR acierte menos en las grandes que en las medianas. Nuestra hipótesis es que se debe a recortes muy cercanos o deformados por el ángulo, o a matrículas de dos líneas, ya que el módulo que usamos está pensado para leer una sola línea de texto, pero no llegamos a comprobarlo.

Tesseract, por su parte, no sirve para esta tarea sin un preprocesado específico: está pensado para documentos escaneados y no para texto suelto sobre una chapa con brillos y en ángulo. Lo mantenemos en la comparativa como referencia.

La corrección de formato aporta entre 7 y 13 puntos según el modelo, sobre todo porque elimina la "E" de la banda azul. Como se aplica igual a todos, no favorece a ninguno, pero muestra que una parte de los "fallos" no es un problema de lectura sino de saber qué parte del texto es la matrícula. En `resultados/ocr_fallos_<modelo>.png` se pueden ver los primeros errores de cada modelo junto al texto correcto.

**Del benchmark al vídeo**

Lo que más nos ha hecho pensar de toda la práctica es que el ganador de la comparativa, SmolVLM2, funciona peor que PaddleOCR cuando se lleva al vídeo. Creemos que hay dos motivos.

El primero es que las imágenes no son las mismas. Los recortes de la comparativa salen de fotografías de 12 megapíxeles tomadas con calma, mientras que los del vídeo son pequeños y están algo movidos. Es justo el tipo de imagen en el que PaddleOCR era más fuerte (75.9 % frente a 63.0 % en matrículas pequeñas).

El segundo motivo nos parece más interesante, y tiene que ver con cómo se equivoca cada tipo de modelo. Cuando un OCR clásico no puede leer un recorte, suele devolver algo distinto en cada fotograma, y eso es fácil de filtrar: nuestro criterio de exigir formato válido o dos lecturas iguales lo descarta casi siempre. Un VLM, en cambio, genera texto, y ante una imagen que no puede leer tiende a inventarse una respuesta que "parece" una matrícula, y además repite la misma invención fotograma tras fotograma. Por eso aparecen lecturas como `55555`, que se acepta porque coincide en varias lecturas, o `5555SSS`, que incluso tiene formato válido. Nuestro filtro daba por hecho que, si dos lecturas coinciden, probablemente son correctas, y eso solo es cierto cuando los errores son aleatorios.

De aquí sacamos dos conclusiones. La primera, que una comparativa sobre imágenes estáticas no basta para elegir el modelo de un sistema en vídeo: conviene probarlo en las condiciones reales. La segunda, que los filtros que funcionan bien con un OCR clásico no protegen frente a los errores de un VLM. Por ambas razones nos quedamos con PaddleOCR para el prototipo, aunque por el error descrito en la tarea 2 el vídeo entregado use SmolVLM2.

Como estimación del sistema completo: con un detector que encuentra el 73 % de las matrículas y un OCR que acierta el 79 %, cabría esperar leer correctamente algo más de la mitad de las matrículas de una imagen. En el vídeo la situación mejora, porque cada vehículo aparece en muchos fotogramas y el voto entre lecturas compensa los fallos de lecturas sueltas, siempre que los errores no sean sistemáticos como los de SmolVLM2.


### Extras

**Flujo de personas y vehículos por direcciones (+0.25)**

A cada objeto en movimiento le asignamos una dirección según cuánto se ha desplazado su centro entre el primer y el último fotograma en que aparece. Si se desplaza menos del 5 % del ancho de la imagen lo consideramos parado.

<div align="center">

| Clase | De derecha a izquierda | De izquierda a derecha |
|:---:|:---:|:---:|
| coche | 25 | 7 |
| persona | 7 | 12 |
| moto | 3 | 0 |
| autobús | 1 | 0 |
| bicicleta | 1 | 0 |

</div>

El tráfico va mayoritariamente en un sentido, mientras que los peatones se reparten en ambos. Como ya comentamos en los problemas observados, estas direcciones describen el movimiento aparente en la imagen; por la posición de la cámara, muchos de estos vehículos en realidad se acercan o se alejan.

**Anonimizado de personas y vehículos (+0.25)**

Generamos un segundo vídeo, `video_anonimizado.mp4`, en el que se pixelan las matrículas y los rostros. En una primera versión pixelábamos a cada persona entera, pero nos pareció excesivo, porque se perdía toda la información de la escena para proteger solo la cara. Por eso pasamos a un enfoque más fino:

1. Las matrículas se pixelan siempre, con bloques tan grandes que no se puede recuperar el texto.
2. Dentro del recorte de cada persona se busca la cara con el detector **YuNet** de OpenCV, ampliando antes el recorte si es pequeño, y se pixela solo el rostro con un pequeño margen.
3. Si YuNet no encuentra la cara (personas de espaldas, muy lejanas o cortadas por el borde), se pixela la parte superior de la persona, donde debería estar la cabeza, para que nadie quede sin anonimizar.

En este vídeo YuNet encontró la cara en el **24 %** de las detecciones de personas, y en el **76 %** restante actuó el respaldo. Al principio nos pareció poco, pero tiene sentido: la mayoría de los peatones están lejos de la cámara o caminan de lado, y sus caras ocupan muy pocos píxeles.

<p align="center">
  <img src="resultados/anonimizado_fotograma.png" width="600">
  <br>
  <em>Fotograma del vídeo anonimizado: rostros y matrículas pixelados, y el resto de la escena intacto.</em>
</p>


### Reflexión final

Si tuviéramos que quedarnos con una idea de esta práctica, sería que los números de un modelo por separado no cuentan toda la historia. El detector mejoró más cambiando la resolución que entrenando más tiempo, el conteo solo tuvo sentido al separar los objetos parados, y el OCR con mejores métricas no fue el que mejor se comportó en el vídeo. En los tres casos la respuesta apareció al mirar qué estaba pasando en concreto (cuántos píxeles ocupa una matrícula, por qué un coche se contaba varias veces, qué texto se inventaba un modelo) y no solo la cifra final.

También nos llevamos una lección más práctica: conviene revisar con calma qué hace cada celda antes de la ejecución definitiva. El error en la elección del OCR fue un cambio de una sola palabra, y no lo vimos a tiempo.


### Fuentes y herramientas utilizadas

- Enunciados y cuadernos base de las prácticas 4 y 4b, Visión por Computador, ULPGC. El vídeo de test es el proporcionado en la práctica.
- Dataset de matrículas propio (enlace al principio del documento); el texto de las 330 matrículas de test lo anotamos a mano.
- [Ultralytics](https://github.com/ultralytics/ultralytics) para YOLO11 (entrenamiento, detección y seguimiento con ByteTrack); [EasyOCR](https://github.com/JaidedAI/EasyOCR), [PaddleOCR](https://github.com/PaddlePaddle/PaddleOCR) y [Tesseract](https://github.com/tesseract-ocr/tesseract) (con [pytesseract](https://pypi.org/project/pytesseract/)) como OCR clásicos; [Florence-2](https://huggingface.co/microsoft/Florence-2-large) y [SmolVLM2](https://huggingface.co/HuggingFaceTB/SmolVLM2-2.2B-Instruct) mediante la librería transformers como VLM; [YuNet](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet) de OpenCV Zoo para detectar rostros, y ffmpeg para convertir los vídeos.
- Se utilizó Claude para análisis algoritmico, ayuda en la interpretación gráfica y sugerencias en la implementación.Así como, algunas consultas genéricas como, por ejemplo, cuestiones relativas al uso del entorno de ejecución de Google Collab.


****
- [Ultralytics: modo track](https://docs.ultralytics.com/modes/track/)
- [Ultralytics: entrenamiento personalizado](https://docs.ultralytics.com/modes/train/)
- [ByteTrack](https://arxiv.org/abs/2110.06864)
- [PP-OCR](https://arxiv.org/abs/2009.09941)
- [Florence-2](https://arxiv.org/abs/2311.06242)
- [SmolVLM](https://huggingface.co/blog/smolvlm)
- [FaceDetectorYN (YuNet)](https://docs.opencv.org/4.x/df/d20/classcv_1_1FaceDetectorYN.html)
