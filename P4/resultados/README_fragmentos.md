## Equipo de pruebas
| Elemento | Valor |
|---|---|
| Plataforma | Google Colab |
| SO | Linux-6.6.159+-x86_64-with-glibc2.39 |
| Python | 3.13.16 |
| CPU | Intel(R) Xeon(R) CPU @ 2.00GHz |
| Núcleos lógicos | 2 |
| torch | 2.14.1+cu130 |
| RAM (GB) | 13.60 |
| GPU | Tesla T4 (15.6 GB) |
| CUDA | 13.0 |
| ultralytics | 8.4.212 |

## Detector de matrículas
| partición | imágenes | matrículas |
|---|---|---|
| train | 1909 | 4190 |
| val | 238 | 469 |
| test | 240 | 549 |

![Entrenamiento](resultados/entrenamiento/results.png)

Resultados sobre test:

| Modelo | Precisión | Recall | mAP50 | mAP50-95 | ms inferencia/img |
|---|---|---|---|---|---|
| YOLO11n | 0.86 | 0.73 | 0.78 | 0.45 | 13.30 |

## Vídeo de test
OCR usado: **SmolVLM2-2.2B** (el de mayor acierto en la comparativa). Anonimización de personas: {'respaldo_cabeza': 3281, 'cara_detectada': 1058}.

Recuento (pistas de al menos 5 fotogramas). Los objetos parados están sobrecontados: los vehículos
aparcados reciben un ID nuevo cada vez que otro vehículo los tapa, así que la cifra fiable es la de objetos en movimiento.

| clase | en movimiento | parado | total |
|---|---|---|---|
| autobus | 1 | 0 | 1 |
| bicicleta | 1 | 0 | 1 |
| camion | 0 | 8 | 8 |
| coche | 32 | 120 | 152 |
| moto | 3 | 1 | 4 |
| persona | 19 | 17 | 36 |
| total | 56 | 146 | 202 |

Flujo por dirección (objetos en movimiento):

| clase | der->izq | izq->der |
|---|---|---|
| autobus | 1 | 0 |
| bicicleta | 1 | 0 |
| coche | 25 | 7 |
| moto | 3 | 0 |
| persona | 7 | 12 |

## Comparativa OCR clásico vs VLM
330 matrículas legibles de test, mismas condiciones para todos los modelos.

| Modelo | Tipo | Dispositivo | N | Acierto (%) | Acierto con corrección (%) | CER | Formato válido (%) | ms mediana | ms p95 | FPS |
|---|---|---|---|---|---|---|---|---|---|---|
| Tesseract | Clásico | CPU | 330 | 6.06 | 13.03 | 0.64 | 36.97 | 137.84 | 238.23 | 6.46 |
| EasyOCR | Clásico | CUDA | 330 | 37.88 | 45.15 | 0.27 | 70.30 | 19.48 | 59.68 | 39.23 |
| PaddleOCR | Clásico | CPU | 330 | 76.97 | 79.39 | 0.10 | 87.58 | 220.43 | 297.00 | 4.25 |
| Florence-2-base | VLM | CUDA | 330 | 42.12 | 50.91 | 0.22 | 70.61 | 130.62 | 175.00 | 7.37 |
| Florence-2-large | VLM | CUDA | 330 | 45.76 | 56.67 | 0.21 | 76.36 | 347.37 | 431.33 | 2.80 |
| SmolVLM2-2.2B | VLM | CUDA | 330 | 78.79 | 80.00 | 0.08 | 91.52 | 310.05 | 405.92 | 3.11 |

![Métricas OCR](resultados/ocr_metricas.png)
![Tiempos y tamaño](resultados/ocr_tiempos_tamano.png)

Datos clave: el mejor acierto es de **SmolVLM2-2.2B** (80.0 %) y el más rápido **EasyOCR**
(19 ms por matrícula). (Redactar aquí las conclusiones propias.)
