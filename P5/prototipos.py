"""
P5 · Prototipos

    python prototipos.py juego     Prototipo 1: ¡Imita la emoción! (usa nuestra CNN de emociones)
    python prototipos.py cara      Prototipo 2: Cara prestada (cambia tu cara por una que no existe)

Opciones: --camara 1 (otra webcam o la ruta de un vídeo) y --rondas 5 (solo en el juego).

Teclas del juego:  ESPACIO empezar · A modo anónimo (tapa las caras con un emoji) · Q salir
Teclas de la cara: ESPACIO siguiente cara · I intercambiar dos personas · O original
                   T malla de triángulos · E emoción real frente a emoción con el filtro · Q salir

Las funciones de detección, recorte y cara prestada también las usa el cuaderno P5.ipynb para
evaluarlas, así que lo que se mide en el cuaderno es exactamente lo que se ejecuta aquí.
Privacidad: los prototipos no guardan ninguna imagen.
"""
import os
import glob
import time
import random
import argparse

import numpy as np
import cv2
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision
from PIL import Image, ImageDraw, ImageFont
from scipy.spatial import Delaunay

CARPETA = os.path.dirname(os.path.abspath(__file__))
RUTA_LANDMARKER = os.path.join(CARPETA, 'modelos', 'face_landmarker.task')
RUTA_CNN = os.path.join(CARPETA, 'modelos', 'cnn_emociones.keras')
CARPETA_CARAS = os.path.join(CARPETA, 'imagenes')

CLASES = ['enfado', 'alegria', 'tristeza', 'sorpresa', 'neutral']
NOMBRES = {'enfado': 'Enfado', 'alegria': 'Alegría', 'tristeza': 'Tristeza', 'sorpresa': 'Sorpresa', 'neutral': 'Neutral'}

# Posición de los ojos en las caras de FER-2013, como fracción del lado de la imagen.
# Son las medianas que medimos con MediaPipe en el apartado 5.1 del cuaderno.
OJOS_Y = 0.40
DISTANCIA_OJOS = 0.36

# Índices de la malla de MediaPipe: contorno de la cara y borde interior de los labios
OVALO = [10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 397, 365, 379, 378, 400, 377,
         152, 148, 176, 149, 150, 136, 172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109]
BOCA_INTERIOR = [78, 191, 80, 81, 82, 13, 312, 311, 310, 415, 308, 324, 318, 402, 317, 14, 87, 178, 88, 95]

BLANCO, NEGRO, AMARILLO, VERDE, ROJO = (255, 255, 255), (20, 20, 20), (60, 220, 255), (60, 220, 60), (60, 60, 255)


# ---------------------------------------------------------------------------
# Cara: landmarks, recorte al formato de FER-2013 y clasificador
# ---------------------------------------------------------------------------
def crear_detector(num_caras=2, video=True):
    """Face Landmarker de MediaPipe: 478 puntos por cara."""
    opciones = vision.FaceLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=RUTA_LANDMARKER),
        running_mode=vision.RunningMode.VIDEO if video else vision.RunningMode.IMAGE,
        num_faces=num_caras)
    return vision.FaceLandmarker.create_from_options(opciones)


def detectar(detector, img_bgr, instante_ms=None):
    """Landmarks (478x2, en píxeles) de cada cara, ordenadas de izquierda a derecha.
    En modo vídeo hay que pasar un instante en milisegundos que vaya siempre en aumento."""
    imagen = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)))
    r = detector.detect(imagen) if instante_ms is None else detector.detect_for_video(imagen, int(instante_ms))
    alto, ancho = img_bgr.shape[:2]
    caras = [np.array([[p.x * ancho, p.y * alto] for p in lm]) for lm in r.face_landmarks]
    return sorted(caras, key=lambda pts: pts[:, 0].mean())


def recortar_cara(gris, puntos):
    """Endereza la cara (ojos en horizontal) y la recorta a 48x48 con los ojos en la misma
    posición que en FER-2013, que es como espera recibirla el modelo."""
    ojo_a, ojo_b = puntos[[33, 133]].mean(axis=0), puntos[[362, 263]].mean(axis=0)
    ojo_izq, ojo_der = (ojo_a, ojo_b) if ojo_a[0] < ojo_b[0] else (ojo_b, ojo_a)
    angulo = np.degrees(np.arctan2(ojo_der[1] - ojo_izq[1], ojo_der[0] - ojo_izq[0]))
    centro = (ojo_izq + ojo_der) / 2
    lado = 192    # recortamos a 192x192 y reducimos a 48x48 con INTER_AREA (menos aliasing)
    escala = DISTANCIA_OJOS * lado / np.linalg.norm(ojo_der - ojo_izq)
    M = cv2.getRotationMatrix2D((float(centro[0]), float(centro[1])), angulo, escala)
    M[0, 2] += lado / 2 - centro[0]
    M[1, 2] += OJOS_Y * lado - centro[1]
    cara = cv2.warpAffine(gris, M, (lado, lado), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    return cv2.resize(cara, (48, 48), interpolation=cv2.INTER_AREA)


class ClasificadorCNN:
    """Nuestra CNN de emociones (entrenada en el apartado 3 del cuaderno)."""

    def __init__(self):
        import keras   # Keras 3 directamente: DeepFace cambia tf.keras por la versión antigua
        self.modelo = keras.models.load_model(RUTA_CNN)

    def probabilidades(self, caras):
        x = np.stack(caras).astype('float32')[..., None] / 255.0
        return np.asarray(self.modelo(x, training=False))


# ---------------------------------------------------------------------------
# Cara prestada: deformación por triángulos y pegado
# ---------------------------------------------------------------------------
def triangulacion(puntos):
    """Triángulos de Delaunay sobre los 468 puntos de la malla (sin los 10 del iris)."""
    return Delaunay(puntos[:468]).simplices


def deformar(img_origen, pts_origen, pts_destino, triangulos, forma):
    """Lleva la cara de img_origen a la posición y forma de pts_destino. Cada triángulo tiene
    su propia transformación afín: para cada píxel del destino calculamos de qué triángulo es
    y de qué punto del origen viene, y hacemos un único cv2.remap (mucho más rápido que
    deformar los 898 triángulos uno a uno)."""
    alto, ancho = forma[:2]
    x0, y0 = np.maximum(np.floor(pts_destino[:468].min(axis=0)).astype(int), 0)
    x1, y1 = np.minimum(np.ceil(pts_destino[:468].max(axis=0)).astype(int) + 1, [ancho, alto])
    salida = np.zeros((alto, ancho, 3), np.uint8)
    cubierto = np.zeros((alto, ancho), np.uint8)
    if x1 - x0 < 10 or y1 - y0 < 10:
        return salida, cubierto
    # 1) Número de triángulo de cada píxel del recuadro de la cara (-1 = ninguno)
    ids = np.full((y1 - y0, x1 - x0), -1, np.int32)
    for t, tri in enumerate(triangulos):
        cv2.fillConvexPoly(ids, np.round(pts_destino[tri] - [x0, y0]).astype(np.int32), int(t))
    # 2) Transformación afín destino -> origen de cada triángulo: [x y 1] @ A = [x' y']
    D = np.concatenate([pts_destino[triangulos], np.ones((len(triangulos), 3, 1))], axis=2)
    try:
        A = np.linalg.solve(D, pts_origen[triangulos])
    except np.linalg.LinAlgError:          # algún triángulo degenerado (tres puntos alineados)
        A = np.linalg.pinv(D) @ pts_origen[triangulos]
    # 3) Coordenadas de origen de cada píxel y un único remap
    ys, xs = np.nonzero(ids >= 0)
    t, px, py = ids[ys, xs], xs + x0, ys + y0
    mapa_x = np.full(ids.shape, -1, np.float32)
    mapa_y = np.full(ids.shape, -1, np.float32)
    mapa_x[ys, xs] = A[t, 0, 0] * px + A[t, 1, 0] * py + A[t, 2, 0]
    mapa_y[ys, xs] = A[t, 0, 1] * px + A[t, 1, 1] * py + A[t, 2, 1]
    salida[y0:y1, x0:x1] = cv2.remap(img_origen, mapa_x, mapa_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    cubierto[y0:y1, x0:x1][ids >= 0] = 255
    return salida, cubierto


def poner_cara(fotograma, img_origen, pts_origen, pts_destino, triangulos, mantener_boca=True):
    """Pone la cara de img_origen sobre la cara del fotograma que tiene los landmarks pts_destino.
    Con mantener_boca, el interior de la boca sigue siendo el real (dientes, lengua)."""
    cara, cubierto = deformar(img_origen, pts_origen, pts_destino, triangulos, fotograma.shape)
    mascara = np.zeros(fotograma.shape[:2], np.uint8)
    cv2.fillConvexPoly(mascara, cv2.convexHull(pts_destino[OVALO].astype(np.int32)), 255)
    if mantener_boca:
        cv2.fillPoly(mascara, [pts_destino[BOCA_INTERIOR].astype(np.int32)], 0)
    tam = max(3, int(0.03 * np.ptp(pts_destino[:, 0])) | 1)
    mascara = cv2.bitwise_and(cv2.erode(mascara, np.ones((tam, tam), np.uint8)), cubierto)

    x, y, w, h = cv2.boundingRect(mascara)
    alto, ancho = fotograma.shape[:2]
    if w == 0 or h == 0:
        return fotograma
    if x > 1 and y > 1 and x + w < ancho - 1 and y + h < alto - 1:
        # Clonado de Poisson: conserva los detalles de la cara prestada pero toma el color y
        # la iluminación del fotograma en el borde de la máscara
        return cv2.seamlessClone(cara, fotograma, mascara, (x + w // 2, y + h // 2), cv2.NORMAL_CLONE)
    # Si la cara toca el borde de la imagen, seamlessClone falla: mezcla con el borde difuminado
    alfa = cv2.GaussianBlur(mascara, (2 * tam + 1, 2 * tam + 1), 0).astype(np.float32)[..., None] / 255
    return (alfa * cara + (1 - alfa) * fotograma).astype(np.uint8)


def cargar_caras_prestadas(detector):
    """Imágenes de la carpeta imagenes/ con sus landmarks (se calculan una sola vez)."""
    caras = []
    for ruta in sorted(glob.glob(os.path.join(CARPETA_CARAS, '*.jpg')) + glob.glob(os.path.join(CARPETA_CARAS, '*.png'))):
        img = cv2.imread(ruta)
        pts = detectar(detector, img) if img is not None else []
        if pts:
            caras.append((os.path.basename(ruta), img, pts[0]))
    return caras


# ---------------------------------------------------------------------------
# Cámara y dibujo
# ---------------------------------------------------------------------------
def leer(cap):
    """Siguiente fotograma en modo espejo. Con la webcam toleramos fallos sueltos; None = se acabó."""
    for _ in range(30):
        ok, frame = cap.read()
        if ok:
            return cv2.flip(frame, 1)
        time.sleep(0.02)
    return None


def abrir_camara(fuente):
    """Abre la webcam (número) o un vídeo (ruta). En Windows probamos primero DirectShow,
    porque con algunas webcams el sistema de captura por defecto no entrega imágenes."""
    if not fuente.isdigit():
        return cv2.VideoCapture(fuente)
    for sistema in ([cv2.CAP_DSHOW] if os.name == 'nt' else []) + [cv2.CAP_ANY]:
        cap = cv2.VideoCapture(int(fuente), sistema)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        for _ in range(30):                         # algunas webcams tardan en arrancar
            if cap.read()[0]:
                return cap
            time.sleep(0.05)
        cap.release()
    raise SystemExit('No se puede leer la cámara %s. Cierra los programas que la usen (Teams, Discord, navegador...),\n'
                     'revisa en Windows "Privacidad > Cámara > Permitir que las aplicaciones de escritorio accedan"\n'
                     'o prueba con otra cámara: --camara 1' % fuente)


FUENTES = {}
def escribir(img, textos):
    """Escribe los textos con PIL, porque cv2.putText no admite tildes ni '¡'.
    Cada texto es ((x, y), texto, tamaño, color, centrado)."""
    if not textos:
        return img
    pil = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    d = ImageDraw.Draw(pil)
    for (x, y), texto, tam, color, centrado in textos:
        if tam not in FUENTES:
            try:
                FUENTES[tam] = ImageFont.truetype('arialbd.ttf', tam)       # Windows
            except OSError:                                                 # otros sistemas
                from matplotlib import font_manager
                FUENTES[tam] = ImageFont.truetype(font_manager.findfont('DejaVu Sans:bold'), tam)
        if centrado:
            x -= d.textlength(texto, font=FUENTES[tam]) / 2
        d.text((x, y), texto, font=FUENTES[tam], fill=color[::-1], stroke_width=max(1, tam // 14), stroke_fill=(0, 0, 0))
    return cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)


def panel(img, p1, p2, alfa=0.55):
    """Rectángulo negro translúcido para que se lean los textos."""
    (x1, y1), (x2, y2) = np.maximum(p1, 0), np.minimum(p2, [img.shape[1], img.shape[0]])
    if x2 > x1 and y2 > y1:
        img[y1:y2, x1:x2] = (img[y1:y2, x1:x2] * (1 - alfa)).astype(np.uint8)


def dibujar_emoji(img, centro, r, emocion):
    """Emoji de cada emoción, dibujado con primitivas de OpenCV (diseño propio)."""
    cx, cy, r = int(centro[0]), int(centro[1]), max(int(r), 8)
    aa, g = cv2.LINE_AA, max(2, r // 12)
    cv2.circle(img, (cx, cy), r, (60, 90, 235) if emocion == 'enfado' else (40, 205, 255), -1, aa)
    ox, oy, ojo = int(0.36 * r), int(0.18 * r), max(2, r // 9)
    if emocion == 'alegria':
        for s in (-1, 1):
            cv2.ellipse(img, (cx + s * ox, cy - oy + ojo), (int(0.14 * r), int(0.12 * r)), 0, 180, 360, NEGRO, g, aa)
        cv2.ellipse(img, (cx, cy + int(0.18 * r)), (int(0.5 * r), int(0.42 * r)), 0, 0, 180, NEGRO, -1, aa)
    elif emocion == 'sorpresa':
        for s in (-1, 1):
            cv2.circle(img, (cx + s * ox, cy - oy), int(ojo * 1.8), BLANCO, -1, aa)
            cv2.circle(img, (cx + s * ox, cy - oy), ojo, NEGRO, -1, aa)
        cv2.ellipse(img, (cx, cy + int(0.42 * r)), (int(0.16 * r), int(0.22 * r)), 0, 0, 360, NEGRO, -1, aa)
    else:
        for s in (-1, 1):
            cv2.circle(img, (cx + s * ox, cy - oy), ojo, NEGRO, -1, aa)
        if emocion == 'enfado':                     # cejas que bajan hacia el centro y boca hacia abajo
            for s in (-1, 1):
                cv2.line(img, (cx + s * int(0.58 * r), cy - int(0.5 * r)), (cx + s * int(0.14 * r), cy - int(0.3 * r)), NEGRO, g + 1, aa)
            cv2.ellipse(img, (cx, cy + int(0.6 * r)), (int(0.32 * r), int(0.2 * r)), 0, 180, 360, NEGRO, g + 1, aa)
        elif emocion == 'tristeza':                 # cejas que suben hacia el centro, boca hacia abajo y lágrima
            for s in (-1, 1):
                cv2.line(img, (cx + s * int(0.58 * r), cy - int(0.3 * r)), (cx + s * int(0.16 * r), cy - int(0.48 * r)), NEGRO, g, aa)
            cv2.ellipse(img, (cx, cy + int(0.62 * r)), (int(0.34 * r), int(0.24 * r)), 0, 180, 360, NEGRO, g + 1, aa)
            cv2.circle(img, (cx + ox, cy + int(0.22 * r)), int(0.1 * r), (240, 170, 60), -1, aa)
        else:                                       # neutral
            cv2.line(img, (cx - int(0.3 * r), cy + int(0.42 * r)), (cx + int(0.3 * r), cy + int(0.42 * r)), NEGRO, g + 1, aa)


# ---------------------------------------------------------------------------
# Prototipo 1: ¡Imita la emoción!
# ---------------------------------------------------------------------------
T_CUENTA, T_IMITAR, T_RESULTADO = 3.0, 2.5, 2.5        # segundos
COLOR_JUGADOR = {'J1': (235, 150, 40), 'J2': (40, 140, 255)}


def juego(cap, rondas):
    print('Cargando la CNN...')
    cnn = ClasificadorCNN()
    detector = crear_detector(num_caras=2, video=True)
    estado, t_estado, ronda, objetivos = 'inicio', time.time(), 0, []
    puntos, ganados, medidas, suavizado = {'J1': 0, 'J2': 0}, {}, {}, {}
    anonimo, t0, t_anterior, fps = False, time.time(), time.time(), 0.0

    while True:
        frame = leer(cap)
        if frame is None:
            break
        alto, ancho = frame.shape[:2]
        ahora, textos = time.time(), []

        # 1) Landmarks de cada cara (J1 = la de la izquierda) y 2) emoción con la CNN
        caras = detectar(detector, frame, (ahora - t0) * 1000)
        jugadores = ['J1', 'J2'][:len(caras)]
        if caras:
            gris = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            for j, p in zip(jugadores, cnn.probabilidades([recortar_cara(gris, pts) for pts in caras])):
                # media móvil: un fotograma suelto (un parpadeo) no decide la ronda
                suavizado[j] = p if j not in suavizado else 0.6 * suavizado[j] + 0.4 * p
        suavizado = {j: p for j, p in suavizado.items() if j in jugadores}

        # 3) Lógica del juego: cuenta atrás -> imitar -> resultado
        objetivo = objetivos[ronda] if estado in ('cuenta', 'imitar', 'resultado') else None
        if estado == 'cuenta' and ahora - t_estado > T_CUENTA:
            estado, t_estado, medidas = 'imitar', ahora, {}
        elif estado == 'imitar':
            for j in jugadores:
                medidas.setdefault(j, []).append(suavizado[j][CLASES.index(objetivo)])
            if ahora - t_estado > T_IMITAR:
                # Puntos = mejor probabilidad que ha dado la CNN a la emoción pedida (x100)
                ganados = {j: int(round(100 * max(v))) for j, v in medidas.items()}
                for j, p in ganados.items():
                    puntos[j] += p
                estado, t_estado = 'resultado', ahora
        elif estado == 'resultado' and ahora - t_estado > T_RESULTADO:
            ronda += 1
            estado, t_estado = ('final' if ronda >= len(objetivos) else 'cuenta'), ahora

        # 4) Dibujo: cada cara con su emoción y sus barras de probabilidad
        for j, pts in zip(jugadores, caras):
            (x1, y1), (x2, y2) = pts.min(axis=0).astype(int), pts.max(axis=0).astype(int)
            color, vista = COLOR_JUGADOR[j], CLASES[int(suavizado[j].argmax())]
            if anonimo:
                dibujar_emoji(frame, ((x1 + x2) / 2, (y1 + y2) / 2), 0.62 * max(x2 - x1, y2 - y1), vista)
            else:
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 3, cv2.LINE_AA)
            textos.append(((x1, y1 - 34), '%s · %s' % (j, NOMBRES[vista]), 24, color, False))
            bx = x2 + 15 if (j == 'J2' or len(caras) == 1) and x2 + 260 < ancho else max(x1 - 260, 5)
            panel(frame, (bx - 6, y1 - 6), (bx + 245, y1 + 112))
            for k, c in enumerate(CLASES):
                yy = y1 + k * 22
                cv2.rectangle(frame, (bx + 88, yy), (bx + 88 + int(150 * suavizado[j][k]), yy + 18), VERDE if c == objetivo else color, -1)
                cv2.rectangle(frame, (bx + 88, yy), (bx + 238, yy + 18), (200, 200, 200), 1)
                textos.append(((bx, yy), c, 15, BLANCO, False))
            if estado == 'resultado' and j in ganados:
                textos.append((((x1 + x2) // 2, y2 + 10), '+%d' % ganados[j], 54, VERDE, True))

        # Cabecera, marcador y mensajes de cada estado
        panel(frame, (0, 0), (ancho, 120))
        textos += [((20, 15), '¡IMITA LA EMOCIÓN!', 38, AMARILLO, False), ((20, 65), '%.0f fps' % fps, 20, BLANCO, False)]
        if estado != 'inicio':
            textos.append(((ancho - 250, 15), 'Ronda %d/%d' % (min(ronda + 1, len(objetivos)), len(objetivos)), 30, BLANCO, False))
            for k, j in enumerate(['J1', 'J2']):
                textos.append(((ancho - 250 + k * 125, 62), '%s: %d' % (j, puntos[j]), 26, COLOR_JUGADOR[j], False))
        if estado == 'inicio':
            textos.append(((ancho // 2, alto - 90), 'Poneos delante de la cámara (1 o 2 jugadores) y pulsad ESPACIO', 30, BLANCO, True))
        elif estado == 'final':
            panel(frame, (ancho // 4, alto // 3), (3 * ancho // 4, 2 * alto // 3), 0.7)
            if puntos['J2'] == 0:
                titulo = 'Fin de la partida'
            elif puntos['J1'] == puntos['J2']:
                titulo = '¡Empate!'
            else:
                titulo = '¡Gana %s!' % max(puntos, key=puntos.get)
            textos.append(((ancho // 2, alto // 3 + 25), titulo, 64, BLANCO, True))
            textos.append(((ancho // 2, alto // 3 + 110), 'J1: %d   ·   J2: %d   ·   ESPACIO para volver a jugar' % (puntos['J1'], puntos['J2']), 26, BLANCO, True))
        else:
            dibujar_emoji(frame, (ancho // 2 - 130, 60), 48, objetivo)
            textos.append(((ancho // 2 - 70, 30), '¡%s!' % NOMBRES[objetivo].upper(), 44, BLANCO, False))
            if estado == 'cuenta':
                textos.append(((ancho // 2, alto // 2 - 80), str(int(np.ceil(T_CUENTA - (ahora - t_estado)))), 140, AMARILLO, True))
            elif estado == 'imitar':
                textos.append(((ancho // 2, alto - 110), '¡AHORA!', 60, VERDE, True))
                cv2.rectangle(frame, (ancho // 4, alto - 40), (ancho // 4 + int(ancho / 2 * (ahora - t_estado) / T_IMITAR), alto - 20), VERDE, -1)
        if not caras:
            textos.append(((ancho // 2, alto // 2), 'No se detecta ninguna cara', 36, ROJO, True))

        fps, t_anterior = 0.9 * fps + 0.1 / max(ahora - t_anterior, 1e-3), ahora
        cv2.imshow('P5 - Imita la emocion', escribir(frame, textos))
        tecla = cv2.waitKey(1) & 0xFF
        if tecla in (27, ord('q')):
            break
        elif tecla == ord(' ') and estado in ('inicio', 'final'):
            objetivos = (random.sample(CLASES, len(CLASES)) * (rondas // len(CLASES) + 1))[:rondas]
            estado, t_estado, ronda, puntos = 'cuenta', ahora, 0, {'J1': 0, 'J2': 0}
        elif tecla == ord('a'):
            anonimo = not anonimo
    detector.close()


# ---------------------------------------------------------------------------
# Prototipo 2: Cara prestada
# ---------------------------------------------------------------------------
def cara_prestada(cap):
    detector_img = crear_detector(num_caras=1, video=False)
    prestadas = cargar_caras_prestadas(detector_img)
    detector_img.close()
    if not prestadas:
        raise SystemExit('No se ha encontrado ninguna cara en la carpeta imagenes/')
    print('Caras prestadas:', [n for n, _, _ in prestadas])
    triangulos = triangulacion(prestadas[0][2])       # misma malla para todas las caras
    detector = crear_detector(num_caras=2, video=True)
    cnn = None
    actual, intercambio, original, malla, emociones = 0, False, False, False, False
    t0, t_anterior, fps = time.time(), time.time(), 0.0

    while True:
        frame = leer(cap)
        if frame is None:
            break
        alto, ancho = frame.shape[:2]
        ahora, textos = time.time(), []
        caras = detectar(detector, frame, (ahora - t0) * 1000)
        salida = frame.copy()

        if not original:
            if intercambio and len(caras) == 2:         # cada persona recibe la cara de la otra
                for a, b in [(0, 1), (1, 0)]:
                    salida = poner_cara(salida, frame, caras[a], caras[b], triangulos)
            else:
                for k, pts in enumerate(caras):
                    _, img, pts_origen = prestadas[(actual + k) % len(prestadas)]
                    salida = poner_cara(salida, img, pts_origen, pts, triangulos)
        if malla:
            for pts in caras:
                cv2.polylines(salida, [p.astype(np.int32) for p in pts[triangulos]], True, (255, 255, 120), 1, cv2.LINE_AA)

        # Emoción de la cara real y de la cara con el filtro (con los mismos landmarks)
        if emociones and caras:
            cnn = cnn or ClasificadorCNN()
            recortes = [recortar_cara(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), pts) for img in (frame, salida) for pts in caras]
            probs = cnn.probabilidades(recortes)
            for k, pts in enumerate(caras):
                real, filtro = CLASES[probs[k].argmax()], CLASES[probs[len(caras) + k].argmax()]
                x1, y2 = int(pts[:, 0].min()), int(pts[:, 1].max())
                panel(salida, (x1 - 5, y2 + 5), (x1 + 330, y2 + 75), 0.6)
                textos.append(((x1, y2 + 10), 'Real: %s' % NOMBRES[real], 24, BLANCO, False))
                textos.append(((x1, y2 + 40), 'Con filtro: %s' % NOMBRES[filtro], 24, VERDE if real == filtro else ROJO, False))

        panel(salida, (0, 0), (ancho, 90))
        modo = 'Original' if original else ('Intercambio' if intercambio else 'Cara: %s' % prestadas[actual][0])
        textos += [((20, 12), 'CARA PRESTADA', 36, AMARILLO, False), ((20, 56), '%s   ·   %.0f fps' % (modo, fps), 20, BLANCO, False)]
        if not caras:
            textos.append(((ancho // 2, alto // 2), 'No se detecta ninguna cara', 36, ROJO, True))

        fps, t_anterior = 0.9 * fps + 0.1 / max(ahora - t_anterior, 1e-3), ahora
        cv2.imshow('P5 - Cara prestada', escribir(salida, textos))
        tecla = cv2.waitKey(1) & 0xFF
        if tecla in (27, ord('q')):
            break
        elif tecla == ord(' '):
            actual = (actual + 1) % len(prestadas)
        elif tecla in map(ord, 'iote'):
            intercambio ^= tecla == ord('i')
            original ^= tecla == ord('o')
            malla ^= tecla == ord('t')
            emociones ^= tecla == ord('e')
    detector.close()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Prototipos de la práctica 5')
    parser.add_argument('prototipo', choices=['juego', 'cara'])
    parser.add_argument('--camara', default='0', help='número de la webcam o ruta de un vídeo')
    parser.add_argument('--rondas', type=int, default=5)
    args = parser.parse_args()
    fuente = args.camara if args.camara.isdigit() else os.path.abspath(args.camara)
    print('Abriendo la cámara...')
    cap = abrir_camara(fuente)
    if args.prototipo == 'juego':
        juego(cap, args.rondas)
    else:
        cara_prestada(cap)
    cap.release()
    cv2.destroyAllWindows()
