import cv2
import numpy as np
import os
import time

IMG_DIR = "imagenes"
RES_DIR = "resultados"

# Mapeo de carpetas de salida
OUTPUT_DIRS = {
    '1': "1_redimension",
    '2': "2_canales",
    '3': "3_canales_rgb",
    '4': "4_dibujo",
    '5': "5_threshold",
    '6': "6_paint"
}

def get_output_path(carpeta, nombre):
    """Genera ruta completa para guardar resultados"""
    ruta = os.path.join(RES_DIR, OUTPUT_DIRS[carpeta])
    os.makedirs(ruta, exist_ok=True)
    return os.path.join(ruta, nombre)

def cargar_imagenes():
    """Carga las 3 imágenes"""
    nombres = ["imagen1.jpg", "imagen2.jpg", "imagen3.jpg"]
    imgs = []
    for n in nombres:
        img = cv2.imread(os.path.join(IMG_DIR, n))
        if img is None:
            print(f"Error: No se encuentra {n}")
            return []
        imgs.append(img)
    return imgs

def redimensionar():
    """Redimensiona todas las imágenes al tamaño más grande"""
    imgs = cargar_imagenes()
    if not imgs: return
    
    h, w = max(i.shape[0] for i in imgs), max(i.shape[1] for i in imgs)
    for i, img in enumerate(imgs):
        nombre = f"redimension_imagen{i+1}.png"
        cv2.imwrite(get_output_path('1', nombre), cv2.resize(img, (w, h)))
    print("Imagenes redimensionadas guardadas en resultados/1_redimension/")

def combinar_canales():
    """Combina canales de todas las imágenes en diferentes combinaciones"""
    imgs = cargar_imagenes()
    if not imgs: return
    
    h, w = max(i.shape[0] for i in imgs), max(i.shape[1] for i in imgs)
    imgs = [cv2.resize(i, (w, h)) for i in imgs]
    
    b1, g1, r1 = cv2.split(imgs[0])  # imagen1
    b2, g2, r2 = cv2.split(imgs[1])  # imagen2
    b3, g3, r3 = cv2.split(imgs[2])  # imagen3
    
    # Combinaciones posibles
    combinaciones = {
        "combinacion_B3_G2_R1": [b3, g2, r1],
        "combinacion_B1_G2_R3": [b1, g2, r3],
        "combinacion_B2_G1_R3": [b2, g1, r3],
        "combinacion_B3_G1_R2": [b3, g1, r2],
        "combinacion_B1_G3_R2": [b1, g3, r2],
        "combinacion_B2_G3_R1": [b2, g3, r1]
    }
    
    for nombre, canales in combinaciones.items():
        combinada = cv2.merge(canales)
        cv2.imwrite(get_output_path('2', f"{nombre}.png"), combinada)
        
        # Guardar negativo y gris de cada combinación
        cv2.imwrite(get_output_path('2', f"{nombre}_negativo.png"), 255 - combinada)
        cv2.imwrite(get_output_path('2', f"{nombre}_gris.png"), cv2.cvtColor(combinada, cv2.COLOR_BGR2GRAY))
    
    print(f"Se generaron {len(combinaciones)} combinaciones con sus negativos y versiones en gris")
    print("Todo guardado en resultados/2_canales/")

def visualizar_canales():
    """Muestra canales RGB individuales de todas las imágenes"""
    imgs = cargar_imagenes()
    if not imgs: return
    
    for idx, img in enumerate(imgs):
        b, g, r = cv2.split(img)
        
        # Crear y guardar cada canal
        canal_rojo = cv2.merge([np.zeros_like(b), np.zeros_like(g), r])
        canal_verde = cv2.merge([np.zeros_like(b), g, np.zeros_like(r)])
        canal_azul = cv2.merge([b, np.zeros_like(g), np.zeros_like(r)])
        
        cv2.imwrite(get_output_path('3', f"imagen{idx+1}_canal_rojo.png"), canal_rojo)
        cv2.imwrite(get_output_path('3', f"imagen{idx+1}_canal_verde.png"), canal_verde)
        cv2.imwrite(get_output_path('3', f"imagen{idx+1}_canal_azul.png"), canal_azul)
    
    print(f"Canales RGB separados de {len(imgs)} imagenes")
    print("Guardados en resultados/3_canales_rgb/")

def dibujar():
    """Dibuja círculo y texto en todas las imágenes"""
    imgs = cargar_imagenes()
    if not imgs: return
    
    for idx, img in enumerate(imgs):
        h, w = img.shape[:2]
        
        # Dibujar elementos
        cv2.circle(img, (w//2, h//2), 80, (0, 255, 0), 3)
        cv2.putText(img, f"Imagen {idx+1}", (50, 50), 
                   cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 0), 2)
        
        # Dibujar también en la otra esquina
        cv2.putText(img, f"Procesada", (w-150, 50), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
        
        cv2.imwrite(get_output_path('4', f"imagen{idx+1}_con_dibujo.png"), img)
    
    print(f"Dibujos aplicados a {len(imgs)} imagenes")
    print("Guardados en resultados/4_dibujo/")

def threshold():
    """Aplica diferentes umbrales a todas las imágenes"""
    imgs = cargar_imagenes()
    if not imgs: return
    
    umbrales = [100, 120, 150, 180]
    
    for idx, img in enumerate(imgs):
        # Convertir a escala de grises
        gris = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        
        for umbral in umbrales:
            _, resultado = cv2.threshold(gris, umbral, 255, cv2.THRESH_BINARY)
            cv2.imwrite(get_output_path('5', f"imagen{idx+1}_umbral_{umbral}.png"), resultado)
    
    print(f"Threshold aplicado a {len(imgs)} imagenes con {len(umbrales)} umbrales diferentes")
    print("Guardados en resultados/5_threshold/")

def paint():
    """Paint interactivo con rectángulos - guarda el dibujo final"""
    canvas = np.zeros((500, 700, 3), dtype=np.uint8)
    drawing, start = False, (0, 0)
    rect_count = 0
    
    def mouse(e, x, y, f, p):
        nonlocal drawing, start, rect_count
        if e == cv2.EVENT_LBUTTONDOWN:
            drawing, start = True, (x, y)
        elif e == cv2.EVENT_LBUTTONUP:
            drawing = False
            rect_count += 1
            # Dibujar con color aleatorio
            color = tuple(np.random.randint(0, 255, 3).tolist())
            cv2.rectangle(canvas, start, (x, y), color, 2)
    
    ventana = "Paint (ESC/salir, S/guardar, C/limpiar)"
    cv2.namedWindow(ventana)
    cv2.setMouseCallback(ventana, mouse)
    
    while True:
        cv2.imshow(ventana, canvas)
        k = cv2.waitKey(1) & 0xFF
        if k == 27: break
        if k == ord('s'): 
            timestamp = int(time.time())
            cv2.imwrite(get_output_path('6', f"paint_{timestamp}.png"), canvas)
            cv2.imwrite(get_output_path('6', f"paint_final.png"), canvas)
            print(f"Paint guardado en resultados/6_paint/ (rectangulos: {rect_count})")
        if k == ord('c'): 
            canvas[:] = 0
            rect_count = 0
            print("Lienzo limpiado")
    
    cv2.destroyAllWindows()

def menu():
    """Menú principal"""
    opciones = {
        '1': ("Redimensionar imagenes", redimensionar),
        '2': ("Combinar canales", combinar_canales),
        '3': ("Separar canales RGB", visualizar_canales),
        '4': ("Dibujar en imagenes", dibujar),
        '5': ("Threshold binario", threshold),
        '6': ("Paint interactivo", paint)
    }
    
    while True:
        print("\n" + "="*40)
        print("PROCESAMIENTO DE IMAGENES")
        print("="*40)
        for k, (nom, _) in opciones.items():
            print(f"{k}. {nom}")
        print("0. Salir")
        print("-"*40)
        
        op = input("Seleccione una opcion: ")
        if op == '0': 
            print("Programa finalizado")
            break
        if op in opciones: 
            print(f"\nEjecutando: {opciones[op][0]}")
            print("-"*40)
            opciones[op][1]()
        else: 
            print("Opcion invalida")

if __name__ == "__main__":
    menu()