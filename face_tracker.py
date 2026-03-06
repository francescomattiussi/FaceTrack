import cv2
import mediapipe as mp
import time
import math
import numpy as np
import json
import datetime
import os

# Tentativo di importazione robusta per mediapipe solutions
try:
    import mediapipe.python.solutions.face_mesh as mp_face_mesh
    import mediapipe.python.solutions.drawing_utils as mp_drawing
    import mediapipe.python.solutions.drawing_styles as mp_drawing_styles
except ImportError:
    try:
        mp_face_mesh = mp.solutions.face_mesh
        mp_drawing = mp.solutions.drawing_utils
        mp_drawing_styles = mp.solutions.drawing_styles
    except AttributeError:
        # Fallback finale
        from mediapipe.python.solutions import face_mesh as mp_face_mesh
        from mediapipe.python.solutions import drawing_utils as mp_drawing
        from mediapipe.python.solutions import drawing_styles as mp_drawing_styles

def calculate_distance(p1, p2):
    return math.sqrt((p1.x - p2.x)**2 + (p1.y - p2.y)**2)

def detect_emotion(landmarks):
    # Indici chiave del Face Mesh
    # Labbra
    upper_lip_top = landmarks[13]
    lower_lip_bottom = landmarks[14]
    mouth_left = landmarks[61]
    mouth_right = landmarks[291]
    
    # Occhi (palpebre)
    left_eye_top = landmarks[159]
    left_eye_bottom = landmarks[145]
    right_eye_top = landmarks[386]
    right_eye_bottom = landmarks[374]
    
    # Sopracciglia (punti centrali)
    left_eyebrow = landmarks[66] 
    right_eyebrow = landmarks[296]
    
    # Riferimenti facciali per normalizzazione
    forehead = landmarks[10]
    chin = landmarks[152]
    
    # Calcolo distanza verticale viso (normalizzazione)
    face_height = calculate_distance(forehead, chin)
    if face_height == 0: return "Sconosciuta"

    # 1. Apertura della bocca (Normalizzata)
    mouth_height = calculate_distance(upper_lip_top, lower_lip_bottom)
    mouth_open_ratio = mouth_height / face_height

    # 2. Curvatura bocca (Sorriso vs Tristezza)
    # Media Y degli angoli vs Media Y del centro
    # Y cresce verso il basso. Se angoli < centro -> Sorriso.
    mouth_corners_y = (mouth_left.y + mouth_right.y) / 2
    mouth_center_y = (upper_lip_top.y + lower_lip_bottom.y) / 2
    smile_ratio = (mouth_center_y - mouth_corners_y) # Positivo = Sorriso
    
    # 3. Altezza sopracciglia (Distanza occhio-sopracciglio)
    left_brow_dist = calculate_distance(left_eye_top, left_eyebrow)
    right_brow_dist = calculate_distance(right_eye_top, right_eyebrow)
    avg_brow_ratio = ((left_brow_dist + right_brow_dist) / 2) / face_height

    # --- Logica Decisionale ---
    emotion = "Neutrale"
    
    # Debug print per calibrazione (opzionale)
    # print(f"Open: {mouth_open_ratio:.3f}, Smile: {smile_ratio:.3f}, Brow: {avg_brow_ratio:.3f}")

    if mouth_open_ratio > 0.08:
        if avg_brow_ratio > 0.045: 
            emotion = "Sorpresa" # Bocca aperta + sopracciglia alzate
        else:
            emotion = "Bocca Aperta" # Forse parla o sbadiglia
            
    elif smile_ratio > 0.02: 
        emotion = "Felice"
        
    elif smile_ratio < -0.015: 
        emotion = "Triste"
        
    elif avg_brow_ratio < 0.025: 
        emotion = "Arrabbiato" # Sopracciglia molto basse/vicine agli occhi

    return emotion

def main():
    # Inizializza MediaPipe Face Mesh
    # mp_face_mesh, mp_drawing, mp_drawing_styles sono definiti sopra

    # Apri la webcam (0 è solitamente la webcam predefinita)
    cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        print("Errore: Impossibile aprire la webcam.")
        return

    # Lista per salvare i dati di tracciamento
    tracking_data = []

    # Configura Face Mesh
    # refine_landmarks=True abilita il rilevamento dettagliato di occhi e iridi
    with mp_face_mesh.FaceMesh(
        max_num_faces=1,
        refine_landmarks=True,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5) as face_mesh:

        print("Premi 'q' per terminare la registrazione e salvare i dati.")
        
        start_time = time.time()
        
        while cap.isOpened():
            success, image = cap.read()
            if not success:
                print("Ignorando frame vuoto.")
                continue

            # Per migliorare le prestazioni, segna l'immagine come non scrivibile
            image.flags.writeable = False
            image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            
            # Esegui il rilevamento
            results = face_mesh.process(image_rgb)

            # Prepara uno sfondo bianco
            h, w, c = image.shape
            white_bg = np.ones((h, w, c), dtype=np.uint8) * 255
            
            if results.multi_face_landmarks:
                for face_landmarks in results.multi_face_landmarks:
                    # Analisi Emozione (solo log)
                    emotion = detect_emotion(face_landmarks.landmark)
                    # print(f"Emozione rilevata: {emotion}") # Decommenta per vedere nel terminale

                    # Salva i dati del frame corrente
                    frame_data = {
                        "timestamp": time.time() - start_time,
                        "emotion": emotion,
                        "landmarks": [{"x": lm.x, "y": lm.y, "z": lm.z} for lm in face_landmarks.landmark]
                    }
                    tracking_data.append(frame_data)
                    
                    # 1. Disegna la tessellatura (la rete di punti sul viso)
                    mp_drawing.draw_landmarks(
                        image=white_bg,
                        landmark_list=face_landmarks,
                        connections=mp_face_mesh.FACEMESH_TESSELATION,
                        landmark_drawing_spec=None,
                        connection_drawing_spec=mp_drawing_styles.get_default_face_mesh_tesselation_style())
                    
                    # 2. Disegna i contorni (sopracciglia, occhi, labbra, contorno viso)
                    mp_drawing.draw_landmarks(
                        image=white_bg,
                        landmark_list=face_landmarks,
                        connections=mp_face_mesh.FACEMESH_CONTOURS,
                        landmark_drawing_spec=None,
                        connection_drawing_spec=mp_drawing_styles.get_default_face_mesh_contours_style())
                    
                    # 3. Disegna le iridi
                    mp_drawing.draw_landmarks(
                        image=white_bg,
                        landmark_list=face_landmarks,
                        connections=mp_face_mesh.FACEMESH_IRISES,
                        landmark_drawing_spec=None,
                        connection_drawing_spec=mp_drawing_styles.get_default_face_mesh_iris_connections_style())

            # Mostra l'immagine risultante (sfondo bianco con tracciamento)
            cv2.imshow('MediaPipe Face Mesh - Tracking Only', white_bg)
            
            # Esci se viene premuto 'q'
            if cv2.waitKey(5) & 0xFF == ord('q'):
                break

    cap.release()
    cv2.destroyAllWindows()
    
    # Assicura che la cartella recordings esista
    output_dir = "recordings"
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    # Salva i dati su file JSON nella cartella recordings
    filename = os.path.join(output_dir, f"tracking_data_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}.json")
    print(f"Salvataggio dati in corso su {filename}...")
    with open(filename, 'w') as f:
        json.dump(tracking_data, f)
    print("Salvataggio completato.")


if __name__ == "__main__":
    main()
