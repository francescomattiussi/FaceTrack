import cv2
import mediapipe as mp
import json
import numpy as np
import time
import sys
import os

# Importa configurazioni MediaPipe (uguali a face_tracker.py)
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
        from mediapipe.python.solutions import face_mesh as mp_face_mesh
        from mediapipe.python.solutions import drawing_utils as mp_drawing
        from mediapipe.python.solutions import drawing_styles as mp_drawing_styles

def playback(filename):
    if not os.path.exists(filename):
        print(f"File non trovato: {filename}")
        return

    print(f"Caricamento dati da {filename}...")
    with open(filename, 'r') as f:
        tracking_data = json.load(f)
    print(f"Caricati {len(tracking_data)} frame.")

    # Dimensioni fisse per la finestra di playback (simili a una webcam standard)
    width, height = 640, 480
    
    print("Avvio playback. Premi 'q' per uscire.")
    
    start_play_time = time.time()
    
    for i, frame_data in enumerate(tracking_data):
        # Sincronizzazione temporale
        target_time = frame_data["timestamp"]
        current_play_time = time.time() - start_play_time
        
        wait_time = target_time - current_play_time
        if wait_time > 0:
            time.sleep(wait_time)
            
        # Crea sfondo bianco
        white_bg = np.ones((height, width, 3), dtype=np.uint8) * 255
        
        # Ricostruisci oggetto landmarks per MediaPipe drawing utils
        # MediaPipe si aspetta un oggetto con attributo .landmark che è una lista di punti con .x, .y, .z
        class Point:
            def __init__(self, x, y, z):
                self.x = x
                self.y = y
                self.z = z
                self.visibility = 0.0
                self.presence = 0.0
                
            def HasField(self, field_name):
                return False
                
        landmarks_list = [Point(lm['x'], lm['y'], lm['z']) for lm in frame_data["landmarks"]]
        
        # Classe wrapper per simulare la struttura che si aspetta draw_landmarks (NormalizedLandmarkList)
        class LandmarkListWrapper:
            def __init__(self, landmarks):
                self.landmark = landmarks
                
        wrapped_landmarks = LandmarkListWrapper(landmarks_list)
        
        # Disegna
        mp_drawing.draw_landmarks(
            image=white_bg,
            landmark_list=wrapped_landmarks,
            connections=mp_face_mesh.FACEMESH_TESSELATION,
            landmark_drawing_spec=None,
            connection_drawing_spec=mp_drawing_styles.get_default_face_mesh_tesselation_style())
            
        mp_drawing.draw_landmarks(
            image=white_bg,
            landmark_list=wrapped_landmarks,
            connections=mp_face_mesh.FACEMESH_CONTOURS,
            landmark_drawing_spec=None,
            connection_drawing_spec=mp_drawing_styles.get_default_face_mesh_contours_style())
            
        mp_drawing.draw_landmarks(
            image=white_bg,
            landmark_list=wrapped_landmarks,
            connections=mp_face_mesh.FACEMESH_IRISES,
            landmark_drawing_spec=None,
            connection_drawing_spec=mp_drawing_styles.get_default_face_mesh_iris_connections_style())
            
        cv2.putText(white_bg, f"Frame: {i}/{len(tracking_data)}", (30, height - 30), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA)

        cv2.imshow('Playback Face Tracking', white_bg)
        
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
            
    cv2.destroyAllWindows()

if __name__ == "__main__":
    recordings_dir = "recordings"
    
    # Se la cartella recordings non esiste, controlla nella cartella corrente per retrocompatibilità
    search_dir = recordings_dir if os.path.exists(recordings_dir) else "."

    if len(sys.argv) > 1 and (sys.argv[1] == "--select" or sys.argv[1] == "-s"):
        # Opzione di selezione interattiva
        files = [f for f in os.listdir(search_dir) if f.startswith('tracking_data_') and f.endswith('.json')]
        if not files:
            print(f"Nessun file di tracking trovato in {search_dir}.")
        else:
            # Ordina per data (più recente primo)
            files.sort(key=lambda x: os.path.getctime(os.path.join(search_dir, x)), reverse=True)
            
            print(f"\nFile disponibili in '{search_dir}':")
            for i, f in enumerate(files):
                creation_time = time.ctime(os.path.getctime(os.path.join(search_dir, f)))
                print(f"{i+1}. {f} ({creation_time})")
            
            try:
                choice = input("\nSeleziona il numero del file da riprodurre (o premi Invio per l'ultimo): ")
                if choice.strip() == "":
                    selected_file = os.path.join(search_dir, files[0])
                else:
                    idx = int(choice) - 1
                    if 0 <= idx < len(files):
                        selected_file = os.path.join(search_dir, files[idx])
                    else:
                        print("Selezione non valida.")
                        sys.exit(1)
                
                playback(selected_file)
            except ValueError:
                print("Input non valido.")
    
    elif len(sys.argv) > 1 and not sys.argv[1].startswith("-"):
        # File specifico passato come argomento
        playback(sys.argv[1])
        
    else:
        # Comportamento di default: riproduci l'ultimo
        files = [f for f in os.listdir(search_dir) if f.startswith('tracking_data_') and f.endswith('.json')]
        if files:
            latest_file = max(files, key=lambda x: os.path.getctime(os.path.join(search_dir, x)))
            print(f"Riproduzione dell'ultimo file trovato: {latest_file}")
            print("Suggerimento: usa 'python playback_tracker.py --select' per scegliere un altro file.")
            playback(os.path.join(search_dir, latest_file))
        else:
            print(f"Nessun file di tracking trovato in {search_dir}.")
            print("Esegui prima face_tracker.py per registrare una sessione.")
