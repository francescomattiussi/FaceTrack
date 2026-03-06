# FaceTrack 🎭

FaceTrack è un'applicazione Python per il tracciamento facciale avanzato e il riconoscimento delle emozioni in tempo reale utilizzando **MediaPipe**.

## ✨ Funzionalità

-   **Tracciamento Mesh**: Rilevamento preciso di 468 punti del viso (inclusi iridi).
-   **Riconoscimento Emozioni**: Analisi geometrica dell'espressione facciale per inferire lo stato emotivo (Felice, Triste, Sorpresa, Arrabbiato, ecc.).
-   **Registrazione Dati**: I dati di tracciamento vengono salvati automaticamente in file JSON nella cartella `recordings/`.
-   **Playback**: Un player dedicato per rivedere le sessioni registrate, visualizzando il tracciamento su sfondo neutro.

## 🛠️ Installazione

1.  Assicurati di avere Python 3.9 o superiore installato.
2.  Clona questo repository o scarica i file.
3.  Crea un virtual environment (consigliato):
    ```bash
    python -m venv venv
    # Windows
    .\venv\Scripts\activate
    # macOS/Linux
    source venv/bin/activate
    ```
4.  Installa le dipendenze:
    ```bash
    pip install -r requirements.txt
    ```

## 🚀 Utilizzo

### Registrazione (Tracking)
Avvia lo script di tracciamento per iniziare a registrare i dati della webcam:

```bash
python face_tracker.py
```
-   Premi **`q`** per terminare la registrazione e salvare i dati.
-   I file verranno salvati in `recordings/tracking_data_YYYYMMDD_HHMMSS.json`.

### Riproduzione (Playback)
Per rivedere l'ultima registrazione effettuata:

```bash
python playback_tracker.py
```

Per selezionare una specifica registrazione dalla lista:

```bash
python playback_tracker.py --select
# oppure
python playback_tracker.py -s
```

## 📦 Struttura del Progetto

-   `face_tracker.py`: Script principale per il tracciamento e la registrazione.
-   `playback_tracker.py`: Player per visualizzare i dati registrati.
-   `requirements.txt`: Elenco delle dipendenze necessarie.
-   `recordings/`: Cartella dove vengono salvati i file JSON delle sessioni (ignorata da git).
