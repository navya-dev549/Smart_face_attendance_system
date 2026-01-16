import os
import cv2
import numpy as np
import pandas as pd
from datetime import datetime, timedelta
import pyttsx3
from reportlab.pdfgen import canvas
import matplotlib.pyplot as plt
import tkinter as tk
from tkinter import simpledialog, messagebox
from PIL import Image, ImageTk

# ---------------- Paths ----------------
BASE_DIR = os.path.dirname(__file__)
FACES_DIR = os.path.join(BASE_DIR, "faces")
ATT_DIR = os.path.join(BASE_DIR, "attendance")
MASTER_FILE = os.path.join(ATT_DIR, "Attendance_Master.csv")
os.makedirs(FACES_DIR, exist_ok=True)
os.makedirs(ATT_DIR, exist_ok=True)

# ---------------- Voice ----------------
engine = pyttsx3.init()
engine.setProperty('rate', 150)
def speak(text):
    try:
        engine.say(text)
        engine.runAndWait()
    except:
        pass

# ---------------- Face Recognizer ----------------
HAAR_PATH = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
face_cascade = cv2.CascadeClassifier(HAAR_PATH)
IMG_SIZE = 200
CONF_THRESHOLD = 75
LATE_THRESHOLD = 5      # minutes
ATTENDANCE_WINDOW = 10  # minutes

def create_recognizer():
    try:
        return cv2.face.LBPHFaceRecognizer_create()
    except:
        raise RuntimeError("Install opencv-contrib-python")

# ---------------- Register Student ----------------
def register_student(root):
    name = simpledialog.askstring("Register Student", "Enter Student Name:", parent=root)
    if not name:
        return
    name = name.strip()
    person_dir = os.path.join(FACES_DIR, name)
    os.makedirs(person_dir, exist_ok=True)
    cap = cv2.VideoCapture(0)
    count = 0
    NUM_CAPTURE = 20
    messagebox.showinfo("Capture", f"Press 'c' to capture {NUM_CAPTURE} images. Press 'q' to quit.")
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        display = frame.copy()
        cv2.putText(display, f"{name} ({count}/{NUM_CAPTURE})", (10,30), cv2.FONT_HERSHEY_SIMPLEX,0.7,(0,255,0),2)
        cv2.imshow("Register - Press c to capture", display)
        key = cv2.waitKey(1) & 0xFF
        if key == ord('c'):
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = face_cascade.detectMultiScale(gray,1.1,4)
            if len(faces)>0:
                x,y,w,h = faces[0]
                face_img = gray[y:y+h,x:x+w]
            else:
                face_img = gray
            face_img = cv2.resize(face_img,(IMG_SIZE,IMG_SIZE))
            cv2.imwrite(os.path.join(person_dir,f"{name}_{count+1}.jpg"), face_img)
            count +=1
            if count>=NUM_CAPTURE:
                break
        elif key == ord('q'):
            break
    cap.release()
    cv2.destroyAllWindows()
    messagebox.showinfo("Register", f"Captured {count} images for {name}")
    speak(f"Captured {count} images for {name}")

# ---------------- Train Recognizer ----------------
def train_recognizer():
    faces, labels = [], []
    label_map = {}
    current_id = 0
    for person in sorted(os.listdir(FACES_DIR)):
        pdir = os.path.join(FACES_DIR, person)
        if not os.path.isdir(pdir):
            continue
        label_map[person] = current_id
        current_id +=1
        label = label_map[person]
        for fname in os.listdir(pdir):
            if not fname.lower().endswith(('.png','.jpg','.jpeg')):
                continue
            img = cv2.imread(os.path.join(pdir,fname), cv2.IMREAD_GRAYSCALE)
            if img is None:
                continue
            faces_rects = face_cascade.detectMultiScale(img,1.1,4)
            if len(faces_rects)>0:
                for x,y,w,h in faces_rects:
                    faces.append(cv2.resize(img[y:y+h,x:x+w],(IMG_SIZE,IMG_SIZE)))
                    labels.append(label)
            else:
                faces.append(cv2.resize(img,(IMG_SIZE,IMG_SIZE)))
                labels.append(label)
    if not faces:
        messagebox.showwarning("Train","No images found")
        return
    recognizer = create_recognizer()
    recognizer.train(faces,np.array(labels))
    recognizer.write("trainer.yml")
    np.save("labels.npy",label_map)
    messagebox.showinfo("Train", f"Training completed for {len(label_map)} people")
    speak("Training completed")

# ---------------- Attendance App ----------------
class AttendanceApp:
    def __init__(self, root):
        self.root = root
        self.running = False
        self.gui_after_id = None
        self.cap = None

        root.title("Smart Face Attendance")
        root.geometry("450x450")
        tk.Label(root,text="SMART FACE ATTENDANCE",font=("Arial",16,"bold")).pack(pady=10)
        self.timer_label = tk.Label(root,text="Time Left: --:--",font=("Arial",14))
        self.timer_label.pack(pady=5)

        tk.Button(root,text="📸 Register Student",width=25,command=lambda: register_student(root)).pack(pady=6)
        tk.Button(root,text="🧠 Train Recognizer",width=25,command=train_recognizer).pack(pady=6)
        tk.Button(root,text="🎥 Start Attendance",width=25,command=self.start_attendance).pack(pady=6)
        tk.Button(root,text="❌ Exit",width=25,command=self.close_app).pack(pady=12)

        # Load recognizer only once
        if os.path.exists("trainer.yml") and os.path.exists("labels.npy"):
            self.recognizer = create_recognizer()
            self.recognizer.read("trainer.yml")
            self.label_map = np.load("labels.npy", allow_pickle=True).item()
            self.reverse_map = {v:k for k,v in self.label_map.items()}
        else:
            self.recognizer = None
            self.label_map = {}
            self.reverse_map = {}

    def start_attendance(self):
        if not self.recognizer:
            messagebox.showwarning("Attendance","Train first")
            return

        self.attendance = {name:"Absent" for name in self.reverse_map.values()}
        self.cap = cv2.VideoCapture(0)
        self.start_time = datetime.now()
        self.cutoff_time = self.start_time + timedelta(minutes=ATTENDANCE_WINDOW)
        self.running = True
        self.frame_count = 0
        speak("Attendance started. Please look at the camera.")
        self.update_frame()

    def update_frame(self):
        if not self.running:
            return
        ret, frame = self.cap.read()
        if not ret:
            self.gui_after_id = self.root.after(100, self.update_frame)
            return

        # Skip frames to improve performance
        self.frame_count += 1
        if self.frame_count % 3 != 0:
            self.gui_after_id = self.root.after(30, self.update_frame)
            return

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray,1.1,5,minSize=(50,50))

        remaining = (self.cutoff_time - datetime.now()).total_seconds()
        if remaining <= 0:
            self.timer_label.config(text="Time Over ⏰")
            self.stop_attendance()
            return

        mins = int(remaining // 60)
        secs = int(remaining % 60)
        self.timer_label.config(text=f"Time Left: {mins:02d}:{secs:02d}")

        for x, y, w, h in faces:
            face_roi = cv2.resize(gray[y:y+h, x:x+w], (IMG_SIZE, IMG_SIZE))
            name, confidence = None, 999
            try:
                label_id, confidence = self.recognizer.predict(face_roi)
                name = self.reverse_map.get(label_id)
            except:
                pass

            if name and confidence < CONF_THRESHOLD:
                if self.attendance[name] == "Absent":
                    now = datetime.now()
                    status = "Present" if now <= self.start_time + timedelta(minutes=LATE_THRESHOLD) else "Late"
                    self.attendance[name] = status
                    speak(f"{name} marked {status}")
            color = (0,255,0) if name else (0,0,255)
            label_text = f"{name} ({self.attendance[name]})" if name else "Unknown"
            cv2.rectangle(frame, (x, y), (x+w, y+h), color, 2)
            cv2.putText(frame, label_text, (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

        # Auto stop when all marked
        if all(v != "Absent" for v in self.attendance.values()):
            self.stop_attendance()
            return

        cv2.imshow("Attendance - Press ESC to stop", frame)
        if cv2.waitKey(1) & 0xFF == 27:
            speak("Attendance stopped by user")
            self.stop_attendance()
            return

        self.gui_after_id = self.root.after(30, self.update_frame)

    def stop_attendance(self):
        if not self.running:
            return
        self.running = False
        if self.cap:
            self.cap.release()
            self.cap = None
        cv2.destroyAllWindows()
        self.save_attendance()

    def save_attendance(self):
        session_dt = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        df = pd.DataFrame([(k,v,session_dt) for k,v in self.attendance.items()],
                          columns=["Name","Status","DateTime"])
        if os.path.exists(MASTER_FILE):
            master_df = pd.read_csv(MASTER_FILE)
            combined = pd.concat([master_df,df],ignore_index=True)
        else:
            combined = df
        combined.to_csv(MASTER_FILE,index=False)
        messagebox.showinfo("Saved",f"Attendance saved to:\n{MASTER_FILE}")
        speak("Attendance saved. Generating graphs and PDF.")
        self.create_graph(df)
        self.create_student_graph(df)
        self.create_pdf(df)

    # -------- Summary Graph (Present/Late/Absent) --------
    def create_graph(self, df):
        present = (df["Status"]=="Present").sum()
        late = (df["Status"]=="Late").sum()
        absent = (df["Status"]=="Absent").sum()
        plt.figure(figsize=(6,4))
        plt.bar(["Present","Late","Absent"], [present, late, absent], color=['green','orange','red'])
        plt.title("Attendance Summary")
        plt.xlabel("Status")
        plt.ylabel("Count")
        plt.tight_layout()
        plt.savefig(os.path.join(ATT_DIR,"attendance_graph.png"))
        plt.show()
        plt.close()

    # -------- Student-wise Graph --------
    def create_student_graph(self, df):
        names = list(df["Name"])
        status = [1 if s != "Absent" else 0 for s in df["Status"]]
        plt.figure(figsize=(7,4))
        plt.bar(names, status, color='skyblue')
        plt.xlabel("Students")
        plt.ylabel("Attendance (1=Present, 0=Absent)")
        plt.title("Individual Student Attendance")
        plt.xticks(rotation=45)
        plt.tight_layout()
        plt.show()

    def create_pdf(self, df):
        ts = datetime.now().strftime("%Y-%m-%d_%H-%M")
        pdf_path = os.path.join(ATT_DIR,f"Attendance_{ts}.pdf")
        c = canvas.Canvas(pdf_path)
        c.setFont("Helvetica-Bold",16)
        c.drawString(160,800,"Smart Face Attendance Report")
        c.setFont("Helvetica",11)
        c.drawString(50,780,f"Session Time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        y=750
        for idx,row in df.iterrows():
            c.drawString(60,y,f"{row['Name']:<25} {row['Status']}")
            y-=18
            if y<60:
                c.showPage()
                y=750
        c.save()
        messagebox.showinfo("PDF Saved",f"PDF saved:\n{pdf_path}")

    def close_app(self):
        self.running=False
        if self.gui_after_id:
            self.root.after_cancel(self.gui_after_id)
        if self.cap:
            self.cap.release()
        cv2.destroyAllWindows()
        self.root.destroy()

# ---------------- Run GUI ----------------
def run_gui():
    root=tk.Tk()
    app=AttendanceApp(root)
    root.mainloop()

if __name__=="__main__":
    run_gui()
