import customtkinter as ctk
import tkinter as tk 
import cv2
import threading
import numpy as np
from PIL import Image, ImageTk
import datetime
import os
import base64
from collections import deque
from ultralytics import YOLO 
import winsound 
import time
import sys 

ctk.set_appearance_mode("dark")
ctk.set_default_color_theme("blue")

# ==================== GLOBAL DATA ====================
fire_history = deque(maxlen=60)
alert_count_today = 0
last_alert_time = None
web_frames = {}
ALARM_ACTIVE = threading.Event() 

# YOLOv8 Model Loading
YOLO_MODEL = None
try:
    YOLO_MODEL = YOLO("model.pt") 
except Exception as e:
    print(f"CRITICAL ERROR: Could not load YOLO model. Check file path: {e}")

# ==================== ALERT FUNCTION (Non-blocking, Continuous) ====================
def alert_sound():
    """Plays a continuous, non-blocking sound alert using winsound while ALARM_ACTIVE is set."""
    try:
        while ALARM_ACTIVE.is_set():
            winsound.Beep(1000, 500)  
            time.sleep(0.5)           
    except:
        print("Alert sound failed (Not supported/busy).")


class FireWatchPRO(ctk.CTk):
    def __init__(self):
        super().__init__()
        # UPDATED WINDOW TITLE
        self.title("FIRE DETECTOR USING YOLOv8")
        
        self.geometry("1280x720") 
        self.update() 

        self.stop_event = threading.Event()

        self.video_width = 800  
        self.video_height = 500
        
        self.fire_hold_frames = 0 
        self.FIRE_PERSISTENCE_LIMIT = 5 
        self.last_threat_level = 0 

        self.big_font = ctk.CTkFont(family="Arial", size=52, weight="bold")
        self.medium_font = ctk.CTkFont(family="Arial", size=28, weight="bold")
        self.small_font = ctk.CTkFont(family="Arial", size=18)

        self.setup_ui()
        self.bind_key_quit() 
        
        threading.Thread(target=self.camera_loop, daemon=True).start()
        threading.Thread(target=self.update_graph, daemon=True).start()
        threading.Thread(target=self.start_web_server, daemon=True).start()

    def bind_key_quit(self):
        self.bind('<KeyPress-q>', self.quit)
        self.protocol("WM_DELETE_WINDOW", self.quit)


    def quit(self, event=None):
        print("Quitting application...")
        self.stop_event.set() 
        ALARM_ACTIVE.clear() 
        time.sleep(0.5) 
        self.destroy() 
        sys.exit(0)


    def setup_ui(self):
        # Header
        header = ctk.CTkFrame(self, height=130, corner_radius=0, fg_color="#0F0F0F")
        header.pack(fill="x")
        header.pack_propagate(False)

        # UPDATED HEADER TEXT
        ctk.CTkLabel(header, text="FIRE DETECTOR USING YOLOv8", font=self.big_font, text_color="#FF0000").pack(side="left", padx=40, pady=20)
        
        self.live_label = ctk.CTkLabel(header, text="● LIVE", font=self.medium_font, text_color="#00FF00")
        self.live_label.pack(side="right", padx=40, pady=20)
        self.blink_effect()

        # Main Content (Unchanged)
        content = ctk.CTkFrame(self)
        content.pack(fill="both", expand=True, padx=25, pady=20)

        # Left: Video (Unchanged)
        video_frame = ctk.CTkFrame(content, corner_radius=25, fg_color="#111")
        video_frame.grid(row=0, column=0, rowspan=2, padx=(0,15), pady=0, sticky="nsew")
        
        self.video_label = ctk.CTkLabel(video_frame, text="Starting Camera...", font=self.medium_font, text_color="#00FF00")
        self.video_label.pack(expand=True, fill="both", padx=20, pady=20)

        # Right Panel setup (Unchanged)
        right_panel = ctk.CTkFrame(content, corner_radius=25)
        right_panel.grid(row=0, column=1, padx=(15,0), pady=0, sticky="nsew")
        
        bottom_panel = ctk.CTkFrame(content, corner_radius=25)
        bottom_panel.grid(row=1, column=1, padx=(15,0), pady=(20,0), sticky="nsew")

        content.grid_columnconfigure(0, weight=4)
        content.grid_columnconfigure(1, weight=1)
        content.grid_rowconfigure(0, weight=3)
        content.grid_rowconfigure(1, weight=1)

        # Status Panel
        status_box = ctk.CTkFrame(right_panel, corner_radius=20, fg_color="#1E1E1E")
        status_box.pack(fill="both", expand=True, padx=20, pady=20)

        ctk.CTkLabel(status_box, text="SYSTEM STATUS", font=("Arial", 22, "bold"), text_color="#00FFFF").pack(pady=(20,15))

        self.status_text = ctk.CTkLabel(status_box, text="ALL CLEAR", font=("Arial", 42, "bold"), text_color="#00FF00")
        self.status_text.pack(pady=30)
        
        # Reinstated: Threat Bar
        self.threat_bar = ctk.CTkProgressBar(status_box, width=300, height=30)
        self.threat_bar.pack(pady=20)
        self.threat_bar.set(0)

        # Reinstated: Threat Label and Title
        ctk.CTkLabel(status_box, text="Threat Level (YOLO Confidence)", font=("Arial", 16), text_color="#FFFFFF").pack()
        self.threat_label = ctk.CTkLabel(status_box, text="0%", font=("Arial", 36, "bold"), text_color="#00FF00")
        self.threat_label.pack(pady=10)
        
        self.alert_today = ctk.CTkLabel(status_box, text=f"Alerts Today: {alert_count_today}", font=("Arial", 20), text_color="#FF6600")
        self.alert_today.pack(pady=20) 

        # Graph + Log Panel (Unchanged)
        graph_box = ctk.CTkFrame(bottom_panel, corner_radius=20, fg_color="#1E1E1E")
        graph_box.pack(fill="both", expand=True, padx=20, pady=20)

        ctk.CTkLabel(graph_box, text="REAL-TIME FIRE PROBABILITY", font=("Arial", 18, "bold"), text_color="#FF0066").pack(pady=(15,5))

        self.graph_canvas = tk.Canvas(graph_box, bg="#111", height=160, highlightthickness=0)
        self.graph_canvas.pack(fill="x", padx=25, pady=10)

        # Alert Log (Unchanged)
        log_box = ctk.CTkFrame(bottom_panel, corner_radius=20, fg_color="#1E1E1E")
        log_box.pack(fill="x", padx=20, pady=(10,20))

        ctk.CTkLabel(log_box, text="EVENT LOG", font=("Arial", 18, "bold"), text_color="#FF0066").pack(anchor="w", padx=25, pady=(15,5))

        self.log_list = tk.Listbox(log_box, bg="#111", fg="#00FF00", font=("Consolas", 12), height=7, activestyle="none")
        self.log_list.pack(fill="x", padx=25, pady=(0,15))

    def blink_effect(self):
        current = self.live_label.cget("text")
        self.live_label.configure(text="● LIVE" if current == "  LIVE" else "  LIVE")
        self.after(700, self.blink_effect)

    def camera_loop(self):
        global alert_count_today, last_alert_time
        cap = cv2.VideoCapture(0)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

        while not self.stop_event.is_set():
            ret, frame = cap.read()
            if not ret:
                if self.stop_event.is_set(): 
                    break 
                self.video_label.configure(text="NO CAMERA FOUND")
                time.sleep(0.5)
                continue
            
            # --- YOLOv8 DETECTION CORE ---
            current_frame_fire = False
            max_conf = 0.0 
            
            if YOLO_MODEL is None:
                 threat = 0
                 cv2.putText(frame, "YOLO MODEL ERROR!", (10, 50), cv2.FONT_HERSHEY_DUPLEX, 1, (0, 0, 255), 2)
            else:
                results = YOLO_MODEL.predict(frame, imgsz=640, conf=0.25, verbose=False)

                for r in results:
                    for box in r.boxes:
                        cls = int(box.cls[0])
                        label = YOLO_MODEL.names[cls]
                        conf = float(box.conf[0])
                        
                        try:
                             x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().astype(int)
                        except:
                             x1, y1, x2, y2 = [int(x) for x in box.xyxy[0]]
                        
                        if label.lower() == "fire":
                            current_frame_fire = True
                            max_conf = max(max_conf, conf)

                            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 255), 3)

                            cv2.putText(frame, f"{label} {conf:.2f}", (x1, y1 - 10), 
                                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
                
                threat = int(max_conf * 100) 
            
            # --- DETECTION PERSISTENCE LOGIC ---
            if current_frame_fire:
                self.fire_hold_frames = self.FIRE_PERSISTENCE_LIMIT
                self.last_threat_level = threat 
            elif self.fire_hold_frames > 0:
                self.fire_hold_frames -= 1
            
            # FINAL DECISION: Is the alert status active?
            fire_detected = current_frame_fire or (self.fire_hold_frames > 0)
            
            # Threat level for display is the stored threat, or 0 if completely clear
            display_threat = self.last_threat_level if fire_detected else 0


            # --- UI UPDATE CORE ---
            if fire_detected:
                # ALARM CONTROL: Start alarm if not active
                if not ALARM_ACTIVE.is_set():
                    ALARM_ACTIVE.set()
                    threading.Thread(target=alert_sound, daemon=True).start()
                
                # UI Status Update
                self.status_text.configure(text="FIRE!", text_color="#FF0000")
                
                # Threat Bar and Label Updates
                self.threat_bar.set(display_threat / 100)
                self.threat_label.configure(text=f"{display_threat}%", text_color="#FF0000")
                
                # Log/Save image is rate-limited
                if not last_alert_time or (datetime.datetime.now() - last_alert_time).seconds > 45:
                    alert_count_today += 1
                    last_alert_time = datetime.datetime.now()
                    self.alert_today.configure(text=f"Alerts Today: {alert_count_today}")
                    self.log_list.insert(0, f"[{datetime.datetime.now().strftime('%H:%M:%S')}] FIRE DETECTED! (Conf: {display_threat}%)")
                    self.log_list.itemconfig(0, {"fg": "#FF0000"})
                    
                    cv2.imwrite(f"alerts/fire_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}.jpg", frame)
                    
            else:
                # ALARM CONTROL: Stop alarm if active
                if ALARM_ACTIVE.is_set():
                    ALARM_ACTIVE.clear()
                    
                self.status_text.configure(text="ALL CLEAR", text_color="#00FF00")
                
                # Threat Bar and Label Updates (set to 0)
                self.threat_bar.set(0)
                self.threat_label.configure(text="0%", text_color="#00FF00")


            # Graph update: use 100% when active, 0% when clear
            graph_threat = 100 if fire_detected else 0
            fire_history.append(graph_threat) 

            # 💡 MODIFIED: Reduced fontScale and thickness to prevent clipping
            cv2.putText(frame, datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"), 
                        (50, 100), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255,255,255), 2)

            # Display to CustomTkinter UI
            display = cv2.resize(frame, (self.video_width, self.video_height))
            rgb = cv2.cvtColor(display, cv2.COLOR_BGR2RGB)
            img = Image.fromarray(rgb)
            
            ctk_photo = ctk.CTkImage(light_image=img, size=(self.video_width, self.video_height))
            self.video_label.configure(image=ctk_photo, text="")
            self.video_label.image = ctk_photo

            # Web Streaming Update
            _, buf = cv2.imencode('.jpg', display)
            web_frames["main"] = base64.b64encode(buf).decode()

        # Cleanup when loop exits
        cap.release()
        print("Camera loop stopped and resources released.")


    def update_graph(self):
        if not self.stop_event.is_set():
            self.graph_canvas.delete("all")
            w = self.graph_canvas.winfo_width()
            h = 160
            if len(fire_history) > 5:
                points = [(i * w // 60, h - (val * h // 100) - 20) for i, val in enumerate(fire_history)]
                self.graph_canvas.create_line(points, fill="#FF0066", width=5, smooth=True)
                self.graph_canvas.create_polygon(points[0][0], h-20, *points, w-20, h-20, fill="#FF0066", stipple="gray50")
            self.after(500, self.update_graph)
        else:
            print("Graph loop stopped.")
            

    def start_web_server(self):
        from fastapi import FastAPI
        from fastapi.responses import HTMLResponse
        import uvicorn

        app = FastAPI()

        @app.get("/")
        async def root():
            status_val = 100 if fire_history and fire_history[-1] > 0 else 0
            status = "FIRE!" if status_val > 0 else "SAFE"
            color = "red" if status == "FIRE!" else "lime"
            img_data = web_frames.get("main", "")

            return HTMLResponse(f"""
            <html><body style="margin:0;background:#000;display:flex;justify-content:center;align-items:center;height:100vh;">
            <img src="data:image/jpeg;base64,{img_data}" style="max-width:95vw;max-height:95vh;border:8px solid {color};border-radius:25px;">
            <h1 style="position:absolute;top:30px;left:50%;transform:translateX(-50%);color:{color};font-size:6em;text-shadow:0 0 30px {color};">
                {status}
            </h1>
            </body></html>
            """)

        try:
            uvicorn.run(app, host="0.0.0.0", port=8000, log_level="error")
        except Exception:
            pass


if __name__ == "__main__":
    os.makedirs("alerts", exist_ok=True)
    app = FireWatchPRO()
    app.mainloop()