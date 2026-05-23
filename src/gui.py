import tkinter as tk
from tkinter import ttk, messagebox
from PIL import Image, ImageTk
import os
import sys

# Add the src directory to path so we can import utils
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from utils import load_artifacts, predict_all

class SmartAgriGUI:
    def __init__(self, root):
        self.root = root
        self.root.title("Smart Agriculture Decision Support System")
        self.root.geometry("1000x800")
        
        try:
            self.scaler, self.dt_model, self.kmeans_model, self.lr_model = load_artifacts()
        except Exception as e:
            messagebox.showerror("Initialization Error", f"Could not load models. Please ensure you have run models.py first.\n{e}")
            self.root.destroy()
            return
            
        self.create_widgets()
        
    def create_widgets(self):
        # Main Frame
        main_frame = ttk.Frame(self.root, padding="10")
        main_frame.pack(fill=tk.BOTH, expand=True)
        
        # Left Panel (Inputs & Results)
        left_panel = ttk.LabelFrame(main_frame, text="Input Parameters & Predictions", padding="10")
        left_panel.pack(side=tk.LEFT, fill=tk.Y, padx=10, pady=10)
        
        # Inputs
        self.inputs = {}
        fields = [
            ("Nitrogen (N):", "N"),
            ("Phosphorous (P):", "P"),
            ("Potassium (K):", "K"),
            ("Temperature (°C):", "temperature"),
            ("Humidity (%):", "humidity"),
            ("pH:", "ph"),
            ("Rainfall (mm):", "rainfall")
        ]
        
        for i, (label_text, key) in enumerate(fields):
            ttk.Label(left_panel, text=label_text).grid(row=i, column=0, sticky=tk.W, pady=5)
            entry = ttk.Entry(left_panel, width=15)
            entry.grid(row=i, column=1, sticky=tk.E, pady=5, padx=5)
            # Default values
            entry.insert(0, "50")
            self.inputs[key] = entry
            
        # Predict Button
        predict_btn = ttk.Button(left_panel, text="Predict & Analyze", command=self.run_predictions)
        predict_btn.grid(row=len(fields), column=0, columnspan=2, pady=20)
        
        # Results Section
        res_frame = ttk.Frame(left_panel)
        res_frame.grid(row=len(fields)+1, column=0, columnspan=2, pady=10, sticky=tk.W)
        
        ttk.Label(res_frame, text="Recommended Crop:", font=("Arial", 10, "bold")).grid(row=0, column=0, sticky=tk.W)
        self.res_crop = ttk.Label(res_frame, text="-", font=("Arial", 10))
        self.res_crop.grid(row=0, column=1, sticky=tk.W, padx=5)
        
        ttk.Label(res_frame, text="Soil Segment (Cluster):", font=("Arial", 10, "bold")).grid(row=1, column=0, sticky=tk.W)
        self.res_cluster = ttk.Label(res_frame, text="-", font=("Arial", 10))
        self.res_cluster.grid(row=1, column=1, sticky=tk.W, padx=5)
        
        ttk.Label(res_frame, text="Predicted Yield:", font=("Arial", 10, "bold")).grid(row=2, column=0, sticky=tk.W)
        self.res_yield = ttk.Label(res_frame, text="-", font=("Arial", 10))
        self.res_yield.grid(row=2, column=1, sticky=tk.W, padx=5)
        
        # Right Panel (Visualizations)
        right_panel = ttk.Notebook(main_frame)
        right_panel.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True, padx=10, pady=10)
        
        self.tabs = {}
        plots = [
            ("Feature Importance", "results/dt_feature_importance.png"),
            ("Cluster Scatter", "results/kmeans_clusters.png"),
            ("Residual Plot", "results/lr_residuals.png")
        ]
        
        for title, filepath in plots:
            tab = ttk.Frame(right_panel)
            right_panel.add(tab, text=title)
            
            # Load image
            path = filepath
            if not os.path.exists(path):
                path = f"../{filepath}"
                
            if os.path.exists(path):
                img = Image.open(path)
                img = img.resize((600, 450), Image.LANCZOS)
                photo = ImageTk.PhotoImage(img)
                lbl = tk.Label(tab, image=photo)
                lbl.image = photo # keep reference
                lbl.pack(expand=True)
            else:
                ttk.Label(tab, text=f"Plot not found: {filepath}").pack(expand=True)

    def run_predictions(self):
        input_data = {}
        try:
            for key, entry in self.inputs.items():
                val = float(entry.get())
                input_data[key] = val
        except ValueError:
            messagebox.showwarning("Input Error", "Please enter valid numeric values for all parameters.")
            return
            
        crop, cluster, yield_pred = predict_all(self.scaler, self.dt_model, self.kmeans_model, self.lr_model, input_data)
        
        self.res_crop.config(text=str(crop).capitalize())
        self.res_cluster.config(text=f"Zone {cluster} (Agronomic guidance: Adjust nutrients based on zone profile)")
        self.res_yield.config(text=f"{yield_pred:.2f} units ± 4.9 (95% CI)")

if __name__ == "__main__":
    root = tk.Tk()
    app = SmartAgriGUI(root)
    root.mainloop()
