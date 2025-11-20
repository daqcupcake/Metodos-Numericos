import tkinter as tk 
from tkinter import ttk
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
import numpy as np
import time

# ------------------------------------------------------------
# PALETA DE COLORES
# ------------------------------------------------------------
BG_MAIN = "#e3f2fd"      # celeste claro
BG_FRAME = "#bbdefb"     # azul claro
BG_LABEL = "#90caf9"     # azul intermedio
FG_TEXT = "#0d47a1"      # azul oscuro

# ------------------------------------------------------------
# Ventana principal
# ------------------------------------------------------------
root = tk.Tk()
root.title("Métodos Numéricos — Sistemas No Lineales")
root.geometry("780x650")
root.configure(bg=BG_MAIN)

# ------------------------------------------------------------
# ESTILOS 
# ------------------------------------------------------------
style = ttk.Style()
style.theme_use("clam")

style.configure("LabelMain.TLabel", background=BG_MAIN, foreground=FG_TEXT)
style.configure("LabelFrame.TLabel", background=BG_FRAME, foreground=FG_TEXT)
style.configure("LabelStrong.TLabel", background=BG_LABEL, foreground="black")

style.configure("TFrame", background=BG_MAIN)
style.configure("TEntry", fieldbackground="white")
style.configure("TButton", background="#64b5f6", foreground="black")
style.map("TButton", background=[("active", "#42a5f5")])

# ------------------------------------------------------------
# Funciones 
# ------------------------------------------------------------

def F1(x, y):
    """Iteración para x"""
    return 0.5*np.cos(y) + 0.5

def G1(x, y):
    """Iteración para y"""
    return 0.25*np.sin(x) + 0.25

def F2(x, y, z):
    f1 = 3*x - np.cos(y*z) - 0.5
    f2 = x**2 - 81*(y + 0.1)**2 + np.sin(z) + 1.06
    f3 = np.exp(-x*y) + 20*z + (10*np.pi - 3)/3
    return np.array([f1, f2, f3], dtype=float)


def G2(x, y, z):
    x_new = (1/3)*np.cos(y*z) + 1/6
    y_new = (1/9)*np.sqrt(x**2 + np.sin(z) + 1.06) - 0.1
    z_new = -(1/20)*np.exp(-x*y) - (10*np.pi - 3)/60
    return x_new, y_new, z_new

def F3(w, x, y, z):
    f1 = w - (0.2*np.cos(x) + 0.1)
    f2 = x - 0.25*(w**2 + np.sin(y))
    f3 = y - (0.3*np.exp(-w*x) + 0.1*z)
    f4 = z - 0.2*(w + y**2)
    return np.array([f1, f2, f3, f4], dtype=float)


def G3(w, x, y, z):
    w_new = 0.2*np.cos(x) + 0.1
    x_new = 0.25*(w**2 + np.sin(y))
    y_new = 0.3*np.exp(-w*x) + 0.1*z
    z_new = 0.2*(w + y**2)
    return w_new, x_new, y_new, z_new


# -------------------------------------------------------
# Método de Punto Fijo
# -------------------------------------------------------
def punto_fijo_2d(x0, y0, tol, max_iter):
    """Método de punto fijo para el sistema F1, G1"""

    x, y = x0, y0
    tabla = []

    start = time.time()

    for i in range(1, max_iter+1):

        x_new = F1(x, y)
        y_new = G1(x, y)

        error = np.sqrt((x_new - x)**2 + (y_new - y)**2)

        # Calcular F1 y F2
        f1_val = x_new - 0.5*np.cos(y_new) - 0.5
        f2_val = y_new - 0.25*np.sin(x_new) - 0.25

        tabla.append([i, float(x_new), float(y_new), float(f1_val), float(f2_val), float(error)])

        if error < tol:
            end = time.time()
            df = pd.DataFrame(tabla,
                              columns=["Iteración", "x", "y", "F1", "F2", "Error"])
            
            return {
                "solucion": (float(x_new), float(y_new)),
                "iteraciones": i,
                "error_final": float(error),
                "tiempo": end - start,
                "tabla": df
            }

        x, y = x_new, y_new

    end = time.time()
    df = pd.DataFrame(tabla,
                      columns=["Iteración", "x", "y", "F1", "F2", "Error"])
    
    return {
        "solucion": (float(x), float(y)),
        "iteraciones": max_iter,
        "error_final": float(error),
        "tiempo": end - start,
        "tabla": df
    }


def punto_fijo_3d(x0, y0, z0, tol, max_iter):

    start = time.time()
    x, y, z = x0, y0, z0

    registros = []   # lista para guardar filas antes del dataframe

    for it in range(1, max_iter+1):

        x_new, y_new, z_new = G2(x, y, z)

        error = np.sqrt((x_new - x)**2 + (y_new - y)**2 + (z_new - z)**2)

        f1, f2, f3 = F2(x_new, y_new, z_new)

        # Guardar fila convirtiendo todo a float nativo
        registros.append([
            it,
            float(x_new),
            float(y_new),
            float(z_new),
            float(f1),
            float(f2),
            float(f3),
            float(error)
        ])

        if error < tol:
            break

        x, y, z = x_new, y_new, z_new

    end = time.time()

    # Crear DataFrame
    columnas = ["Iteración", "x", "y", "z", "F1", "F2", "F3", "Error"]
    tabla_df = pd.DataFrame(registros, columns=columnas)

    return {
        "solucion": (float(x_new), float(y_new), float(z_new)),
        "iteraciones": it,
        "error_final": float(error),
        "tiempo": end - start,
        "tabla": tabla_df
    }

def punto_fijo_4d(w0, x0, y0, z0, tol, max_iter):

    start = time.time()

    w, x, y, z = w0, x0, y0, z0
    registros = []

    for it in range(1, max_iter+1):

        w_new, x_new, y_new, z_new = G3(w, x, y, z)

        # Error euclidiano
        error = np.sqrt((w_new - w)**2 + (x_new - x)**2 + 
                        (y_new - y)**2 + (z_new - z)**2)

        f1, f2, f3, f4 = F3(w_new, x_new, y_new, z_new)

        # Guardar fila convertida a float
        registros.append([
            it,
            float(w_new), float(x_new), float(y_new), float(z_new),
            float(f1), float(f2), float(f3), float(f4),
            float(error)
        ])

        if error < tol:
            break

        w, x, y, z = w_new, x_new, y_new, z_new

    end = time.time()

    columnas = ["Iteración", "w", "x", "y", "z", "F1", "F2", "F3", "F4", "Error"]
    tabla_df = pd.DataFrame(registros, columns=columnas)

    return {
        "solucion": (float(w_new), float(x_new), float(y_new), float(z_new)),
        "iteraciones": it,
        "error_final": float(error),
        "tiempo": end - start,
        "tabla": tabla_df
    }

# ---------------------------------------------------
# Sistema F(x, y)
# ---------------------------------------------------
def FB1(x, y):
    return np.matrix([
        [x - 0.5*np.cos(y) - 0.5],
        [y - 0.25*np.sin(x) - 0.25]
    ], dtype=float)


def FB2(x, y, z):
    """Sistema de ecuaciones no lineales."""
    return np.matrix([
        [3*x - np.cos(y*z) - 1/2],
        [x**2 - 81*(y + 0.1)**2 + np.sin(z) + 1.06],
        [np.exp(-x*y) + 20*z + (10*np.pi - 3)/3]
    ], dtype=float)


def FB3(w, x, y, z):
    return np.matrix([
        [w - (0.2*np.cos(x) + 0.1)],
        [x - 0.25*(w**2 + np.sin(y))],
        [y - 0.3*np.exp(-w*x) - 0.1*z],
        [z - 0.2*(w + y**2)]
    ], dtype=float)


# ---------------------------------------------------
# Jacobiano inverso inicial
# ---------------------------------------------------
def Jinv1(x):
    x1, y1 = x

    J = np.matrix([
        [1,              0.5*np.sin(y1)],
        [-0.25*np.cos(x1),       1     ]
    ], dtype=float)

    return np.linalg.inv(J)


def Jinv2(x):
    x1, y1, z1 = x

    J = np.matrix([
        [3,                  z1*np.sin(y1*z1),      y1*np.sin(y1*z1)],
        [2*x1,              -162*(y1+0.1),          np.cos(z1)],
        [-y1*np.exp(-x1*y1), -x1*np.exp(-x1*y1),     20]
    ], dtype=float)

    return np.linalg.inv(J)


def Jinv3(W):
    w, x, y, z = W

    J = np.matrix([
        [1,                  0.2*np.sin(x),           0,             0],
        [-0.5*w,             1,                       -0.25*np.cos(y), 0],
        [0.3*x*np.exp(-w*x), 0.3*w*np.exp(-w*x),      1,             -0.1],
        [-0.2,               0,                       -0.4*y,         1]
    ], dtype=float)

    return np.linalg.inv(J)

# ---------------------------------------------------
# Método de Broyden 
# ---------------------------------------------------

def broyden_2d(FB1, x0, tol, maxiter):
    start = time.time()

    # Jacobiano inverso inicial
    A = Jinv1(x0)

    # Evaluación inicial
    v = FB1(x0[0], x0[1])

    # Paso inicial
    s = -A @ v
    X = np.array([[x0[0]], [x0[1]]]) + s

    k = 1  # Iteración inicial

    # Lista para tabla
    tabla = []

    # Primer error
    err = float(np.linalg.norm(s))

    # Agregar primera fila a tabla
    tabla.append([
        k,
        float(X[0,0]), float(X[1,0]),
        float(v[0]), float(v[1]),
        err
    ])

    # ---------------------------------------------------
    # Iteraciones
    # ---------------------------------------------------
    while k < maxiter and err > tol:

        w = v.copy()  # F previo
        v = FB1(float(X[0,0]), float(X[1,0]))  # Nuevo F

        y = v - w
        z = -A @ y

        p = (s.T @ A @ y).item()

        # Actualizar Jacobiano inverso (Broyden)
        A = A + (1/p) * (s + z) @ (s.T @ A)

        # Nuevo paso
        s = -A @ v
        X = X + s

        err = float(np.linalg.norm(s))
        k += 1

        # Registrar fila
        tabla.append([
            k,
            float(X[0,0]), float(X[1,0]),
            float(v[0]), float(v[1]),
            err
        ])

        if err < tol:
            break

    end = time.time()

    tabla_df = pd.DataFrame(
        tabla,
        columns=["Iteración", "x", "y", "F1", "F2", "Error"]
    )

    return {
        "solucion": (float(X[0,0]), float(X[1,0])),
        "iteraciones": k,
        "error_final": err,
        "tiempo": end - start,
        "tabla": tabla_df
    }

def broyden_3d(FB2, x0, tol, maxiter):
    """Implementación del método de Broyden para 3 variables."""

    start = time.time()

    # Jacobiano inverso inicial
    A = Jinv2(x0)

    # Evaluación inicial
    v = FB2(x0[0], x0[1], x0[2])

    # Paso inicial
    s = -A @ v
    X = np.array([[x0[0]], [x0[1]], [x0[2]]]) + s

    # Iteración inicial
    k = 1

    tabla = []

    # Primer error
    err = float(np.linalg.norm(s))

    # Guardar primera fila
    tabla.append([
        k,
        float(X[0,0]), float(X[1,0]), float(X[2,0]),
        float(v[0]), float(v[1]), float(v[2]),
        err
    ])

    # ----------------------------
    # Iteraciones
    # ----------------------------
    while k < maxiter and err > tol:

        w = v.copy()
        v = FB2(float(X[0,0]), float(X[1,0]), float(X[2,0]))

        y = v - w
        z = -A @ y

        p = (s.T @ A @ y).item()

        # Actualización de Broyden
        A = A + (1/p) * (s + z) @ (s.T @ A)

        s = -A @ v
        X = X + s

        err = float(np.linalg.norm(s))
        k += 1

        # Registrar datos
        tabla.append([
            k,
            float(X[0,0]), float(X[1,0]), float(X[2,0]),
            float(v[0]), float(v[1]), float(v[2]),
            err
        ])

        if err < tol:
            break

    end = time.time()

    # Convertir tabla a DataFrame
    tabla_df = pd.DataFrame(tabla, columns=[
        "Iteración", "x", "y", "z", "F1", "F2", "F3", "Error"
    ])

    return {
        "solucion": (float(X[0,0]), float(X[1,0]), float(X[2,0])),
        "iteraciones": k,
        "error_final": err,
        "tiempo": end - start,
        "tabla": tabla_df
    }

def broyden_4d(FB3, W0, tol, maxiter):
    start = time.time()

    # Jacobiano inverso inicial
    A = Jinv3(W0)
    
    # Evaluación inicial
    v = FB3(W0[0], W0[1], W0[2], W0[3])

    # Paso inicial
    s = -A @ v
    W = np.array([[W0[0]], [W0[1]], [W0[2]], [W0[3]]]) + s

    k = 1  # Contador

    tabla = []

    # Primer error
    err = float(np.linalg.norm(s))

    # Registrar primera iteración
    tabla.append([
        k,
        float(W[0]), float(W[1]), float(W[2]), float(W[3]),
        float(v[0]), float(v[1]), float(v[2]), float(v[3]),
        err
    ])

    # ---------------------------------------------------
    # Iteraciones
    # ---------------------------------------------------
    while k < maxiter and err > tol:

        w_prev = v.copy()  # F anterior
        v = FB3(float(W[0]), float(W[1]), float(W[2]), float(W[3]))  # nuevo F

        y = v - w_prev
        z = -A @ y

        p = (s.T @ A @ y).item()

        # Actualización de Broyden
        A = A + (1/p) * (s + z) @ (s.T @ A)

        # Siguiente paso
        s = -A @ v
        W = W + s

        err = float(np.linalg.norm(s))
        k += 1

        tabla.append([
            k,
            float(W[0]), float(W[1]), float(W[2]), float(W[3]),
            float(v[0]), float(v[1]), float(v[2]), float(v[3]),
            err
        ])

        if err < tol:
            break

    end = time.time()

    tabla_df = pd.DataFrame(tabla, columns=[
        "Iteración", "w", "x", "y", "z",
        "F1", "F2", "F3", "F4",
        "Error"
    ])

    return {
        "solucion": (float(W[0]), float(W[1]), float(W[2]), float(W[3])),
        "iteraciones": k,
        "error_final": err,
        "tiempo": end - start,
        "tabla": tabla_df
    }
#def A(x, y, tol, it): return {"solucion": (1,2), "iteraciones":4, "error_final":0.01, "tiempo":0.02}
#def B(x, y, z, tol, it): return {"solucion": (1,2,3), "iteraciones":6, "error_final":0.001, "tiempo":0.03}
#def C(x, y, z, w, tol, it): return {"solucion": (1,2,3,4), "iteraciones":5, "error_final":0.002, "tiempo":0.05}
#def D(x, y, tol, it): return {"solucion": (5,6), "iteraciones":3, "error_final":0.02, "tiempo":0.01}
#def E(x, y, z, tol, it): return {"solucion": (7,8,9), "iteraciones":8, "error_final":0.0008, "tiempo":0.06}
#def G(x, y, z, w, tol, it): return {"solucion": (4,3,2,1), "iteraciones":10, "error_final":0.005, "tiempo":0.07}

# ------------------------------------------------------------
# Scroll principal
# ------------------------------------------------------------
main_frame = tk.Frame(root, bg=BG_MAIN)
main_frame.pack(fill="both", expand=True)

canvas = tk.Canvas(main_frame, bg=BG_MAIN, highlightthickness=0)
canvas.pack(side="left", fill="both", expand=True)

scrollbar = ttk.Scrollbar(main_frame, orient="vertical", command=canvas.yview)
scrollbar.pack(side="right", fill="y")
canvas.configure(yscrollcommand=scrollbar.set)

def _on_mousewheel(event):
    canvas.yview_scroll(int(-1 * (event.delta / 120)), "units")

canvas.bind_all("<MouseWheel>", _on_mousewheel)

content = tk.Frame(canvas, bg=BG_MAIN)
canvas.create_window((0, 0), window=content, anchor="nw")

def update_scroll(event):
    canvas.configure(scrollregion=canvas.bbox("all"))

content.bind("<Configure>", update_scroll)

# ------------------------------------------------------------
# Textos sistemas
# ------------------------------------------------------------
sistema1_text = (
    "Sistema 1:\n"
    "x - 0.5 cos(y) - 0.5 = 0\n"
    "y - 0.25 sen(x) - 0.25 = 0"
)

sistema2_text = (
    "Sistema 2:\n"
    "3x - cos(yz) - 1/2 = 0\n"
    "x² - 81(y+0.1)² + sin(z) + 1.06 = 0\n"
    "e^{-xy} + 20z + (10π - 3)/3 = 0"
)

sistema3_text = (
    "Sistema 3:\n"
    "w - (0.2 cos(x) + 0.1) = 0\n"
    "x - 0.25(w² + sin(y)) = 0\n"
    "y - 0.3 e^{-wx} - 0.1 z = 0\n"
    "z - 0.2(w + y²) = 0"
)

sistemas_texto = {
    "Sistema 1": sistema1_text,
    "Sistema 2": sistema2_text,
    "Sistema 3": sistema3_text
}

# ------------------------------------------------------------
# Selector sistema
# ------------------------------------------------------------
sistema_frame = tk.Frame(content, bg=BG_FRAME)
sistema_frame.pack(anchor="w", pady=5, padx=20, fill="x")

ttk.Label(sistema_frame, text="Seleccione sistema:", font=("Arial", 11, "bold"),
          style="LabelFrame.TLabel").grid(row=0, column=0, padx=5)

combo_sistema = ttk.Combobox(sistema_frame, values=["Sistema 1", "Sistema 2", "Sistema 3"], state="readonly")
combo_sistema.current(0)
combo_sistema.grid(row=0, column=1, padx=5)

label_sistema = ttk.Label(content, text=sistema1_text, justify="left",
                          font=("Arial", 10), style="LabelMain.TLabel")
label_sistema.pack(anchor="w", pady=5, padx=20)

# ------------------------------------------------------------
# Inputs iniciales
# ------------------------------------------------------------
inputs_frame = tk.Frame(content, bg=BG_FRAME)
inputs_frame.pack(anchor="w", pady=10, padx=20)

label_x = ttk.Label(inputs_frame, text="x inicial:", style="LabelFrame.TLabel")
entry_x = ttk.Entry(inputs_frame, width=10)
entry_x.insert(0, "0")

label_z = ttk.Label(inputs_frame, text="z inicial:", style="LabelFrame.TLabel")
entry_z = ttk.Entry(inputs_frame, width=10)
entry_z.insert(0, "0")

label_y = ttk.Label(inputs_frame, text="y inicial:", style="LabelFrame.TLabel")
entry_y = ttk.Entry(inputs_frame, width=10)
entry_y.insert(0, "0")

label_w = ttk.Label(inputs_frame, text="w inicial:", style="LabelFrame.TLabel")
entry_w = ttk.Entry(inputs_frame, width=10)
entry_w.insert(0, "0")

label_x.grid(row=0, column=0, padx=5)
entry_x.grid(row=0, column=1, padx=5)

label_z.grid(row=0, column=2, padx=15)
entry_z.grid(row=0, column=3, padx=5)

label_y.grid(row=1, column=0, padx=5, pady=3)
entry_y.grid(row=1, column=1, padx=5)

label_w.grid(row=1, column=2, padx=15)
entry_w.grid(row=1, column=3, padx=5)

label_z.grid_remove()
entry_z.grid_remove()
label_w.grid_remove()
entry_w.grid_remove()

# ------------------------------------------------------------
# Campos extra
# ------------------------------------------------------------
extra_inputs = tk.Frame(content, bg=BG_FRAME)
extra_inputs.pack(anchor="w", pady=10, padx=20)

ttk.Label(extra_inputs, text="Cota de error:", style="LabelFrame.TLabel").grid(row=0, column=0, padx=5)
entry_tol = ttk.Entry(extra_inputs, width=10)
entry_tol.insert(0, "1e-6")
entry_tol.grid(row=0, column=1, padx=5)

ttk.Label(extra_inputs, text="Iteraciones máx:", style="LabelFrame.TLabel").grid(row=0, column=2, padx=5)
entry_iter = ttk.Entry(extra_inputs, width=10)
entry_iter.insert(0, "100")
entry_iter.grid(row=0, column=3, padx=5)

# ------------------------------------------------------------
# Mostrar y ocultar
# ------------------------------------------------------------
def actualizar_campos(event):
    s = combo_sistema.get()
    label_sistema.config(text=sistemas_texto[s])

    label_z.grid_remove()
    entry_z.grid_remove()
    label_w.grid_remove()
    entry_w.grid_remove()

    if s == "Sistema 2":
        label_z.grid()
        entry_z.grid()

    if s == "Sistema 3":
        label_z.grid()
        entry_z.grid()
        label_w.grid()
        entry_w.grid()

combo_sistema.bind("<<ComboboxSelected>>", actualizar_campos)

# ------------------------------------------------------------
# Selector método
# ------------------------------------------------------------
metodo_frame = tk.Frame(content, bg=BG_FRAME)
metodo_frame.pack(anchor="w", pady=10, padx=20)

ttk.Label(metodo_frame, text="Seleccione método:", font=("Arial", 11, "bold"),
          style="LabelFrame.TLabel").grid(row=0, column=0, padx=5)

combo_metodo = ttk.Combobox(metodo_frame, values=["Metodo Punto Fijo", "Metodo Broyden"], state="readonly")
combo_metodo.current(0)
combo_metodo.grid(row=0, column=1, padx=5)

# ------------------------------------------------------------
# Botón calcular
# ------------------------------------------------------------
btn = ttk.Button(content, text="Calcular")
btn.pack(anchor="w", pady=10, padx=20)

# ------------------------------------------------------------
# Resultados
# ------------------------------------------------------------
resultado_frame = tk.Frame(content, bg=BG_FRAME)
resultado_frame.pack(anchor="w", pady=15, padx=20, fill="x")

labels = [
    ("Solución:", "sol"),
    ("Iteraciones:", "it"),
    ("Error final:", "err"),
    ("Tiempo:", "time")
]

label_vars = {}

for i, (texto, key) in enumerate(labels):
    lbl = ttk.Label(resultado_frame, text=texto, style="LabelFrame.TLabel")
    lbl.grid(row=i, column=0, sticky="w")
    dato = ttk.Label(resultado_frame, text="---", style="LabelFrame.TLabel")
    dato.grid(row=i, column=1, sticky="w")
    label_vars[key] = dato

# ------------------------------------------------------------
# Tabla
# ------------------------------------------------------------
tabla_frame = tk.Frame(content, bg=BG_FRAME, width=650, height=250)
tabla_frame.pack_propagate(False)
tabla_frame.pack(pady=10, padx=20)

tree_scroll_y = ttk.Scrollbar(tabla_frame, orient="vertical")
tree_scroll_x = ttk.Scrollbar(tabla_frame, orient="horizontal")

tree = ttk.Treeview(
    tabla_frame,
    yscrollcommand=tree_scroll_y.set,
    xscrollcommand=tree_scroll_x.set
)

tree_scroll_y.config(command=tree.yview)
tree_scroll_x.config(command=tree.xview)

tree_scroll_y.pack(side="right", fill="y")
tree_scroll_x.pack(side="bottom", fill="x")
tree.pack(fill="both", expand=True)

def mostrar_tabla(df):
    tree.delete(*tree.get_children())
    tree["columns"] = list(df.columns)
    tree["show"] = "headings"

    for col in df.columns:
        tree.heading(col, text=col)
        tree.column(col, width=120)

    for _, row in df.iterrows():
        tree.insert("", "end", values=list(row))

# ------------------------------------------------------------
# Gráficos
# ------------------------------------------------------------
graficos_frame = tk.Frame(content, bg=BG_MAIN, width=650, height=450)
graficos_frame.pack_propagate(False)
graficos_frame.pack(pady=20, padx=20)

canvas_graf = None

def mostrar_graficos(df):
    global canvas_graf

    # Eliminar gráfico anterior si existe
    if canvas_graf:
        canvas_graf.get_tk_widget().destroy()

    # Ajuste de DPI para controlar tamaño del texto
    plt.rcParams['figure.dpi'] = 80  # tamaño equilibrado

    # Crear figura más compacta
    fig, axs = plt.subplots(2, 1, figsize=(5, 6))
    fig.subplots_adjust(hspace=0.45)

    # ---------- GRÁFICO 1: ERROR ----------
    axs[0].plot(df["Iteración"], df["Error"])
    axs[0].set_title("Error vs Iteraciones", fontsize=12)
    axs[0].set_yscale("log")
    axs[0].set_xlabel("Iteración", fontsize=10)
    axs[0].set_ylabel("Error", fontsize=10)
    axs[0].tick_params(axis='both', labelsize=9)

    # ---------- DETERMINAR VARIABLES A GRAFICAR ----------
    if "x" in df.columns and "y" in df.columns and "z" not in df.columns:
        columnas_validas = ["x", "y"]

    elif "x" in df.columns and "y" in df.columns and "z" in df.columns and "w" not in df.columns:
        columnas_validas = ["x", "y", "z"]

    elif all(v in df.columns for v in ["w", "x", "y", "z"]):
        columnas_validas = ["w", "x", "y", "z"]
    else:
        columnas_validas = []

    # ---------- GRÁFICO 2: CONVERGENCIA ----------
    for col in columnas_validas:
        axs[1].plot(df["Iteración"], df[col], label=col)

    axs[1].set_title("Convergencia de Variables", fontsize=12)
    axs[1].set_xlabel("Iteración", fontsize=10)
    axs[1].set_ylabel("Valor", fontsize=10)
    axs[1].legend(fontsize=9)
    axs[1].tick_params(axis='both', labelsize=9)

    # ---------- MOSTRAR EN TKINTER ----------
    canvas_graf = FigureCanvasTkAgg(fig, master=graficos_frame)
    widget = canvas_graf.get_tk_widget()

    # Fijar tamaño del área para evitar deformaciones
    widget.config(width=550, height=420)

    # Evitar expansión automática que distorsiona texto
    widget.pack_propagate(False)
    widget.pack(anchor="center", pady=10)

    canvas_graf.draw()



# ------------------------------------------------------------
# Acción botón
# ------------------------------------------------------------
def ejecutar():
    
    label_vars["sol"].config(text="")
    label_vars["it"].config(text="")
    label_vars["err"].config(text="")
    label_vars["time"].config(text="")
    
    
    
    sistema = combo_sistema.get()
    metodo = combo_metodo.get()
    resultado={}

    df = pd.DataFrame({
        "iter": [1, 2, 3, 4],
        "x": [0.1, 0.18, 0.25, 0.28],
        "y": [0.2, 0.22, 0.24, 0.25],
        "error": [0.1, 0.02, 0.01, 0.003]
    })

    x = float(entry_x.get())
    y = float(entry_y.get())
    tol = float(entry_tol.get())
    it = int(entry_iter.get())

    if sistema == "Sistema 1":
        if metodo == "Metodo Punto Fijo":
            
            resultado = punto_fijo_2d(x, y, tol, it)   
        else :
            resultado = broyden_2d(FB1,[x, y], tol, it)
            
    elif sistema == "Sistema 2":
        z = float(entry_z.get())
        resultado = punto_fijo_3d(x, y, z, tol, it) if metodo == "Metodo Punto Fijo" else broyden_3d(FB2,[x, y, z], tol, it)

    elif sistema == "Sistema 3":
        z = float(entry_z.get())
        w = float(entry_w.get())
        resultado = punto_fijo_4d(w, x, y, z, tol, it) if metodo == "Metodo Punto Fijo" else broyden_4d(FB3,[w,x, y, z], tol, it)
        
    label_vars["sol"].config(text=str(resultado["solucion"]))
    label_vars["it"].config(text=str(resultado["iteraciones"]))
    label_vars["err"].config(text=str(resultado["error_final"]))
    label_vars["time"].config(text=f"{resultado['tiempo']:.4f} s")
    
    
    df=resultado["tabla"]
    mostrar_tabla(df)
    mostrar_graficos(df)

btn.config(command=ejecutar)

root.mainloop()
