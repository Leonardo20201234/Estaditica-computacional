import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
import json
from pathlib import Path
import time
from typing import Tuple, Dict, List, Optional
from numba import njit

RADIO_CORTE   = 2.5
RADIO_CORTE2  = RADIO_CORTE ** 2
INV_RC6 = 1.0 / RADIO_CORTE**6
INV_RC12 = INV_RC6 ** 2
V_RC = 4.0 * (INV_RC12 - INV_RC6)
COEF_E_COLA = (8.0 * np.pi / 3.0) * (INV_RC6 / 3.0 - INV_RC12 / 9.0)

def inicializar_red_fcc(N: int, densidad: float) -> Tuple[np.ndarray, float]:
    n_celdas = int(np.ceil((N / 4) ** (1.0 / 3.0)))
    N_actual = 4 * n_celdas ** 3
    L = (N_actual / densidad) ** (1.0 / 3.0)
    a = L / n_celdas

    indices = np.arange(n_celdas)
    ix, iy, iz = np.meshgrid(indices, indices, indices, indexing='ij')
    origenes = np.stack([ix, iy, iz], axis=-1).reshape(-1, 3) * a

    base = np.array([
        [0.0, 0.0, 0.0],
        [0.5, 0.5, 0.0],
        [0.5, 0.0, 0.5],
        [0.0, 0.5, 0.5],
    ]) * a

    posiciones = (origenes[:, np.newaxis, :] + base[np.newaxis, :, :]).reshape(-1, 3)
    return posiciones[:N_actual], L

def inicializar_aleatorio(N: int, densidad: float, semilla: int = 42) -> Tuple[np.ndarray, float]:
    np.random.seed(semilla)
    L = (N / densidad) ** (1.0 / 3.0)
    posiciones = np.random.uniform(0.0, L, size=(N, 3))
    return posiciones, L

@njit
def energia_particula_i(i: int, posiciones: np.ndarray, L: float, N: int) -> float:
    E_i = 0.0
    pos_i = posiciones[i]
    
    for j in range(N):
        if i == j:
            continue
            
        dx = posiciones[j, 0] - pos_i[0]
        dy = posiciones[j, 1] - pos_i[1]
        dz = posiciones[j, 2] - pos_i[2]
        
        dx -= L * round(dx / L)
        dy -= L * round(dy / L)
        dz -= L * round(dz / L)
        
        r2 = dx*dx + dy*dy + dz*dz
        
        if r2 < RADIO_CORTE2:
            inv_r2 = 1.0 / r2
            inv_r6 = inv_r2 * inv_r2 * inv_r2
            E_i += 4.0 * (inv_r6 * inv_r6 - inv_r6) - V_RC
            
    return E_i

@njit
def energia_total(posiciones: np.ndarray, L: float, N: int) -> float:
    E = 0.0
    for i in range(N - 1):
        pos_i = posiciones[i]
        for j in range(i + 1, N):
            dx = posiciones[j, 0] - pos_i[0]
            dy = posiciones[j, 1] - pos_i[1]
            dz = posiciones[j, 2] - pos_i[2]
            
            dx -= L * round(dx / L)
            dy -= L * round(dy / L)
            dz -= L * round(dz / L)
            
            r2 = dx*dx + dy*dy + dz*dz
            
            if r2 < RADIO_CORTE2:
                inv_r2 = 1.0 / r2
                inv_r6 = inv_r2 * inv_r2 * inv_r2
                E += 4.0 * (inv_r6 * inv_r6 - inv_r6) - V_RC
    return E

def corregir_energia_cola(N: int, densidad: float) -> float:
    return N * densidad * COEF_E_COLA

@njit
def paso_mc(
    posiciones: np.ndarray,
    L: float,
    N: int,
    T: float,
    delta: float,
    E_actual: float,
) -> Tuple[np.ndarray, float, int]:
    beta = 1.0 / T
    n_aceptados = 0
    
    indices = np.random.randint(0, N, N)
    desplazamientos = (np.random.random((N, 3)) - 0.5) * (2.0 * delta)
    prob_aleatorias = np.random.random(N)

    for paso in range(N):
        i = indices[paso]
        e_vieja = energia_particula_i(i, posiciones, L, N)
        
        old_x = posiciones[i, 0]
        old_y = posiciones[i, 1]
        old_z = posiciones[i, 2]
        
        posiciones[i, 0] = (old_x + desplazamientos[paso, 0]) % L
        posiciones[i, 1] = (old_y + desplazamientos[paso, 1]) % L
        posiciones[i, 2] = (old_z + desplazamientos[paso, 2]) % L
        
        e_nueva = energia_particula_i(i, posiciones, L, N)
        
        dE = e_nueva - e_vieja
        if dE < 0.0 or prob_aleatorias[paso] < np.exp(-beta * dE):
            E_actual += dE
            n_aceptados += 1
        else:
            posiciones[i, 0] = old_x
            posiciones[i, 1] = old_y
            posiciones[i, 2] = old_z
    
    return posiciones, E_actual, n_aceptados

def ajustar_delta(delta: float, tasa_aceptacion: float,
                 objetivo: float = 0.3, factor: float = 1.05) -> float:
    if tasa_aceptacion > objetivo:
        delta *= factor
    else:
        delta /= factor
    return delta

@njit
def calcular_rdf(posiciones: np.ndarray, L: float, N: int, n_bins: int = 100) -> Tuple[np.ndarray, np.ndarray]:
    r_max = L / 2.0
    dr = r_max / n_bins
    histograma = np.zeros(n_bins)

    for i in range(N - 1):
        pos_i = posiciones[i]
        for j in range(i + 1, N):
            dx = posiciones[j, 0] - pos_i[0]
            dy = posiciones[j, 1] - pos_i[1]
            dz = posiciones[j, 2] - pos_i[2]
            
            dx -= L * round(dx / L)
            dy -= L * round(dy / L)
            dz -= L * round(dz / L)
            
            r = np.sqrt(dx*dx + dy*dy + dz*dz)
            
            if r < r_max:
                bin_idx = int(r / dr)
                if bin_idx < n_bins:
                    histograma[bin_idx] += 2

    r_centros = np.zeros(n_bins)
    g_r = np.zeros(n_bins)
    densidad = N / (L**3)
    
    for i in range(n_bins):
        r_centros[i] = (i + 0.5) * dr
        vol_capa = 4.0 * np.pi * (r_centros[i]**2) * dr
        g_r[i] = histograma[i] / (N * densidad * vol_capa)
        
    return r_centros, g_r

def promedio_bloques(datos: np.ndarray, n_bloques: int = 10) -> Tuple[float, float]:
    n = len(datos)
    tam_bloque = n // n_bloques
    if tam_bloque == 0:
        return np.mean(datos), np.std(datos) / np.sqrt(n)

    medias_bloques = [np.mean(datos[i*tam_bloque:(i+1)*tam_bloque]) for i in range(n_bloques)]
    return np.mean(medias_bloques), np.std(medias_bloques) / np.sqrt(n_bloques)

def calcular_termodinamica(energias: np.ndarray, T: float, N: int) -> Dict[str, float]:
    e_por_p = energias / N
    E_media, E_err = promedio_bloques(e_por_p)
    E2_media, _ = promedio_bloques(e_por_p ** 2)
    Cv_fluct = (E2_media - E_media**2) / T**2 * N
    return {
        "E_media": E_media, "E_err": E_err,
        "Cv": Cv_fluct / N, "Cv_total": Cv_fluct / N + 1.5,
        "T": T, "N": N,
    }

def identificar_fase(E_por_p: float, Cv: float, rdf_pico: Optional[float], T: float, densidad: float) -> str:
    if densidad > 0.85 and T < 0.8: return "sólido"
    if densidad > 0.6 and T < 1.5: return "líquido"
    if densidad < 0.3 or (E_por_p > -1.0 and T > 1.5): return "gas"
    return "coexistencia"

def ejecutar_simulacion(
    N: int, T: float, densidad: float, n_equil: int, n_prod: int,
    delta_init: float = 0.15, muestreo_cada: int = 1,
    calcular_gr: bool = True, verbose: bool = True, semilla: int = 42,
) -> Dict:
    np.random.seed(semilla)
    posiciones, L = inicializar_red_fcc(N, densidad)
    N = len(posiciones)

    if verbose:
        print(f"\nLJ-MC | N={N} T={T:.2f} ρ={densidad:.3f} L={L:.2f}")

    E = energia_total(posiciones, L, N)
    delta = delta_init
    energias_equil = []

    for paso in range(n_equil):
        posiciones, E, n_acc = paso_mc(posiciones, L, N, T, delta, E)
        if paso % 50 == 0 and paso > 0:
            delta = ajustar_delta(delta, n_acc / N)
        if paso % 100 == 0:
            energias_equil.append(E / N)

    energias_prod = []
    tasas_acc = []
    for paso in range(n_prod):
        posiciones, E, n_acc = paso_mc(posiciones, L, N, T, delta, E)
        tasas_acc.append(n_acc / N)
        if paso % muestreo_cada == 0:
            energias_prod.append(E / N)

    energias_prod = np.array(energias_prod)
    termo = calcular_termodinamica(energias_prod * N, T, N)
    e_cola = corregir_energia_cola(N, densidad) / N
    termo["E_cola"] = e_cola
    termo["E_corregida"] = termo["E_media"] + e_cola

    r_vals, g_r = None, None
    if calcular_gr:
        r_vals, g_r = calcular_rdf(posiciones, L, N)

    rdf_pico = float(np.max(g_r)) if g_r is not None else None
    termo["fase"] = identificar_fase(termo["E_corregida"], termo["Cv"], rdf_pico, T, densidad)

    if verbose:
        print(f"  ⟨E⟩/N (corr.) = {termo['E_corregida']:.4f} | Fase: {termo['fase'].upper()}")

    return {
        "posiciones": posiciones, "L": L, "N": N, "T": T, "densidad": densidad,
        "energias_equil": np.array(energias_equil),
        "energias_prod": energias_prod,
        "termo": termo, "r_vals": r_vals, "g_r": g_r,
        "delta_final": delta, "tasa_aceptacion": float(np.mean(tasas_acc)),
    }

def barrido_diagrama_fases(N=1000, temperaturas=None, densidades=None, n_equil=1000, n_prod=1000) -> List[Dict]:
    if temperaturas is None: temperaturas = [0.5, 0.7, 0.9, 1.0, 1.2, 1.5, 2.0, 3.0]
    if densidades is None: densidades = [0.1, 0.2, 0.3, 0.5, 0.7, 0.85, 0.9]
    resultados = []
    total = len(temperaturas) * len(densidades)
    print(f"\nBarrido diagrama de fases ({total} puntos, N={N})...")
    for contador, (T, densidad) in enumerate([(t, r) for t in temperaturas for r in densidades], 1):
        t0 = time.time()
        res = ejecutar_simulacion(N, T, densidad, n_equil, n_prod, calcular_gr=False, verbose=False)
        print(f"  [{contador:3d}/{total}] T={T:.2f} ρ={densidad:.2f} -> {res['termo']['fase']} ({time.time()-t0:.1f}s)")
        resultados.append({"T": T, "densidad": densidad, "E": res["termo"]["E_corregida"], "Cv": res["termo"]["Cv"], "fase": res["termo"]["fase"]})
    return resultados

def graficar_resultados(res_sim: Dict, ruta_guardado: str = "outputs/"):
    T, densidad, N = res_sim["T"], res_sim["densidad"], res_sim["N"]
    fig = plt.figure(figsize=(16, 10))
    fig.suptitle(f"Simulación LJ-MC | N={N}, T={T:.2f}, ρ={densidad:.3f}, Fase: {res_sim['termo']['fase'].upper()}", fontsize=13, fontweight='bold')
    gs = GridSpec(2, 3, figure=fig, hspace=0.35, wspace=0.35)

    ax1 = fig.add_subplot(gs[0, :2])
    ax1.plot(res_sim["energias_prod"], color='#2980b9', alpha=0.7, label='Producción')
    ax1.set_title("Convergencia de la Energía")
    ax1.set_xlabel("Muestras"), ax1.set_ylabel("E/N")
    ax1.grid(True, alpha=0.3)

    ax2 = fig.add_subplot(gs[0, 2])
    ax2.hist(res_sim["energias_prod"], bins=30, color='#8e44ad', alpha=0.8)
    ax2.set_title("Distribución de Energías")

    ax3 = fig.add_subplot(gs[1, :2])
    if res_sim["r_vals"] is not None:
        ax3.plot(res_sim["r_vals"], res_sim["g_r"], color='#e67e22')
        ax3.axhline(1.0, color='gray', linestyle='--')
        ax3.set_title("Función de Distribución Radial g(r)")
        ax3.set_xlim(0, res_sim["L"]/2)

    ax4 = fig.add_subplot(gs[1, 2])
    pos = res_sim["posiciones"]
    ax4.scatter(pos[:, 0], pos[:, 1], c=pos[:, 2], cmap='viridis', s=20)
    ax4.set_title("Configuración Final (x-y)")
    ax4.set_aspect('equal')

    dir_salida = Path(ruta_guardado)
    dir_salida.mkdir(parents=True, exist_ok=True)
    plt.savefig(dir_salida / f"sim_T{T:.2f}_rho{densidad:.3f}.png", dpi=120)
    plt.close()

def main():
    SALIDA = Path("outputs")
    SALIDA.mkdir(parents=True, exist_ok=True)
    print(">>> Simulaciones representativas (N=1000)...")
    for T, densidad, etiqueta in [(2.0, 0.1, "Gas"), (1.0, 0.7, "Líquido"), (0.6, 0.9, "Sólido")]:
        res = ejecutar_simulacion(1000, T, densidad, 1000, 1000)
        graficar_resultados(res, SALIDA)

    print("\n>>> Diagrama de fases (N=1000)...")
    barrido_diagrama_fases(N=1000)
    
    print(f"\nSimulación completada. Resultados en: {SALIDA}")

if __name__ == "__main__":
    main()
