import streamlit as st
import networkx as nx
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import pandas as pd

st.set_page_config(page_title="Calculadora de Redes: CPM & Ford-Fulkerson", layout="wide")

# ─────────────────────────────────────────────
# UTILIDADES CPM
# ─────────────────────────────────────────────

def calcular_cpm(G, actividades, START='__START__', END='__END__'):
    topo = list(nx.topological_sort(G))
    ES = {n: 0 for n in G.nodes}
    EF = {}
    for node in topo:
        dur = actividades[node]['dur'] if node in actividades else 0
        EF[node] = ES[node] + dur
        for succ in G.successors(node):
            if EF[node] > ES[succ]:
                ES[succ] = EF[node]

    duracion_total = ES[END]

    LF = {n: duracion_total for n in G.nodes}
    LS = {}
    for node in reversed(topo):
        dur = actividades[node]['dur'] if node in actividades else 0
        LS[node] = LF[node] - dur
        for pred in G.predecessors(node):
            if LS[node] < LF[pred]:
                LF[pred] = LS[node]

    filas = []
    for act in actividades:
        hol = LS[act] - ES[act]
        filas.append({
            "Actividad":  act,
            "Duración":   actividades[act]['dur'],
            "ES":         ES[act],
            "EF":         EF[act],
            "LS":         LS[act],
            "LF":         LF[act],
            "Holgura":    hol,
            "¿Crítica?":  "✅ Sí" if hol == 0 else "No",
        })
    df = pd.DataFrame(filas)
    ruta_critica = nx.dag_longest_path(G, weight='weight')
    return duracion_total, ruta_critica, df, ES, EF, LS, LF


# ─────────────────────────────────────────────
# DIBUJO CPM
# ─────────────────────────────────────────────

def _border_point(cx, cy, bw, bh, toward_x, toward_y):
    dx = toward_x - cx
    dy = toward_y - cy
    if dx == 0 and dy == 0:
        return cx, cy
    hw, hh = bw / 2, bh / 2
    sx = hw / abs(dx) if dx != 0 else float('inf')
    sy = hh / abs(dy) if dy != 0 else float('inf')
    s  = min(sx, sy)
    return cx + dx * s, cy + dy * s


def _layout_manual(G, START, END):
    from collections import defaultdict

    # ── 1. Asignación de niveles por BFS ──────────────────────────────────────
    levels = {START: 0}
    queue  = [START]
    while queue:
        nxt = []
        for n in queue:
            for s in G.successors(n):
                if s not in levels:
                    levels[s] = levels[n] + 1
                    nxt.append(s)
        queue = nxt
    if END in G.nodes:
        max_lvl = max(v for k, v in levels.items() if k != END)
        levels[END] = max_lvl + 1

    cols = defaultdict(list)
    for n, lv in levels.items():
        cols[lv].append(n)

    n_levels = max(cols.keys()) + 1

    # ── 2. Heurística de baricentro para minimizar cruces ─────────────────────
    # Idea: reordenar los nodos dentro de cada columna según el promedio de las
    # posiciones verticales de sus vecinos ya colocados en la columna adyacente.
    # Se hacen varias pasadas alternando dirección (forward + backward).

    order = {lv: list(nodes) for lv, nodes in cols.items()}

    def barycenter(node, ref_order, direction='pred'):
        """Promedio de posición de los vecinos en la capa de referencia."""
        ref_pos = {n: i for i, n in enumerate(ref_order)}
        neighbors = (list(G.predecessors(node)) if direction == 'pred'
                     else list(G.successors(node)))
        placed = [ref_pos[nb] for nb in neighbors if nb in ref_pos]
        return sum(placed) / len(placed) if placed else float('inf')

    for _ in range(6):           # 6 pasadas suelen ser suficientes
        # Pasada hacia adelante (izq → der): ordenar por baricentro de predecesores
        for lv in range(1, n_levels):
            if lv not in order or (lv - 1) not in order:
                continue
            order[lv].sort(key=lambda n: barycenter(n, order[lv - 1], 'pred'))

        # Pasada hacia atrás (der → izq): ordenar por baricentro de sucesores
        for lv in range(n_levels - 2, -1, -1):
            if lv not in order or (lv + 1) not in order:
                continue
            order[lv].sort(key=lambda n: barycenter(n, order[lv + 1], 'succ'))

    # Actualizar cols con el orden optimizado
    for lv in order:
        cols[lv] = order[lv]

    # ── 3. Coordenadas finales ────────────────────────────────────────────────
    pos = {}
    for lv, nodes in cols.items():
        n_nodes = len(nodes)
        for i, n in enumerate(nodes):
            pos[n] = (lv, i - (n_nodes - 1) / 2.0)
    return pos, cols


def dibujar_cpm(G, ruta_critica, node_data, duracion_total,
                START='__START__', END='__END__'):
    BW   = 2.8
    BH   = 1.8
    HGAP = 1.0
    VGAP = 0.8
    DPI  = 130
    CW, RH = BW / 3, BH / 3
    FS_NUM, FS_NOM, FS_LEY = 13, 14, 10

    pos, cols = _layout_manual(G, START, END)
    n_cols = max(c for c in cols.keys()) + 1
    n_rows = max(len(v) for v in cols.values())

    W = n_cols * (BW + HGAP) + HGAP
    H = n_rows * (BH + VGAP) + VGAP * 2

    fig, ax = plt.subplots(figsize=(W, H), dpi=DPI)
    fig.patch.set_facecolor('white')
    ax.set_facecolor('white')
    ax.axis('off')
    ax.set_xlim(0, W)
    ax.set_ylim(0, H)
    ax.set_aspect('equal')

    def center(col_i, row_f):
        cx = HGAP + col_i * (BW + HGAP) + BW / 2
        cy = H / 2 + row_f * (BH + VGAP)
        return cx, cy

    fig_pos = {n: center(pos[n][0], pos[n][1]) for n in G.nodes}

    aristas_criticas = set(zip(ruta_critica, ruta_critica[1:]))

    full_data = dict(node_data)
    full_data[START] = {'ES':0,'EF':0,'dur':0,'LS':0,'LF':0,'holgura':0,'critica':True,'label':'INICIO'}
    full_data[END]   = {'ES':duracion_total,'EF':duracion_total,'dur':0,
                        'LS':duracion_total,'LF':duracion_total,'holgura':0,'critica':True,'label':'FIN'}
    for act in node_data:
        full_data[act].setdefault('label', act)

    for u, v in G.edges():
        xu, yu = fig_pos[u]
        xv, yv = fig_pos[v]
        critica_edge = (u, v) in aristas_criticas
        color = '#e74c3c' if critica_edge else '#555555'
        lw    = 2.8 if critica_edge else 1.4
        sx, sy = _border_point(xu, yu, BW, BH, xv, yv)
        ex, ey = _border_point(xv, yv, BW, BH, xu, yu)
        ax.annotate("", xy=(ex, ey), xytext=(sx, sy),
            arrowprops=dict(arrowstyle="-|>", color=color, lw=lw,
                            mutation_scale=18, connectionstyle="arc3,rad=0.0"),
            zorder=2)

    for node in G.nodes:
        cx, cy  = fig_pos[node]
        d       = full_data.get(node, {})
        es      = d.get('ES', 0);  ef  = d.get('EF', 0);  dur = d.get('dur', 0)
        ls      = d.get('LS', 0);  lf  = d.get('LF', 0);  hol = d.get('holgura', 0)
        label   = d.get('label', str(node))
        critica = d.get('critica', False)

        top_bg = '#e74c3c' if critica else '#dce8f5'
        top_fg = 'white'   if critica else '#1a1a1a'
        mid_bg = '#fde8e8' if critica else '#f4f4f4'
        mid_fg = '#c0392b' if critica else '#222222'
        hol_fg = '#c0392b' if hol == 0  else '#2471a3'
        brd    = '#c0392b' if critica else '#aaaaaa'

        left = cx - BW / 2
        bot  = cy - BH / 2

        def draw_cell(col, row, bg, text, fg, bold=False):
            x0, y0 = left + col*CW, bot + row*RH
            ax.add_patch(plt.Rectangle((x0,y0), CW, RH,
                facecolor=bg, edgecolor=brd, linewidth=1.1, zorder=3))
            ax.text(x0+CW/2, y0+RH/2, str(text), ha='center', va='center',
                    fontsize=FS_NUM, fontweight='bold' if bold else 'normal',
                    color=fg, zorder=4)

        draw_cell(0,2,top_bg,es, top_fg)
        draw_cell(1,2,top_bg,dur,top_fg,bold=True)
        draw_cell(2,2,top_bg,ef, top_fg)

        ax.add_patch(plt.Rectangle((left, bot+RH), BW, RH,
            facecolor=mid_bg, edgecolor=brd, linewidth=1.1, zorder=3))
        ax.text(cx, bot+RH+RH/2, label, ha='center', va='center',
                fontsize=FS_NOM, fontweight='bold', style='italic',
                color=mid_fg, zorder=4)

        draw_cell(0,0,mid_bg,ls,  mid_fg)
        draw_cell(1,0,mid_bg,hol, hol_fg, bold=True)
        draw_cell(2,0,mid_bg,lf,  mid_fg)

    ax.legend(handles=[
        mpatches.Patch(color='#e74c3c', label='Ruta Crítica'),
        mpatches.Patch(color='#dce8f5', label='Nodo Normal', ec='#999'),
    ], loc='upper left', facecolor='white', edgecolor='#ccc', fontsize=FS_LEY)

    ax.text(0.99, 0.99,
            "  ES  │ Duración │  EF  \n"
            "        Actividad       \n"
            "  LS  │  Holgura │  LF  ",
            transform=ax.transAxes, ha='right', va='top',
            fontsize=FS_LEY-1, color='#444', family='monospace',
            bbox=dict(boxstyle='round,pad=0.5', facecolor='#f5f5f5', edgecolor='#bbb'))

    return fig

# ─────────────────────────────────────────────
# FORD-FULKERSON
# ─────────────────────────────────────────────

def calcular_flujo(G, src, sink):
    if src not in G.nodes:
        raise ValueError(f"El nodo fuente '{src}' no existe en la red.")
    if sink not in G.nodes:
        raise ValueError(f"El nodo sumidero '{sink}' no existe en la red.")
    if src == sink:
        raise ValueError("El nodo fuente y sumidero no pueden ser el mismo.")
    flow_value, flow_dict = nx.maximum_flow(
        G, src, sink,
        flow_func=nx.algorithms.flow.shortest_augmenting_path
    )
    return flow_value, flow_dict


def _layout_flujo(G, src, sink):
    """
    Layout por capas (izquierda → derecha) para la red de flujo.
    - src queda fijado en la columna 0 (extremo izquierdo).
    - sink queda fijado en la última columna (extremo derecho).
    - Los nodos intermedios se distribuyen por capas BFS desde src.
    - Los nodos no alcanzados desde src se agregan en una capa intermedia.
    """
    from collections import defaultdict, deque

    # BFS desde src para asignar niveles
    levels = {src: 0}
    queue = deque([src])
    while queue:
        node = queue.popleft()
        for nbr in G.successors(node):
            if nbr not in levels and nbr != sink:
                levels[nbr] = levels[node] + 1
                queue.append(nbr)

    # Nodos intermedios no alcanzados (componentes desconectadas del src)
    max_mid_level = max((v for k, v in levels.items() if k != src), default=0)
    for node in G.nodes:
        if node not in levels and node != sink:
            levels[node] = max_mid_level  # los colocamos en la última capa intermedia

    # Sink va en la última capa
    sink_level = max(levels.values()) + 1
    levels[sink] = sink_level

    # Agrupar nodos por columna
    cols = defaultdict(list)
    for node, lv in levels.items():
        cols[lv].append(node)

    # Construir coordenadas (x, y) normalizadas
    pos = {}
    n_cols = sink_level + 1
    for lv, nodes in cols.items():
        x = lv / max(sink_level, 1)          # x ∈ [0, 1]
        n = len(nodes)
        for i, node in enumerate(sorted(nodes)):  # sorted para orden estable
            y = (i - (n - 1) / 2.0)          # centrado vertical
            pos[node] = (x, y)

    return pos


def dibujar_flujo(G, flow_dict, src, sink):
    pos = _layout_flujo(G, src, sink)

    N = len(G.nodes)
    W = max(9, N * 1.8)
    H = max(5, N * 1.0)
    fig, ax = plt.subplots(figsize=(W, H))
    fig.patch.set_facecolor('#1a1a2e')
    ax.set_facecolor('#1a1a2e')
    ax.axis('off')

    node_colors = ['#5b9bd5' for _ in G.nodes]
    edge_colors, edge_widths = [], []
    for u, v in G.edges():
        flujo = flow_dict.get(u, {}).get(v, 0)
        cap   = G[u][v]['capacity']
        if flujo == cap and flujo > 0:
            edge_colors.append('#e74c3c'); edge_widths.append(2.5)
        elif flujo > 0:
            edge_colors.append('#f39c12'); edge_widths.append(2.0)
        else:
            edge_colors.append('#8e9eab'); edge_widths.append(1.5)

    nx.draw_networkx_nodes(G, pos, node_color=node_colors, node_size=1800, ax=ax)
    nx.draw_networkx_labels(G, pos, font_color='white', font_weight='bold', font_size=13, ax=ax)
    nx.draw_networkx_edges(G, pos, edge_color=edge_colors, width=edge_widths,
                           arrows=True, arrowsize=22, arrowstyle='-|>',
                           ax=ax, node_size=1800, connectionstyle='arc3,rad=0.05')
    edge_labels = {(u, v): f"{flow_dict.get(u,{}).get(v,0)}/{G[u][v]['capacity']}"
                   for u, v in G.edges()}
    nx.draw_networkx_edge_labels(G, pos, edge_labels=edge_labels,
                                 font_color='#cccccc', font_size=10,
                                 bbox=dict(alpha=0), ax=ax)
    ax.text(0.98, 0.98, "flujo / capacidad",
            transform=ax.transAxes, ha='right', va='top', fontsize=9, color='#aaaaaa',
            bbox=dict(boxstyle='round,pad=0.3', facecolor='#2a2a3e', edgecolor='#555'))

    patches = []
    if any(flow_dict.get(u,{}).get(v,0) == G[u][v]['capacity'] and
           flow_dict.get(u,{}).get(v,0) > 0 for u,v in G.edges()):
        patches.append(mpatches.Patch(color='#e74c3c', label='Saturada'))
    if any(0 < flow_dict.get(u,{}).get(v,0) < G[u][v]['capacity'] for u,v in G.edges()):
        patches.append(mpatches.Patch(color='#f39c12', label='Flujo parcial'))
    patches.append(mpatches.Patch(color='#8e9eab', label='Sin flujo'))
    ax.legend(handles=patches, loc='lower right',
              facecolor='#2a2a3e', edgecolor='#555', labelcolor='white', fontsize=8)
    return fig


# ─────────────────────────────────────────────
# APP PRINCIPAL
# ─────────────────────────────────────────────

def main():
    st.title("📊 Analizador de Redes: CPM y Flujo Máximo")
    tab1, tab2 = st.tabs(["📌 Método de Ruta Crítica (CPM)", "🌊 Flujo Máximo (Ford-Fulkerson)"])

    with tab1:
        st.header("CPM — Método de la Ruta Crítica")
        st.caption(
            "Formato: **Actividad, Predecesor, Duración** — una fila por actividad.  \n"
            "Use **-** si no tiene predecesor. "
            "Varios predecesores separados con **/** (ej: `G, D/F, 14`)."
        )
        cpm_input = st.text_area(
            "Actividades:",
            "A, -, 5\nB, -, 6\nC, A, 4\nD, A, 3\nE, A, 1\nF, E, 4\nG, D/F, 14\nH, B, 12\nI, H/C/G, 2",
            height=230,
        )

        if st.button("Calcular CPM", type="primary"):
            try:
                actividades = {}
                for line in cpm_input.strip().split('\n'):
                    line = line.strip()
                    if not line:
                        continue
                    partes = [x.strip() for x in line.split(',')]
                    if len(partes) != 3:
                        st.error(f"Línea inválida: '{line}'. Use: Actividad, Predecesor, Duración")
                        st.stop()
                    act, pred_raw, dur_raw = partes
                    act = act.upper()
                    if not dur_raw.isdigit():
                        st.error(f"Duración debe ser entero positivo. Encontrado: '{dur_raw}'")
                        st.stop()
                    preds = [] if pred_raw.strip() in ('-', '') else [p.strip().upper() for p in pred_raw.split('/')]
                    actividades[act] = {'dur': int(dur_raw), 'preds': preds}

                START = '__START__'
                END   = '__END__'
                G = nx.DiGraph()
                G.add_node(START)
                G.add_node(END)

                for act, info in actividades.items():
                    G.add_node(act)
                    if not info['preds']:
                        G.add_edge(START, act, weight=info['dur'])
                    else:
                        for p in info['preds']:
                            if p not in actividades:
                                st.error(f"El predecesor '{p}' de '{act}' no está definido.")
                                st.stop()
                            G.add_edge(p, act, weight=info['dur'])

                for act in actividades:
                    if len(list(G.successors(act))) == 0:
                        G.add_edge(act, END, weight=0)

                if not nx.is_directed_acyclic_graph(G):
                    st.error("El grafo tiene ciclos.")
                    st.stop()

                duracion, ruta_critica, df, ES, EF, LS, LF = calcular_cpm(G, actividades, START, END)

                node_data = {}
                for act, info in actividades.items():
                    hol = LS[act] - ES[act]
                    node_data[act] = {
                        'ES': ES[act], 'EF': EF[act],
                        'LS': LS[act], 'LF': LF[act],
                        'dur': info['dur'],
                        'holgura': hol,
                        'critica': hol == 0,
                        'label': act,
                    }

                ruta_visible = list(ruta_critica)
                rc_labels = [n for n in ruta_critica if n not in (START, END)]

                col1, col2 = st.columns(2)
                col1.metric("⏱ Duración Total del Proyecto", duracion)
                col2.metric("🔴 Actividades en Ruta Crítica", len(df[df["¿Crítica?"] == "✅ Sí"]))
                st.write(f"**Ruta Crítica:** {' → '.join(rc_labels)}")

                st.subheader("Tabla de Tiempos y Holguras")
                def colorear_fila(row):
                    color = 'background-color: #3d1515; color: #ff6b6b' if row["¿Crítica?"] == "✅ Sí" else ''
                    return [color] * len(row)
                st.dataframe(df.style.apply(colorear_fila, axis=1), use_container_width=True)

                st.subheader("Red del Proyecto")
                fig = dibujar_cpm(G, ruta_visible, node_data, duracion, START, END)
                st.pyplot(fig)

            except Exception as e:
                st.error(f"Error: {e}")

    with tab2:
        st.header("Ford-Fulkerson — Flujo Máximo")
        st.caption("Formato: **Origen, Destino, Capacidad** — una arista por línea")
        ff_input = st.text_area(
            "Red:",
            "S, A, 10\nS, B, 5\nA, B, 15\nA, T, 10\nB, T, 10",
            height=160,
        )
        col1, col2 = st.columns(2)
        src  = col1.text_input("Nodo Fuente (Source):", "S")
        sink = col2.text_input("Nodo Sumidero (Sink):", "T")

        if st.button("Calcular Flujo Máximo", type="primary"):
            try:
                G = nx.DiGraph()
                for line in ff_input.strip().split('\n'):
                    partes = [x.strip() for x in line.split(',')]
                    if len(partes) != 3:
                        st.error(f"Línea inválida: '{line}'. Use: Origen, Destino, Capacidad")
                        st.stop()
                    u, v, c = partes
                    if not c.isdigit():
                        st.error(f"Capacidad debe ser entero positivo. Encontrado: '{c}'")
                        st.stop()
                    G.add_edge(u, v, capacity=int(c))

                flow_value, flow_dict = calcular_flujo(G, src.strip(), sink.strip())
                st.metric("🌊 Flujo Máximo Total", flow_value)

                filas = []
                for u in flow_dict:
                    for v, flujo in flow_dict[u].items():
                        if flujo > 0 and G.has_edge(u, v):
                            cap = G[u][v]['capacity']
                            filas.append({
                                "Arista":      f"{u} → {v}",
                                "Flujo":       flujo,
                                "Capacidad":   cap,
                                "Utilización": f"{flujo/cap*100:.0f}%",
                                "Saturada":    "🔴 Sí" if flujo == cap else "No",
                            })
                st.subheader("Flujo por Arista (solo activas)")
                st.dataframe(pd.DataFrame(filas).sort_values("Arista"), use_container_width=True)

                nodo_data = []
                for node in G.nodes:
                    entrada = sum(flow_dict.get(p, {}).get(node, 0) for p in G.predecessors(node))
                    salida  = sum(flow_dict.get(node, {}).get(s, 0) for s in G.successors(node))
                    rol = "🟢 Fuente" if node == src.strip() else ("🔴 Sumidero" if node == sink.strip() else "Intermedio")
                    nodo_data.append({"Nodo": node, "Rol": rol, "Flujo Entrante": entrada, "Flujo Saliente": salida})
                st.subheader("Balance de Flujo por Nodo")
                st.dataframe(pd.DataFrame(nodo_data), use_container_width=True)

                st.subheader("Red de Flujo")
                fig = dibujar_flujo(G, flow_dict, src.strip(), sink.strip())
                st.pyplot(fig)

            except ValueError as e:
                st.error(str(e))
            except Exception as e:
                st.error(f"Error inesperado: {e}")


if __name__ == "__main__":
    main()