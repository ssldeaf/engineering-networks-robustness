"""Сетевая модель водопровода для анализа критичности труб.

Читает EPANET .inp через WNTR (все величины в СИ) и строит:
- мультиграф с идентификаторами физических связей (параллельные трубы — разные рёбра);
- множество источников: резервуары, баки (мгновенный режим: заданный напор),
  узлы с отрицательным спросом (притоки);
- требуемый спрос d_i в узлах потребления J (d_i > 0) на момент t = 0.

Направленность связей для топологии (верхняя граница подачи):
- насосы и трубы с обратным клапаном (CV) — только от начального узла к конечному;
- PRV и PSV — только от начального к конечному (обратный поток они не пропускают);
- прочие клапаны и обычные трубы — в обе стороны;
- связи, закрытые в исходной модели ([STATUS]/статус трубы, насос с нулевой скоростью), неактивны.
"""
from __future__ import annotations

import hashlib
import pathlib
from dataclasses import dataclass, field

import numpy as np
import wntr


@dataclass
class Net:
    name: str
    path: str
    sha256: str
    wn: object
    node_ids: list
    node_type: np.ndarray        # 'J', 'R', 'T'
    demand: np.ndarray           # требуемый спрос, м3/с (t = 0), 0 для R/T
    elevation: np.ndarray
    source: np.ndarray           # bool: R, T, приток (d < 0)
    link_ids: list
    link_type: np.ndarray        # 'pipe', 'pump', 'valve'
    u: np.ndarray
    v: np.ndarray
    directed: np.ndarray         # bool
    active: np.ndarray           # bool: открыта в исходной модели
    length: np.ndarray           # м (nan для насосов/клапанов)
    diameter: np.ndarray         # м (nan для насосов)
    roughness: np.ndarray        # C Хазена–Вильямса (nan для насосов/клапанов)
    minor_loss: np.ndarray
    valve_type: list = field(default_factory=list)
    notes: dict = field(default_factory=dict)
    headloss: str = 'H-W'        # 'H-W' или 'D-W' (v0.4.1)
    viscosity: float = 1.0       # относительная кинематическая вязкость EPANET (D-W)

    @property
    def n(self):
        return len(self.node_ids)

    @property
    def m(self):
        return len(self.link_ids)

    @property
    def J(self):
        """Индексы узлов потребления (d_i > 0)."""
        return np.where(self.demand > 0)[0]

    @property
    def D_tot(self):
        return float(self.demand[self.demand > 0].sum())

    def failable_pipes(self):
        """Трубы, отказ которых рассматривается: активные трубы (не насосы и не клапаны)."""
        return np.where((self.link_type == 'pipe') & self.active)[0]


def _sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def model_name(path) -> str:
    """Имя сети по пути к .inp на любой платформе (C:\\...\\ky1.inp и /x/ky1.inp -> ky1)."""
    p = str(path)
    return (pathlib.PureWindowsPath(p) if '\\' in p else pathlib.PurePosixPath(p)).stem


def load_net(path: str, name: str | None = None) -> Net:
    wn = wntr.network.WaterNetworkModel(path)
    name = name or model_name(path)
    node_ids = list(wn.node_name_list)
    idx = {nid: i for i, nid in enumerate(node_ids)}
    n = len(node_ids)
    ntype = np.empty(n, dtype='<U1')
    elev = np.zeros(n)
    for i, nid in enumerate(node_ids):
        nd = wn.get_node(nid)
        t = nd.node_type
        ntype[i] = {'Junction': 'J', 'Reservoir': 'R', 'Tank': 'T'}[t]
        elev[i] = getattr(nd, 'elevation', np.nan) if t != 'Reservoir' else nd.base_head
    # требуемый спрос на t = 0 с учётом шаблонов и множителя спроса
    exp = wntr.metrics.expected_demand(wn)
    d0 = exp.iloc[0] if len(exp) else None
    demand = np.zeros(n)
    for i, nid in enumerate(node_ids):
        if ntype[i] == 'J' and d0 is not None and nid in d0.index:
            demand[i] = float(d0[nid])
    source = (ntype != 'J') | (demand < 0)

    link_ids = list(wn.link_name_list)
    m = len(link_ids)
    ltype = np.empty(m, dtype='<U5')
    u = np.zeros(m, int); v = np.zeros(m, int)
    directed = np.zeros(m, bool); active = np.ones(m, bool)
    length = np.full(m, np.nan); diam = np.full(m, np.nan)
    rough = np.full(m, np.nan); minor = np.zeros(m)
    vtype = [''] * m
    for k, lid in enumerate(link_ids):
        L = wn.get_link(lid)
        u[k] = idx[L.start_node_name]; v[k] = idx[L.end_node_name]
        lt = L.link_type
        status = str(getattr(L, 'initial_status', 'Open'))
        closed = status.upper().endswith('CLOSED')
        if lt == 'Pipe':
            ltype[k] = 'pipe'
            length[k] = L.length; diam[k] = L.diameter; rough[k] = L.roughness
            minor[k] = L.minor_loss or 0.0
            directed[k] = bool(L.check_valve)
        elif lt in ('Pump', 'HeadPump', 'PowerPump'):
            ltype[k] = 'pump'; directed[k] = True
            speed = getattr(L, 'base_speed', 1.0)
            if speed is not None and speed <= 0:
                closed = True
        else:
            ltype[k] = 'valve'; diam[k] = L.diameter
            vt = str(getattr(L, 'valve_type', '')).upper()
            vtype[k] = vt
            directed[k] = vt in ('PRV', 'PSV')
        active[k] = not closed
    hl = wn.options.hydraulic.headloss
    if hl not in ('H-W', 'D-W'):
        raise ValueError(f'{name}: поддерживаются Хазен–Вильямс и Дарси–Вейсбах, получено {hl}')
    net = Net(name, path, _sha256(path), wn, node_ids, ntype, demand, elev, source, link_ids,
              ltype, u, v, directed, active, length, diam, rough, minor, vtype,
              headloss=hl, viscosity=float(wn.options.hydraulic.viscosity or 1.0))
    net.notes = summary(net)
    return net


def summary(net: Net) -> dict:
    """Сводка разбора: что попало в модель (для журнала воспроизводимости)."""
    pairs = {}
    for k in range(net.m):
        key = (min(net.u[k], net.v[k]), max(net.u[k], net.v[k]))
        pairs[key] = pairs.get(key, 0) + 1
    return dict(
        nodes=int(net.n), links=int(net.m),
        junctions=int((net.node_type == 'J').sum()), reservoirs=int((net.node_type == 'R').sum()),
        tanks=int((net.node_type == 'T').sum()), injections=int((net.demand < 0).sum()),
        demand_nodes=int((net.demand > 0).sum()), D_tot_m3s=net.D_tot,
        pipes=int((net.link_type == 'pipe').sum()), pumps=int((net.link_type == 'pump').sum()),
        valves=int((net.link_type == 'valve').sum()), inactive_links=int((~net.active).sum()),
        cv_pipes=int(((net.link_type == 'pipe') & net.directed).sum()),
        parallel_link_groups=int(sum(1 for c in pairs.values() if c > 1)),
        self_loops=int(sum(1 for k in range(net.m) if net.u[k] == net.v[k])),
        failable_pipes=int(len(net.failable_pipes())),
    )
