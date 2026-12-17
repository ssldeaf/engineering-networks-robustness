"""Гидравлический эталон: EPANET 2.2 (через тулкит WNTR) в режиме PDD, мгновенный режим t = 0,
и независимая проверка физической допустимости каждого решения.

Решение принимается только если:
- EPANET не вернул ошибку и не выдал предупреждение 1 (не сошлось) или 2 (неустойчиво);
- на узлах, достижимых из источников, малы невязки баланса расходов, закона потерь
  Хазена–Вильямса и закона PDD (пороги TOL, зафиксированы до расчёта N−1).
Подача S(F) = сумма фактической узловой подачи только в узлах потребления, достижимых
из источников; «подача» EPANET в отрезанных узлах сохраняется отдельно как диагностика.
"""
from __future__ import annotations

import os
import tempfile
import sys

import numpy as np
from wntr.epanet import toolkit
from wntr.epanet.exceptions import EpanetException

EN_NODE_DEMAND, EN_NODE_HEAD, EN_NODE_PRESSURE = 9, 10, 11
EN_LINK_INITSTATUS, EN_LINK_FLOW, EN_LINK_STATUS = 4, 8, 11
FT, CFS = 0.3048, 0.028316846592
EN_LINK_ROUGHNESS = 2
EN_LINK_INITSETTING = 5
CODE_MODULES = ('__init__.py', 'model.py', 'topo.py', 'hydraulics.py', 'proxies.py', 'tda.py', 'n1.py')
INIT_FLAG = 10      # EN_initH: 1x — переинициализировать расходы, x0 — не сохранять
G = 9.80665

# Пороги допустимости (фиксированы до расчёта N−1; см. REPORT.md)
TOL = dict(
    cont_node=1e-5,    # |невязка баланса узла| / (сумма |расходов| в узле): выходы тулкита — float32
    cont_abs_rel=1e-6, # абсолютная часть допуска, доля D_tot (шум EPANET при почти нулевых расходах)
    cont_floor=1e-7,   # м3/с: нижний предел допуска (0,1 мл/с) — шум EPANET у труб с почти нулевым расходом
    closed_leak=1e-6,  # м3/с на каждую закрытую связь узла (только в балансе узла): EPANET моделирует
                       # закрытую связь огромным сопротивлением, тулкит сообщает расход 0, а внутри течёт ~1e-7 м3/с
    energy_abs=0.01,   # м
    energy_rel=1e-2,   # доля |потерь|
    pdd_abs=1e-6,      # м3/с
    pdd_rel=5e-3,      # доля требуемого спроса узла
)


def ascii_workdir(prefix):
    """Временная папка, путь к которой кодируется в latin-1.

    Тулкит EPANET в WNTR передаёт путь к .inp как inpfile.encode('latin-1'); путь с кириллицей
    (например, C:\\Users\\Пользователь\\AppData\\Local\\Temp) вызывает ошибку.
    Если задана переменная WDNCRIT_TMP, используется только она (непригодна — ошибка с причиной).
    Иначе по порядку: системная временная папка, %PUBLIC%\\wdncrit_tmp, %ProgramData%\\wdncrit_tmp,
    <системный диск>\\wdncrit_tmp (Windows) или /tmp/wdncrit_tmp; папка без прав записи пропускается.
    Если не подошла ни одна — RuntimeError со списком причин.
    """
    def latin1(path):
        try:
            path.encode('latin-1'); return True
        except UnicodeEncodeError:
            return False

    def try_base(base):
        base = os.path.abspath(base)
        if not latin1(base):
            return None, 'путь не кодируется в latin-1'
        try:
            os.makedirs(base, exist_ok=True)
            d = tempfile.mkdtemp(prefix=prefix, dir=base)
        except OSError as ex:
            return None, f'{type(ex).__name__}: {ex}'
        return (d, '') if latin1(d) else (None, 'путь не кодируется в latin-1')

    env = os.environ.get('WDNCRIT_TMP')
    if env:
        d, why = try_base(env)
        if d is None:
            raise RuntimeError(f'WDNCRIT_TMP={env!r} непригодна: {why}')
        return d
    cands = [tempfile.gettempdir()]
    if sys.platform.startswith('win'):
        for var in ('PUBLIC', 'ProgramData'):
            if os.environ.get(var):
                cands.append(os.path.join(os.environ[var], 'wdncrit_tmp'))
        cands.append(os.environ.get('SystemDrive', 'C:') + '\\wdncrit_tmp')
    else:
        cands.append('/tmp/wdncrit_tmp')
    fails = []
    for base in cands:
        d, why = try_base(base)
        if d is not None:
            return d
        fails.append(f'{base}: {why}')
    raise RuntimeError('Не найдена доступная временная папка с путём в latin-1; задайте WDNCRIT_TMP. '
                       'Проверено: ' + '; '.join(fails))


def environment():
    """Среда расчёта (раунд 3, D1/B8): Python, ОС, архитектура, libc, бинарник EPANET, хеш кода."""
    import hashlib, platform, glob as _g
    from importlib.resources import files
    lib = str(files('wntr.epanet').joinpath(toolkit.libepanet))
    try:
        lib_sha = hashlib.sha256(open(lib, 'rb').read()).hexdigest()
    except OSError:
        lib_sha = None
    pkg = os.path.dirname(os.path.abspath(__file__))
    h = hashlib.sha256()
    # только модули, от которых зависят raw-результаты (сводки analyse.py и cli.py сюда не входят)
    for name in CODE_MODULES:
        f = os.path.join(pkg, name)
        h.update(name.encode()); h.update(open(f, 'rb').read())
    return dict(python=platform.python_version(), implementation=platform.python_implementation(),
                system=platform.system(), machine=platform.machine(), platform=platform.platform(),
                libc=' '.join(platform.libc_ver()), epanet_lib=os.path.basename(lib), epanet_lib_sha256=lib_sha,
                code_sha256=h.hexdigest(), code_modules=list(CODE_MODULES))


def epanet_version():
    """Версия библиотеки EPANET, которую грузит WNTR (например, 20200 = 2.2.0)."""
    import ctypes
    try:
        lib = toolkit.ENepanet().ENlib
        fn = getattr(lib, 'ENgetversion', None) or getattr(lib, 'EN_getversion')
        v = ctypes.c_int()
        return int(v.value) if fn(ctypes.byref(v)) == 0 else None
    except Exception:
        return None


def hw_headloss(Q, L, D, C, K=0.0):
    """Потери напора, м, по формуле EPANET (Хазен–Вильямс в футах/cfs) + местные потери."""
    q = np.abs(Q) / CFS
    h_ft = 4.727 * C ** -1.852 * (D / FT) ** -4.871 * (L / FT) * q ** 1.852
    area = np.pi * D ** 2 / 4.0
    hm = K * (np.abs(Q) / area) ** 2 / (2 * G)
    return np.sign(Q) * (h_ft * FT + hm)


NU_WATER = 1.1e-5 * FT ** 2      # м2/с: вязкость воды по умолчанию в EPANET (1.1e-5 фут2/с)


def dw_friction(Re, rel_eps):
    """Коэффициент трения EPANET 2.2 (hydcoeffs.c): ламинарный 64/Re при Re <= 2000, Swamee–Jain при Re >= 4000,
    кубическая интерполяция Дунлопа между ними."""
    Re = np.maximum(np.asarray(Re, float), 1e-12); f = np.empty_like(Re)
    lam = Re <= 2000.0; tur = Re >= 4000.0; mid = ~lam & ~tur
    f[lam] = 64.0 / Re[lam]
    y = rel_eps[tur] / 3.7 + 5.74 / Re[tur] ** 0.9
    f[tur] = 0.25 / np.log10(y) ** 2
    if mid.any():
        A9 = -2.0 / np.log(10.0); AB = 5.74 / 4000.0 ** 0.9; AA = -2.0 * 0.9 * 2.0 / np.log(10.0); AC = AA * AB
        y2 = rel_eps[mid] / 3.7 + AB; y3 = A9 * np.log(y2)
        fa = 1.0 / y3 ** 2; fb = (2.0 + AC / (y2 * y3)) * fa; r = Re[mid] / 2000.0
        x1 = 7 * fa - fb; x2 = 0.128 - 17 * fa + 2.5 * fb; x3 = -0.128 + 13 * fa - 2 * fb; x4 = r * (0.032 - 3 * fa + 0.5 * fb)
        f[mid] = x1 + r * (x2 + r * (x3 + x4))
    return f


def dw_headloss(Q, L, D, eps, K=0.0, nu_rel=1.0):
    """Потери напора, м, по Дарси–Вейсбаху (как в EPANET 2.2) + местные потери; eps — абсолютная шероховатость, м."""
    area = np.pi * D ** 2 / 4.0; V = np.abs(Q) / area
    Re = V * D / (NU_WATER * nu_rel)
    f = dw_friction(Re, eps / D)
    h = f * (L / D) * V ** 2 / (2 * G) + K * V ** 2 / (2 * G)
    return np.sign(Q) * h


def pipe_headloss(net, Q, mask):
    if getattr(net, 'headloss', 'H-W') == 'D-W':
        return dw_headloss(Q, net.length[mask], net.diameter[mask], net.roughness[mask] * DW_ROUGH_TO_M, net.minor_loss[mask], net.viscosity)
    return hw_headloss(Q, net.length[mask], net.diameter[mask], net.roughness[mask], net.minor_loss[mask])


DW_ROUGH_TO_M = 1.0     # WNTR хранит шероховатость Д-В в метрах (проверено на Exnet: EPANET 4.5 мм = 0.0045 м)


def pdd_fraction(p, pmin, preq, pexp):
    x = np.clip((p - pmin) / (preq - pmin), 0.0, 1.0)
    return x ** pexp


class PDDSolver:
    """Один открытый проект EPANET; сценарий = набор закрытых связей."""

    def __init__(self, net, pmin=0.0, preq=20.0, pexp=0.5, trials=500, accuracy=1e-6, workdir=None):
        self.net, self.pmin, self.preq, self.pexp = net, pmin, preq, pexp
        wn = net.wn
        h = wn.options.hydraulic
        h.demand_model = 'PDD'
        h.minimum_pressure, h.required_pressure, h.pressure_exponent = pmin, preq, pexp
        h.trials = trials
        h.accuracy = accuracy   # по умолчанию EPANET 1e-3: баланс выполняется лишь с этой точностью
        wn.options.time.duration = 0
        self.dir = workdir or ascii_workdir(f'wdncrit_{net.name}_')
        self.inp = os.path.join(self.dir, f'{net.name}_pdd_si.inp')
        import wntr
        wntr.network.write_inpfile(wn, self.inp, units='LPS')
        self.settings = dict(engine='EPANET 2.2 (WNTR toolkit)', wntr=wntr.__version__, epanet=epanet_version(),
                             demand_model='PDA', pmin=pmin, preq=preq, pexp=pexp, trials=trials,
                             accuracy=h.accuracy, units='LPS', duration=0)
        self.en = toolkit.ENepanet()
        self.en.ENopen(self.inp, os.path.join(self.dir, 'r.rpt'), os.path.join(self.dir, 'r.bin'))
        self.en.ENopenH()
        self.nidx = np.array([self.en.ENgetnodeindex(i) for i in net.node_ids])
        self.lidx = np.array([self.en.ENgetlinkindex(i) for i in net.link_ids])
        self.init_status = np.array([self.en.ENgetlinkvalue(int(k), EN_LINK_INITSTATUS) for k in self.lidx])
        # v0.4.1: клапаны с регулированием (PRV/PSV/FCV/TCV в состоянии Active) после закрытия нельзя вернуть
        # через INITSTATUS (EPANET делает их фиксированно открытыми); их возвращаем заданием исходной уставки
        self.init_setting = np.array([self.en.ENgetlinkvalue(int(k), EN_LINK_INITSETTING) for k in self.lidx])
        self.active_valve = np.array([net.link_type[k] == 'valve' and
                                      'ACTIVE' in str(getattr(net.wn.get_link(net.link_ids[k]), 'initial_status', '')).upper()
                                      for k in range(net.m)])
        # насосы: возврат INITSTATUS = 1 сбрасывает скорость к 1.0; открытый насос возвращаем исходной уставкой (скоростью)
        self.restore_by_setting = self.active_valve | np.array([net.link_type[k] == 'pump' and self.init_status[k] > 0.5 for k in range(net.m)])

    def perturb_roughness(self, eps, seed):
        """Умножить шероховатость каждой трубы на (1 + eps·U(−1, 1)) в памяти EPANET (D1): копия модели,
        отличающаяся от исходной на уровне округления. Трубы с обратным клапаном решаются из .inp
        без возмущения (см. _run_variant)."""
        rng = np.random.default_rng(seed)
        for k in np.where(self.net.link_type == 'pipe')[0]:
            i = int(self.lidx[k]); v = self.en.ENgetlinkvalue(i, EN_LINK_ROUGHNESS)
            self.en.ENsetlinkvalue(i, EN_LINK_ROUGHNESS, v * (1.0 + eps * rng.uniform(-1.0, 1.0)))

    def close(self):
        try:
            self.en.ENcloseH(); self.en.ENclose()
        except Exception:
            pass

    def run(self, closed=(), init_flag=None):
        """init_flag=None — холодный старт (INIT_FLAG); 0 — старт с решения, которое сейчас в памяти
        EPANET (нужен только для проверки единственности решения, D1)."""
        en, net = self.en, self.net
        cv = [k for k in closed if net.link_type[k] == 'pipe' and net.directed[k]]
        if cv:
            return self._run_variant(closed)
        for k in closed:
            en.ENsetlinkvalue(int(self.lidx[k]), EN_LINK_INITSTATUS, 0.0)
        out = dict(error=None, warning=0)
        try:
            en.errcodelist = []
            # 10 = заново задать начальные расходы (не продолжать от решения прошлого сценария)
            # и не сохранять результаты; с флагом 0 итерации стартовали с предыдущего решения,
            # и итог зависел от порядка сценариев (найдено при переписи отрицательных c_e, раунд 2)
            en.ENinitH(INIT_FLAG if init_flag is None else init_flag)
            en.ENrunH()
            out['warning'] = int(en.errcode or 0)
            q = np.array([en.ENgetnodevalue(int(i), EN_NODE_DEMAND) for i in self.nidx]) / 1000.0
            H = np.array([en.ENgetnodevalue(int(i), EN_NODE_HEAD) for i in self.nidx])
            P = np.array([en.ENgetnodevalue(int(i), EN_NODE_PRESSURE) for i in self.nidx])
            Q = np.array([en.ENgetlinkvalue(int(k), EN_LINK_FLOW) for k in self.lidx]) / 1000.0
            st = np.array([en.ENgetlinkvalue(int(k), EN_LINK_STATUS) for k in self.lidx])
            out.update(q=q, H=H, P=P, Q=Q, status=st)
        except EpanetException as ex:
            out['error'] = str(ex)
        finally:
            for k in closed:
                if self.restore_by_setting[k]:
                    en.ENsetlinkvalue(int(self.lidx[k]), EN_LINK_INITSETTING, float(self.init_setting[k]))
                else:
                    en.ENsetlinkvalue(int(self.lidx[k]), EN_LINK_INITSTATUS, float(self.init_status[k]))
        return out


    def _run_variant(self, closed):
        """Трубы с обратным клапаном нельзя закрыть через тулкит (ошибка 207):
        пишется отдельный .inp, где эти трубы — обычные закрытые трубы."""
        import wntr
        from wntr.network.base import LinkStatus
        wn, net = self.net.wn, self.net
        saved = []
        for k in closed:
            L = wn.get_link(net.link_ids[k])
            saved.append((L, getattr(L, 'check_valve', None), L.initial_status))
            if net.link_type[k] == 'pipe':
                L.check_valve = False
            L.initial_status = LinkStatus.Closed
        path = os.path.join(self.dir, 'variant.inp')
        try:
            wntr.network.write_inpfile(wn, path, units='LPS')
        finally:
            for L, cvv, st in saved:
                if cvv is not None:
                    L.check_valve = cvv
                L.initial_status = st
        en = toolkit.ENepanet()
        out = dict(error=None, warning=0)
        try:
            en.ENopen(path, os.path.join(self.dir, 'v.rpt'), os.path.join(self.dir, 'v.bin'))
            en.ENopenH(); en.ENinitH(INIT_FLAG); en.ENrunH()
            out['warning'] = int(en.errcode or 0)
            ni = [en.ENgetnodeindex(i) for i in net.node_ids]
            li = [en.ENgetlinkindex(i) for i in net.link_ids]
            out.update(q=np.array([en.ENgetnodevalue(i, EN_NODE_DEMAND) for i in ni]) / 1000.0,
                       H=np.array([en.ENgetnodevalue(i, EN_NODE_HEAD) for i in ni]),
                       P=np.array([en.ENgetnodevalue(i, EN_NODE_PRESSURE) for i in ni]),
                       Q=np.array([en.ENgetlinkvalue(i, EN_LINK_FLOW) for i in li]) / 1000.0,
                       status=np.array([en.ENgetlinkvalue(i, EN_LINK_STATUS) for i in li]))
        except EpanetException as ex:
            out['error'] = str(ex)
        finally:
            try:
                en.ENcloseH(); en.ENclose()
            except Exception:
                pass
        return out


def check(net, res, fed, pmin=0.0, preq=20.0, pexp=0.5, tol=TOL):
    """Независимые проверки решения на достижимой части сети. Возвращает метрики и флаг."""
    if res.get('error'):
        return dict(valid=False, reason='epanet_error:' + res['error'])
    q, H, P, Q, st = res['q'], res['H'], res['P'], res['Q'], res['status']
    D = net.D_tot
    J = (net.node_type == 'J')
    # баланс расходов в узлах-соединениях
    inflow = np.zeros(net.n)
    np.add.at(inflow, net.v, Q)
    np.add.at(inflow, net.u, -Q)
    r_cont = inflow - q
    scale = np.zeros(net.n)
    np.add.at(scale, net.v, np.abs(Q))
    np.add.at(scale, net.u, np.abs(Q))
    scale += np.abs(q)
    jf = J & fed
    closed_l = st < 0.5
    n_closed = np.zeros(net.n)
    np.add.at(n_closed, net.u[closed_l], 1)
    np.add.at(n_closed, net.v[closed_l], 1)
    cont = np.abs(r_cont[jf]).max(initial=0.0) / D
    cont_ratio = (np.abs(r_cont[jf]) / (tol['cont_node'] * scale[jf] + max(tol['cont_abs_rel'] * D, tol['cont_floor']) + tol['closed_leak'] * n_closed[jf])).max(initial=0.0)
    # закон потерь на открытых трубах, оба конца достижимы
    pipe = (net.link_type == 'pipe') & (st > 0.5) & fed[net.u] & fed[net.v]
    dH = H[net.u] - H[net.v]
    hl = np.zeros(net.m)
    hl[pipe] = pipe_headloss(net, Q[pipe], pipe)
    e_res = np.abs(dH - hl)
    e_tol = tol['energy_abs'] + tol['energy_rel'] * np.abs(hl)
    energy_viol = float((e_res[pipe] - e_tol[pipe]).max(initial=-np.inf))
    energy_ratio = float((e_res[pipe] / e_tol[pipe]).max(initial=0.0))
    energy_max = float(e_res[pipe].max(initial=0.0))
    # закон PDD в узлах потребления, достижимых из источников
    dn = (net.demand > 0) & fed
    expected = net.demand * pdd_fraction(P, pmin, preq, pexp)
    p_res = np.abs(q - expected)
    p_tol = tol['pdd_abs'] + tol['pdd_rel'] * net.demand
    pdd_viol = float((p_res[dn] - p_tol[dn]).max(initial=-np.inf))
    pdd_ratio = float((p_res[dn] / p_tol[dn]).max(initial=0.0))
    # поток через разрез «достижимая часть / отрезанная часть» по открытым связям: должен быть ≈ 0;
    # иначе маска достижимости противоречит гидравлике (ошибка направленности или модели)
    cross = (st > 0.5) & (fed[net.u] != fed[net.v])
    cut_flow = float(np.abs(Q[cross]).sum())
    # порог — тот же абсолютный допуск баланса, что и для сети в целом; в cross только открытые связи,
    # поэтому надбавки на закрытые связи здесь нет (раунд 2, C6)
    cut_ratio = cut_flow / max(tol['cont_abs_rel'] * D, tol['cont_floor'])
    # сток в узлы с заданным напором (наполнение баков, переток в резервуары)
    src = net.node_type != 'J'
    sink_inflow = float(np.maximum(inflow[src], 0).sum())
    # EPANET 2.2 PDA при давлении выше требуемого подаёт чуть больше полного спроса
    # (порядка 1e-7 м3/с на узел); подачей потребителю считаем min(q, d), превышение пишем отдельно
    S = float(np.minimum(q[dn], net.demand[dn]).sum())
    over = float(np.maximum(q[dn] - net.demand[dn], 0).sum())
    unfed_supply = float(np.abs(q[(net.demand > 0) & ~fed]).sum())
    reasons = []
    if res['warning'] in (1, 2):
        reasons.append(f'epanet_warning_{res["warning"]}')
    if cont_ratio > 1:
        reasons.append('continuity')
    if energy_viol > 0:
        reasons.append('energy')
    if pdd_viol > 0:
        reasons.append('pdd_law')
    if cut_ratio > 1:
        reasons.append('cut_flow')
    return dict(valid=not reasons, reason=';'.join(reasons), warning=res['warning'],
                S=S, over_delivery=over, cont_rel=float(cont), cont_ratio=float(cont_ratio), energy_max_m=energy_max, pdd_max=float(p_res[dn].max(initial=0.0)),
                unfed_supply=unfed_supply, neg_supply=float(np.minimum(q[dn], 0).sum()),
                energy_ratio=energy_ratio, pdd_ratio=pdd_ratio, cut_flow=cut_flow, cut_ratio=float(cut_ratio),
                sink_inflow=sink_inflow, s_node=np.where(dn, np.minimum(q, net.demand), 0.0))
