"""Регрессионные тесты boxscreen 0.2.1 на контрпримерах третьего аудита (без wdncrit и EPANET).
Запуск: python -m pytest -q tests/test_boxscreen.py  (из папки с boxscreen.py)"""
import os, sys, math, subprocess
from types import SimpleNamespace
import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import boxscreen as B


def toy(edges, demand, sources):
    """Сеть-игрушка: неориентированные трубы, структурная потеря = доля потребления, отрезанная от источников."""
    u = np.array([a for a, _ in edges]); v = np.array([b for _, b in edges]); n = len(demand)
    net = SimpleNamespace(u=u, v=v, active=np.ones(len(edges), bool), source=np.array(sources),
                          link_ids=[f'{a}-{b}' for a, b in edges], failable_pipes=lambda: np.arange(len(edges)))
    D = float(sum(demand))

    def loss(closed):
        closed = set(int(i) for i in closed); seen = set(sources); stack = list(sources)
        while stack:
            x = stack.pop()
            for i, (a, b) in enumerate(edges):
                if i in closed:
                    continue
                for p, q in ((a, b), (b, a)):
                    if p == x and q not in seen:
                        seen.add(q); stack.append(q)
        return sum(demand[k] for k in range(n) if k not in seen) / D
    f = SimpleNamespace(kind='structural', delta0=0.0)
    return net, (lambda closed: loss(closed)), f


class StructLoss:
    def __init__(self, fn):
        self.fn = fn; self.kind = 'structural'; self.delta0 = 0.0

    def __call__(self, closed):
        return self.fn(closed)


def run(edges, demand, sources, box, tau, eps, rule):
    net, fn, _ = toy(edges, demand, sources); L = StructLoss(fn)
    summ, rows = B.screen(net, L, L, np.array(box), tau, eps, rule)
    return {r['link_id']: r['status'] for r in rows}, summ


# контрпример 1: источник s=0, трубы s–a и s–c, доли спроса a = 0.99, c = 0.01; коробки {s,a} и {c}; tau = 0.05
EX1 = dict(edges=[(0, 1), (0, 2)], demand=[0.0, 0.99, 0.01], sources=[0], box=[0, 0, 1], tau=0.05)


def test_iso_any_misses_critical_pipe_in_source_box():
    st, _ = run(**EX1, eps=0.0, rule='iso_any')
    assert st['0-1'] == 'skipped_by_box'          # критичная труба s–a (потеря 0.99) пропущена
    assert 'нет гарантии' in B.guarantee('structural', 'iso_any', 0.0)


@pytest.mark.parametrize('rule', ['bnd', 'basic'])
def test_bnd_basic_keep_critical_pipe(rule):
    st, _ = run(**EX1, eps=0.0, rule=rule)
    assert st['0-1'] == 'critical'
    assert B.guarantee('structural', rule, 0.0).startswith('доказано')


# контрпример 2: труба с потерей 0.06 при tau = 0.05; отрицательный eps = -0.02 отсеял бы её коробку
EX2 = dict(edges=[(0, 1), (0, 2)], demand=[0.0, 0.94, 0.06], sources=[0], box=[0, 0, 1], tau=0.05)


def test_negative_eps_rejected():
    with pytest.raises(ValueError):
        run(**EX2, eps=-0.02, rule='bnd')


def test_eps_zero_keeps_pipe_with_loss_006():
    st, _ = run(**EX2, eps=0.0, rule='bnd')
    assert st['0-2'] == 'critical'


@pytest.mark.parametrize('tau,eps,r,preq', [(0.0, 0.0, None, None), (1.0, 0.0, None, None), (float('nan'), 0.0, None, None),
                                            (0.05, float('nan'), None, None), (0.05, float('inf'), None, None),
                                            (0.05, 0.0, 0, None), (0.05, 0.0, -1, None), (0.05, 0.0, 2.5, None),
                                            (0.05, 0.0, None, 0.0), (0.05, 0.0, None, float('nan'))])
def test_check_params_rejects(tau, eps, r, preq):
    with pytest.raises(ValueError):
        B.check_params(tau, eps, 'bnd', r, preq)


def test_check_params_accepts():
    B.check_params(0.05, 0.0, 'bnd', 2, 20.0); B.check_params(0.01, 0.002, 'iso_any', None, None)


@pytest.mark.parametrize('args', [['--eps', '-0.02'], ['--eps', 'nan'], ['--tau', '0'], ['--tau', '1.5'], ['--r', '0'], ['--r', 'x'], ['--r', '2.5']])
def test_cli_rejects_bad_parameters(args):
    p = subprocess.run([sys.executable, os.path.join(os.path.dirname(B.__file__), 'boxscreen.py'), 'none.inp', '--loss', 'structural', *args],
                       capture_output=True, text=True)
    assert p.returncode == 2 and 'error' in p.stderr


# контрпример рецензии 16.12.2026 (B1) к распространению оценки утверждения 4.5 на правило с отсевом границы:
# s=0 источник, a=1 спрос 1, z=2 спрос 0; трубы s–a, s–z, a–z; коробки K0={s,a}, K1={z}; m=3, tau=0.1, alpha=1
EXB1 = dict(edges=[(0, 1), (0, 2), (1, 2)], demand=[0.0, 1.0, 0.0], sources=[0], box=[0, 0, 1], tau=0.1)


def test_b1_counterexample_boundary_variant():
    m, tau, alpha = 3, 0.1, 1.0
    st, s = run(**EXB1, eps=0.0, rule='bnd')
    assert st == {'0-1': 'not_critical', '0-2': 'skipped_by_box', '1-2': 'skipped_by_box'}
    assert s['isolations'] == 1 and s['cost'] == 2 and math.isclose(s['savings'], 1 / 3)
    old_bound = max(0.0, 1 - alpha / (m * tau))           # прежняя запись для варианта с отсевом границы: 0
    assert s['savings'] > old_bound                         # оценка нарушена: прежнее распространение неверно
    # исправленная оценка требует mu(K) >= alpha |E_p^+(K)| / m с учётом приписанных граничных труб;
    # для K1: |E_p^+| = 2, mu = 0 < 2/3 — предпосылка не выполнена, противоречия нет
    assert 0.0 < alpha * 2 / m
    # базовое правило: граничные трубы считаются, оценка (1 - alpha/(m tau))_+ (1 - |dK ∩ E_p|/m) = 0 выполнена
    st_b, s_b = run(**EXB1, eps=0.0, rule='basic')
    assert s_b['cost'] == 4 and s_b['savings'] <= max(0.0, 1 - alpha / (m * tau)) * (1 - 2 / m) + 1e-12
