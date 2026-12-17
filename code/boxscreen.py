"""Box-based screening of pipe failures: structural guarantees and hydraulic exploration.

Structural guarantees apply only to source-free boxes and basic/bnd rules.
Hydraulic skipped_by_box is an uncomputed scenario, not a safety certificate.
The article experiments and the CLI default use eps=0; a positive reserve is
an optional sensitivity parameter and provides no hydraulic completeness guarantee.
INP loading uses the bundled wdncrit 0.4.1 and optional WNTR/EPANET dependencies.
"""
import argparse, json, os, sys, time, warnings
from collections import deque
import numpy as np
if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')
    sys.stderr.reconfigure(encoding='utf-8')
warnings.filterwarnings('ignore')
TOL = 1e-12
VERSION = '0.3.0'


def undirected_adj(net):
    adj = [[] for _ in range(net.n)]
    for k in range(net.m):
        if net.active[k] and net.u[k] != net.v[k]:
            adj[net.u[k]].append(int(net.v[k])); adj[net.v[k]].append(int(net.u[k]))
    return adj


def memb(adj, r):
    """MEMB (Song et al. 2007): шары радиуса r (диаметр коробки не больше 2r); номер коробки для каждого узла."""
    import heapq
    n = len(adj)
    def ball(s):
        dist = {s: 0}; dq = deque([s])
        while dq:
            x = dq.popleft()
            if dist[x] == r:
                continue
            for y in adj[x]:
                if y not in dist:
                    dist[y] = dist[x] + 1; dq.append(y)
        return list(dist)
    balls = [ball(s) for s in range(n)]; members = [[] for _ in range(n)]
    for p, b in enumerate(balls):
        for x in b:
            members[x].append(p)
    mass = np.array([len(b) for b in balls]); covered = np.zeros(n, bool); centre = np.zeros(n, bool); box = -np.ones(n, int)
    heap = [(-mass[p], p) for p in range(n)]; heapq.heapify(heap); nb = 0
    while not covered.all():
        while True:
            negm, p = heapq.heappop(heap)
            if not centre[p] and -negm == mass[p]:
                break
        centre[p] = True
        newly = [x for x in balls[p] if not covered[x]]
        if not covered[p]:
            newly = list(set(newly) | {p})
        for x in newly:
            covered[x] = True; box[x] = nb
            for q in members[x]:
                mass[q] -= 1
                if not centre[q]:
                    heapq.heappush(heap, (-mass[q], q))
        if box[p] < 0:
            box[p] = nb
        nb += 1
    return box


class Loss:
    """Потеря при закрытии множества связей: structural (смешанный граф) или hydraulic (PDD через wdncrit)."""
    def __init__(self, net, kind, preq):
        from wdncrit import hydraulics as Hy, topo as T
        from wdncrit.n1 import _choose_solver, PEXP
        self.net, self.kind, self.T, self.Hy, self.preq, self.PEXP = net, kind, T, Hy, preq, PEXP
        self.phi0 = T.phi_T(net); self.calls = 0; self.delta0 = 0.0
        if kind == 'hydraulic':
            self.sol, base, self.acc = _choose_solver(net, preq=preq, pmin=0.0); self.S0 = base['S']
            self.delta0 = max(0.0, 1.0 - self.S0 / net.D_tot)

    def __call__(self, closed):
        closed = [int(k) for k in closed]; self.calls += 1
        if self.kind == 'structural':
            return self.phi0 - self.T.phi_T(self.net, closed)
        ch = self.Hy.check(self.net, self.sol.run(closed), self.T.fed_mask(self.net, closed), pmin=0.0, preq=self.preq, pexp=self.PEXP)
        return (self.S0 - ch['S']) / self.net.D_tot if ch['valid'] else np.nan

    def close(self):
        if self.kind == 'hydraulic':
            self.sol.close()


RULES = ('bnd', 'basic', 'iso_any')


def check_params(tau, eps, rule, r=None, preq=None):
    """Проверка параметров; ValueError при недопустимых значениях."""
    import math
    if not isinstance(tau, (int, float)) or not math.isfinite(tau) or not 0 < tau < 1:
        raise ValueError(f'tau должно быть конечным числом в (0, 1), получено {tau!r}')
    if not isinstance(eps, (int, float)) or not math.isfinite(eps) or eps < 0:
        raise ValueError(f'eps должно быть конечным и >= 0, получено {eps!r}')
    if rule not in RULES:
        raise ValueError(f'правило {rule!r} не из {RULES}')
    if r is not None and (isinstance(r, bool) or not isinstance(r, (int, np.integer)) or r < 1):
        raise ValueError(f'радиус должен быть целым >= 1, получено {r!r}')
    if preq is not None and (not isinstance(preq, (int, float)) or not math.isfinite(preq) or preq <= 0):
        raise ValueError(f'preq должно быть конечным и > 0, получено {preq!r}')


def guarantee(loss_kind, rule, eps):
    """Что гарантирует статус skipped_by_box при данных настройках."""
    if loss_kind == 'structural' and rule in ('bnd', 'basic') and eps >= 0:
        return 'доказано: пропусков нет (структурная потеря, правило ' + rule + ', eps >= 0)'
    if loss_kind == 'structural':
        return 'нет гарантии: iso_any отсеивает и коробки с источником, критичная труба может получить skipped_by_box'
    return 'нет гарантии: трубы skipped_by_box гидравлически не считались; unknown_invalid — потеря неизвестна; см. article.pdf, раздел «Ограничения и воспроизведение»'


def screen(net, loss, struct, box, tau, eps, rule, phi=None):
    """struct — структурная потеря (для сертификата); phi — заранее посчитанные структурные потери труб (или None)."""
    check_params(tau, eps, rule)
    pipes = list(net.failable_pipes()); NB = int(box.max() + 1)
    bu, bv = box[net.u], box[net.v]; inter = net.active & (bu != bv)
    src = np.zeros(NB, bool); src[box[net.source]] = True
    if phi is None:
        phi = {e: struct([e]) for e in pipes}
    cert = set()
    if loss.kind == 'hydraulic':
        cert = {e for e in pipes if phi[e] >= tau + loss.delta0 - TOL}
    iso = {}
    for K in range(NB):
        if src[K] and rule != 'iso_any':
            continue
        closed = np.where(inter & ((bu == K) | (bv == K)))[0]
        iso[K] = loss(closed) if len(closed) else 0.0
    drop = {K for K, c in iso.items() if np.isfinite(c) and c < tau - eps - TOL}
    status, val = {}, {}
    for e in pipes:
        if not inter[e]:
            skipped = bu[e] in drop
        elif rule == 'bnd':
            skipped = bu[e] in drop or bv[e] in drop
        else:
            skipped = False
        if e in cert:
            status[e] = 'critical_certified'
        elif skipped:
            status[e] = 'skipped_by_box'
        else:
            v = loss([e]); val[e] = v
            status[e] = 'unknown_invalid' if not np.isfinite(v) else ('critical' if v >= tau - TOL else 'not_critical')
    n_eval = len(val)
    cnt = {s: sum(1 for x in status.values() if x == s) for s in
           ('critical_certified', 'critical', 'not_critical', 'unknown_invalid', 'skipped_by_box')}
    summ = dict(boxes=NB, boxes_with_source=int(src.sum()), isolations=len(iso), dropped_boxes=len(drop),
                invalid_isolations=int(sum(1 for c in iso.values() if not np.isfinite(c))),
                pipe_scenarios=n_eval, cost=len(iso) + n_eval, pipes=len(pipes), savings=1 - (len(iso) + n_eval) / len(pipes),
                status_counts=cnt, unknown_invalid_ids=[net.link_ids[e] for e in pipes if status[e] == 'unknown_invalid'])
    rows = [dict(link_id=net.link_ids[e], status=status[e], loss=val.get(e, np.nan), phi_struct=phi[e],
                 box=int(bu[e]) if not inter[e] else f'{bu[e]}|{bv[e]}',
                 box_isolation=iso.get(bu[e], np.nan) if not inter[e] else min(iso.get(bu[e], np.inf), iso.get(bv[e], np.inf)))
            for e in pipes]
    return summ, rows


def mtau_radius(m, tau, kind):
    if kind == 'hydraulic':
        return 2 if m * tau < 100 else 4
    return 1 if m * tau < 20 else 2


def main():
    ap = argparse.ArgumentParser(description='Отсев отказов труб по коробкам (N−1)')
    ap.add_argument('inp'); ap.add_argument('--tau', type=float, default=0.05)
    ap.add_argument('--loss', choices=['structural', 'hydraulic'], default='hydraulic')
    ap.add_argument('--preq', type=float, default=20.0); ap.add_argument('--eps', type=float, default=None,
                    help='запас: коробка отсеивается при потере изоляции < tau - eps (по умолчанию 0 для обеих потерь; гидравлической гарантии нет)')
    ap.add_argument('--rule', choices=['bnd', 'basic', 'iso_any'], default='bnd')
    ap.add_argument('--r', default='mtau', help="'mtau' (по умолчанию), 'auto' или число")
    ap.add_argument('--wdncrit', default=os.environ.get('WDNCRIT', os.path.join(os.path.dirname(os.path.abspath(__file__)), 'vendor')))
    ap.add_argument('--out', default=None)
    a = ap.parse_args()
    rule = a.rule
    eps = a.eps if a.eps is not None else 0.0
    if a.r in ('mtau', 'auto'):
        r_fixed = None
    else:
        try:
            r_fixed = int(a.r)
        except ValueError:
            ap.error(f"--r: ожидается 'mtau', 'auto' или целое >= 1, получено {a.r!r}")
        if str(r_fixed) != a.r.strip():
            ap.error(f"--r: ожидается целое >= 1, получено {a.r!r}")
    try:
        check_params(a.tau, eps, rule, r_fixed, a.preq if a.loss == 'hydraulic' else None)
    except ValueError as err:
        ap.error(str(err))
    sys.path.insert(0, os.path.abspath(a.wdncrit))
    import wdncrit
    from wdncrit import model as M
    net = M.load_net(a.inp); adj = undirected_adj(net); t0 = time.time()
    st = Loss(net, 'structural', a.preq); pipes = list(net.failable_pipes())
    phi = {e: st([e]) for e in pipes}
    if a.r == 'auto':
        best = None
        for r in (1, 2, 3, 4, 6, 8):
            s, _ = screen(net, st, st, memb(adj, r), a.tau, 0.0, rule, phi)
            if best is None or s['cost'] < best[1]:
                best = (r, s['cost'])
        r = best[0]
    elif a.r == 'mtau':
        r = mtau_radius(len(pipes), a.tau, a.loss)
    else:
        r = r_fixed
    loss = st if a.loss == 'structural' else Loss(net, a.loss, a.preq)
    summ, rows = screen(net, loss, st, memb(adj, r), a.tau, eps, rule, phi)
    loss.close()
    summ.update(network=net.name, loss=a.loss, preq=a.preq if a.loss == 'hydraulic' else None, tau=a.tau, eps=eps, tol=TOL,
                rule=rule, r=r, r_mode=a.r, delta0=getattr(loss, 'delta0', 0.0), seconds=round(time.time() - t0, 1),
                boxscreen_version=VERSION, wdncrit_version=getattr(wdncrit, '__version__', '?'),
                guarantee=guarantee(a.loss, rule, eps))
    out = a.out or os.path.splitext(os.path.basename(a.inp))[0] + f'_boxscreen_tau{a.tau}'
    import csv
    with open(out + '_pipes.csv', 'w', encoding='utf-8', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    with open(out + '_critical.csv', 'w', encoding='utf-8') as f:
        f.write('link_id,status,loss,phi_struct\n')
        for x in sorted((x for x in rows if x['status'].startswith('critical')), key=lambda x: -(x['loss'] if np.isfinite(x['loss']) else x['phi_struct'])):
            f.write(f"{x['link_id']},{x['status']},{x['loss']:.6g},{x['phi_struct']:.6g}\n")
    json.dump(summ, open(out + '_summary.json', 'w', encoding='utf-8'), ensure_ascii=False, indent=1, default=float)
    print(json.dumps({k: v for k, v in summ.items() if k != 'unknown_invalid_ids'}, ensure_ascii=False, indent=1, default=float))


if __name__ == '__main__':
    main()
