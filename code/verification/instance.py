"""Problem instances: reads the text format of ../../instances/instances.txt and derives the parameters of the model (Section 3).

Node 0 is the depot; the customer of order j (0, 1, ...) is node j + 1."""
import math


class Instance:
    def __init__(self, params, ident, S, M, J, V, q, x, y, rho, nu, L_max=None, setup=None):
        self.params, self.id, self.S, self.M, self.J, self.V = params, ident, S, M, J, V
        self.q, self.rho, self.nu = q, rho, nu
        self.Q = int(params['Q_CAP'])
        self.L_max = L_max or int(params['L_MAX'])
        self.l_min = [min(int(params['L_MIN']), v) for v in q]
        self.c_setup = params['KAPPA']                 # cost of a minute of setup
        self.c_tr, self.F, self.c_h = params['C_TR'], params['F_TRIP'], params['C_H']
        self.psi_y = [params['LOAD_RATE'] * v for v in q]
        self.psi_b = [params['UNLOAD_RATE'] * v for v in q]
        self.xy = [(params['DEPOT_X'], params['DEPOT_Y']), *zip(x, y)]
        d = [[math.sqrt((a - c) * (a - c) + (b - e) * (b - e)) for c, e in self.xy] for a, b in self.xy]
        self.t = [[v / params['SPEED'] for v in row] for row in d]
        self.cd = [[v * params['C_D'] for v in row] for row in d]
        self.p = [[1.0 / (rho[s] * nu[s][m]) for m in range(M)] for s in range(S)]
        self.gamma = [[(params['KAPPA'] * self.p[s][m]) * (nu[s][m] * nu[s][m]) for m in range(M)] for s in range(S)]
        # setup[l][j][s][m]: from order l to order j; row l = J is the first setup of a machine
        self.setup = setup or [[[[params['SETUP']] * M for _ in range(S)] for _ in range(J)] for _ in range(J + 1)]

    def variant(self, L_max, setup):
        """The same instance with another largest number of sub-lots and other setup times."""
        return Instance(self.params, self.id, self.S, self.M, self.J, self.V, self.q, *zip(*self.xy[1:]), self.rho, self.nu, L_max, setup)


def load_instances(path, kind):
    """Instances of one set ('main' or 'calibration') of the file."""
    params, out, b = {}, [], {}
    with open(path, encoding='ascii') as f:
        for line in f:
            key, *v = line.split() or ['#']
            if key == 'param':
                params[v[0]] = float(v[1])
            elif key == 'instance':
                b = dict(set=v[0], size=list(map(int, v[1:6])))
            elif key == 'q':
                b['q'] = list(map(int, v))
            elif key in ('x', 'y', 'rho', 'nu'):
                b[key] = list(map(float, v))
            elif key == 'end' and b['set'] == kind:
                M = b['size'][2]
                out.append(Instance(params, *b['size'], b['q'], b['x'], b['y'], b['rho'], [b['nu'][i:i + M] for i in range(0, len(b['nu']), M)]))
    return out
