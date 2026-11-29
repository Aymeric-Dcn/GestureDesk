"""One Euro filter: smooths the cursor without adding lag during fast movements.

Ref.: Casiez, Roussel, Vogel — "1€ Filter" (CHI 2012).
- low min_cutoff -> very steady cursor when still (less jitter)
- high beta      -> less lag during fast movements
"""
import math


class _LowPass:
    def __init__(self):
        self.y = None

    def __call__(self, x, alpha):
        self.y = x if self.y is None else alpha * x + (1 - alpha) * self.y
        return self.y


class OneEuro:
    def __init__(self, min_cutoff=1.0, beta=0.02, d_cutoff=1.0):
        self.min_cutoff, self.beta, self.d_cutoff = min_cutoff, beta, d_cutoff
        self._x, self._dx = _LowPass(), _LowPass()
        self._t = None
        self._prev = None

    @staticmethod
    def _alpha(cutoff, dt):
        tau = 1.0 / (2 * math.pi * cutoff)
        return 1.0 / (1.0 + tau / dt)

    def reset(self):
        self.__init__(self.min_cutoff, self.beta, self.d_cutoff)

    def __call__(self, x, t):
        if self._t is None:
            self._t, self._prev = t, x
            self._dx(0.0, 1.0)
            return self._x(x, 1.0)
        dt = max(t - self._t, 1e-6)
        self._t = t
        dx = self._dx((x - self._prev) / dt, self._alpha(self.d_cutoff, dt))
        self._prev = x
        cutoff = self.min_cutoff + self.beta * abs(dx)
        return self._x(x, self._alpha(cutoff, dt))


class OneEuro2D:
    def __init__(self, **kw):
        self.fx, self.fy = OneEuro(**kw), OneEuro(**kw)

    def reset(self):
        self.fx.reset()
        self.fy.reset()

    def __call__(self, x, y, t):
        return self.fx(x, t), self.fy(y, t)
