"""Entorno simulado de seguimiento clínico de pacientes con cirrosis.

El agente es un "gestor de seguimiento" que cada mes decide qué hacer con un paciente cuyo estadio
real está oculto y puede progresar. Los parámetros clínicos se calibran con el dataset
(mortalidad mensual y frecuencia de edema por estadio) y con el desempeño del KNN (matriz de confusión).

Estado observado (48 estados discretos):
    k  : último estadio conocido (1, 2, 3)
    c  : 1 si ese estadio está confirmado (ingreso, evaluación completa o especialista), 0 si es estimado por laboratorio
    m  : tiempo desde la última evaluación (0: 0-2 meses, 1: 3-5, 2: 6-11, 3: >=12)
    a  : señal de alarma este mes (edema nuevo) 0/1
Acciones:
    0  OBSERVAR       control clínico rutinario, sin pruebas
    1  LABORATORIO    perfil hepático; estima el estadio con la exactitud del KNN (ruidoso)
    2  EVAL_COMPLETA  ecografía/elastografía/biopsia; revela el estadio real (caro)
    3  DERIVAR        derivar a hepatología (tratamiento de cirrosis avanzada / lista de trasplante)
"""
import numpy as np

ACTIONS = ["Observar", "Laboratorio", "Evaluación completa", "Derivar a hepatología"]
M_BUCKETS = ["0-2 m", "3-5 m", "6-11 m", "≥12 m"]


def months_to_bucket(months):
    if months <= 2:
        return 0
    if months <= 5:
        return 1
    if months <= 11:
        return 2
    return 3


class CirrhosisFollowUpEnv:
    def __init__(self, death_hazard, alarm_prob, lab_confusion, initial_stage_probs,
                 progression=(0.03, 0.04), max_months=36, rewards=None, seed=None):
        """
        death_hazard        : prob. mensual de descompensación grave/muerte por estadio {1,2,3}
        alarm_prob          : prob. mensual de señal de alarma (edema) por estadio
        lab_confusion       : matriz 3x3 normalizada por fila P(estadio estimado | estadio real) (KNN)
        initial_stage_probs : distribución inicial de estadios
        progression         : prob. mensual de pasar 1->2 y 2->3 (supuesto clínico)
        """
        self.h = {s: death_hazard[s] for s in (1, 2, 3)}
        self.p_alarm = {s: alarm_prob[s] for s in (1, 2, 3)}
        self.lab_cm = np.asarray(lab_confusion, dtype=float)
        self.p0 = np.asarray(initial_stage_probs, dtype=float)
        self.p_prog = {1: progression[0], 2: progression[1], 3: 0.0}
        self.max_months = max_months
        self.R = dict(cost_lab=-1.0, cost_full=-4.0, cost_refer=-6.0, refer_ok=25.0, refer_wrong=-10.0,
                      detect_progression=5.0, untreated_stage3=-1.5, event=-60.0, survive=10.0)
        if rewards:
            self.R.update(rewards)
        self.rng = np.random.default_rng(seed)
        self.n_states = 3 * 2 * 4 * 2
        self.n_actions = len(ACTIONS)

    # ---------- utilidades ----------
    @staticmethod
    def encode(k, c, m, a):
        return (((k - 1) * 2 + c) * 4 + m) * 2 + a

    @staticmethod
    def decode(s):
        a = s % 2
        m = (s // 2) % 4
        c = (s // 8) % 2
        k = s // 16 + 1
        return k, c, m, a

    def _obs(self):
        return self.encode(self.k, self.confirmed, months_to_bucket(self.months_since_eval), self.alarm)

    # ---------- API tipo Gym ----------
    def reset(self):
        self.S = int(self.rng.choice([1, 2, 3], p=self.p0))   # estadio real (oculto)
        self.k = self.S                                       # se conoce el estadio al ingreso
        self.confirmed = 1
        self.months_since_eval = 0
        self.t = 0
        self.alarm = 0
        self.n_wrong = 0
        return self._obs()

    def step(self, action):
        R, r, done = self.R, 0.0, False
        info = {"evento": None}
        # 1) efecto de la acción
        if action == 1:                                       # laboratorio (estimación ruidosa tipo KNN)
            r += R["cost_lab"]
            est = int(self.rng.choice([1, 2, 3], p=self.lab_cm[self.S - 1]))
            if est > self.k and self.S > self.k:
                r += R["detect_progression"]
            self.k, self.confirmed, self.months_since_eval = est, 0, 0
        elif action == 2:                                     # evaluación completa (exacta)
            r += R["cost_full"]
            if self.S > self.k:
                r += R["detect_progression"]
            self.k, self.confirmed, self.months_since_eval = self.S, 1, 0
        elif action == 3:                                     # derivar
            r += R["cost_refer"]
            if self.S == 3:
                r += R["refer_ok"]
                info["evento"] = "derivado_correcto"
                return self._obs(), r, True, info
            r += R["refer_wrong"]                             # el especialista confirma el estadio real
            self.n_wrong += 1
            self.k, self.confirmed, self.months_since_eval = self.S, 1, 0

        # 2) evolución del paciente durante el mes
        self.t += 1
        self.months_since_eval += 1
        if self.rng.random() < self.p_prog[self.S]:
            self.S += 1
        if self.S == 3:
            r += R["untreated_stage3"]                        # cada mes en estadio 3 sin derivar = retraso terapéutico
        if self.rng.random() < self.h[self.S]:
            r += R["event"]
            info["evento"] = "descompensacion"
            return self._obs(), r, True, info
        self.alarm = int(self.rng.random() < self.p_alarm[self.S])
        if self.t >= self.max_months:
            r += R["survive"] if self.S < 3 else 0.0
            info["evento"] = "fin_seguimiento"
            done = True
        return self._obs(), r, done, info


def epsilon_greedy(Q, s, eps, rng):
    if rng.random() < eps:
        return int(rng.integers(Q.shape[1]))
    q = Q[s]
    return int(rng.choice(np.flatnonzero(q == q.max())))


def train_sarsa(env, episodes=50000, alpha=0.1, gamma=0.95, eps_start=1.0, eps_end=0.05,
                eps_decay_frac=0.6, alpha_end=None, seed=0, snapshots=()):
    """SARSA tabular (on-policy, TD(0)).

    Regla de actualización:  Q(s,a) <- Q(s,a) + α [ r + γ Q(s',a') - Q(s,a) ]
    donde a' es la acción que la MISMA política ε-greedy elige en s'.
    ε decae linealmente de eps_start a eps_end durante el primer `eps_decay_frac` de los episodios.
    Si `alpha_end` no es None, α decae linealmente de `alpha` a `alpha_end` a lo largo de todo el entrenamiento
    (condición de Robbins-Monro: pasos grandes al inicio para aprender rápido y pequeños al final para estabilizar Q).
    `snapshots`: episodios en los que se guarda una copia de la tabla Q (para ver la evolución).
    """
    rng = np.random.default_rng(seed)
    Q = np.zeros((env.n_states, env.n_actions))
    visits = np.zeros_like(Q)
    hist = {"reward": [], "length": [], "epsilon": [], "evento": [], "deriv_innecesaria": [],
            "acciones": [], "alpha": [], "snapshots": {}}
    decay_eps = int(episodes * eps_decay_frac)
    for ep in range(episodes):
        eps = max(eps_end, eps_start - (eps_start - eps_end) * ep / decay_eps)
        lr = alpha if alpha_end is None else alpha + (alpha_end - alpha) * ep / episodes
        s = env.reset()
        a = epsilon_greedy(Q, s, eps, rng)
        total, steps, done = 0.0, 0, False
        acc = np.zeros(env.n_actions)
        while not done:
            s2, r, done, info = env.step(a)
            a2 = epsilon_greedy(Q, s2, eps, rng)
            target = r if done else r + gamma * Q[s2, a2]
            Q[s, a] += lr * (target - Q[s, a])
            visits[s, a] += 1
            acc[a] += 1
            s, a = s2, a2
            total += r
            steps += 1
        hist["reward"].append(total)
        hist["length"].append(steps)
        hist["epsilon"].append(eps)
        hist["alpha"].append(lr)
        hist["evento"].append(info["evento"])
        hist["deriv_innecesaria"].append(env.n_wrong > 0)
        hist["acciones"].append(acc)
        if ep + 1 in snapshots:
            hist["snapshots"][ep + 1] = Q.copy()
    hist["visitas"] = visits
    return Q, hist


def evaluate_policy(env, policy, episodes=3000):
    """policy: función estado -> acción. Devuelve recompensa media y tasas de desenlace."""
    rewards, eventos, wrong, acciones = [], [], [], np.zeros(env.n_actions)
    for _ in range(episodes):
        s, done, total = env.reset(), False, 0.0
        while not done:
            a = policy(s)
            acciones[a] += 1
            s, r, done, info = env.step(a)
            total += r
        rewards.append(total)
        eventos.append(info["evento"])
        wrong.append(env.n_wrong > 0)
    ev = {e: eventos.count(e) / episodes for e in ["derivado_correcto", "descompensacion", "fin_seguimiento"]}
    ev["con_derivacion_innecesaria"] = float(np.mean(wrong))
    return {"reward_mean": float(np.mean(rewards)), "reward_std": float(np.std(rewards)), **ev,
            "uso_acciones": (acciones / acciones.sum()).tolist()}
