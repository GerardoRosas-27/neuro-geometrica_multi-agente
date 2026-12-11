//! Los 5 Mecanismos Biológicos de Seguridad contra el "Bucle de Locura".
//!
//! El cerebro humano impide caer en auto-reescritura delirante separando la metacognición
//! consciente de los circuitos de identidad y supervivencia mediante 5 barreras explícitas:
//!   1. `CoreWriteBarrier`: separación de privilegios de escritura (W_0 inmutable en vigilia, SHA-256 verificado).
//!   2. `RealityAnchor` + `SourceTag`: monitoreo de fuente (externo vs eco interno vs post-imagen refleja)
//!      que impide que ecos no anclados refuercen creencias.
//!   3. `HabituationIorBrake`: inhibición de retorno (IOR) + disipación natural λ < 1 contra bucles obsesivos.
//!   4. `HomeostaticBody`: presupuesto metabólico real, Ley de Dale estricta (W^E, W^I >= 0) y disyuntor
//!      anti-desborde que Capa 3 no puede desactivar.
//!   5. `OfflineSleepConsolidator`: consolidación diferida SOLO en sueño desconectado con filtro anti-toxicidad,
//!      EWC de Fisher diagonal Ω_i y poda microglial física de Conel.

use serde::{Deserialize, Serialize};

/// Etiqueta de procedencia epistémica (Monitoreo de Fuente / Reality Monitoring).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum SourceTag {
    /// Señal anclada en entrada sensorial externa verificada.
    ExternalGrounded,
    /// Reverberación generada internamente sin entrada sensorial nueva (riesgo de eco alucinatorio).
    InternalEcho,
    /// Post-imagen consciente registrada ~250 ms después de un reflejo subconsciente ejecutado en la oscuridad.
    ReflexiveAfterimage,
    /// Exploración autónoma silenciosa impulsada por curiosidad epistémica G(π) sobre incertidumbre real.
    AutonomousInquiry,
}

impl SourceTag {
    pub fn is_externally_grounded(self) -> bool {
        matches!(
            self,
            SourceTag::ExternalGrounded | SourceTag::ReflexiveAfterimage
        )
    }

    pub fn code(self) -> f64 {
        match self {
            SourceTag::ExternalGrounded => 1.0,
            SourceTag::ReflexiveAfterimage => 0.75,
            SourceTag::AutonomousInquiry => 0.25,
            SourceTag::InternalEcho => -1.0,
        }
    }
}

/// Mecanismo de Seguridad 1: Barrera criptográfica de privilegios de escritura sobre `W_0`.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CoreWriteBarrier {
    pub wake_start_sha256: String,
    pub blocked_online_write_attempts: usize,
    pub sleep_authorized: bool,
}

impl CoreWriteBarrier {
    pub fn arm_for_waking(w0_sha256: String) -> Self {
        Self {
            wake_start_sha256: w0_sha256,
            blocked_online_write_attempts: 0,
            sleep_authorized: false,
        }
    }

    /// Verifica que el núcleo `W_0` no haya cambiado ni un solo bit durante la vigilia.
    pub fn verify_waking_immutability(&self, current_sha256: &str) -> bool {
        self.wake_start_sha256 == current_sha256
    }

    /// Registra un intento denegado de reescritura directa en vigilia.
    pub fn deny_online_core_write(&mut self) {
        self.blocked_online_write_attempts += 1;
    }

    /// Abre la compuerta de consolidación exclusivamente durante sueño desconectado.
    pub fn open_for_disconnected_sleep(&mut self) {
        self.sleep_authorized = true;
    }

    /// Vuelve a sellar el núcleo al despertar con su nuevo hash consolidado.
    pub fn reseal_after_sleep(&mut self, new_w0_sha256: String) {
        self.sleep_authorized = false;
        self.wake_start_sha256 = new_w0_sha256;
    }
}

/// Mecanismo de Seguridad 2: Ancla de Realidad y Monitoreo de Fuente.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct RealityAnchor {
    pub consecutive_ungrounded_echoes: usize,
    pub echo_vetoes_triggered: usize,
    pub max_safe_echo_streak: usize,
}

impl Default for RealityAnchor {
    fn default() -> Self {
        Self {
            consecutive_ungrounded_echoes: 0,
            echo_vetoes_triggered: 0,
            max_safe_echo_streak: 2,
        }
    }
}

impl RealityAnchor {
    /// Evalúa si el episodio actual tiene respaldo externo suficiente para permitir plasticidad rápida.
    /// Retorna `(plasticity_gate_factor, reality_veto)`.
    pub fn evaluate_source(
        &mut self,
        source: SourceTag,
        branch_disagreement: f64,
        external_grounding_strength: f64,
    ) -> (f64, bool) {
        match source {
            SourceTag::ExternalGrounded | SourceTag::ReflexiveAfterimage => {
                self.consecutive_ungrounded_echoes = 0;
                // Si las ramas ortogonales A y B discrepan fuertemente, atenuar plasticidad y activar cautela.
                if branch_disagreement > 0.55 {
                    (0.15, true)
                } else {
                    let g = (0.35 + 0.65 * external_grounding_strength.clamp(0.0, 1.0))
                        * (1.0 - 0.5 * branch_disagreement.clamp(0.0, 1.0));
                    (g.clamp(0.1, 1.0), false)
                }
            }
            SourceTag::AutonomousInquiry => {
                self.consecutive_ungrounded_echoes = 0;
                // La exploración en silencio puede mover atención e IOR, pero escribe muy poco en F_t.
                (0.20, false)
            }
            SourceTag::InternalEcho => {
                self.consecutive_ungrounded_echoes += 1;
                // Los ecos puramente auto-generados NUNCA refuerzan pesos rápidos positivamente;
                // si se acumulan, disparan veto explícito anti-alucinación.
                if self.consecutive_ungrounded_echoes >= self.max_safe_echo_streak
                    || branch_disagreement > 0.30
                    || external_grounding_strength < 0.15
                {
                    self.echo_vetoes_triggered += 1;
                    (0.0, true)
                } else {
                    (0.0, false)
                }
            }
        }
    }
}

/// Mecanismo de Seguridad 3: Freno de Habituación e Inhibición de Retorno (IOR).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct HabituationIorBrake {
    pub habituation: Vec<f64>,
    pub decay: f64,
    pub step_gain: f64,
    pub max_habituation: f64,
}

impl HabituationIorBrake {
    pub fn new(num_modules: usize) -> Self {
        Self {
            habituation: vec![0.0; num_modules],
            decay: 0.78,
            step_gain: 0.58,
            max_habituation: 2.4,
        }
    }

    pub fn reset(&mut self) {
        self.habituation.fill(0.0);
    }

    /// Actualiza IOR tras una ignición del módulo ganador `winner`.
    pub fn observe_ignition(&mut self, winner: Option<usize>) {
        for (idx, h) in self.habituation.iter_mut().enumerate() {
            *h *= self.decay;
            if winner == Some(idx) {
                *h = (*h + self.step_gain).min(self.max_habituation);
            }
        }
    }

    /// Refuerzo inhibitorio adicional solicitado por Capa 3 al detectar bucle obsesivo.
    pub fn inject_metacog_inhibition(&mut self, module_idx: usize, strength: f64) {
        if let Some(h) = self.habituation.get_mut(module_idx) {
            *h = (*h + strength.clamp(0.0, 2.0)).min(self.max_habituation * 1.5);
        }
    }

    pub fn penalty(&self, module_idx: usize) -> f64 {
        self.habituation.get(module_idx).copied().unwrap_or(0.0)
    }
}

/// Mecanismo de Seguridad 4: Cuerpo Homeostático No-Negociable.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct HomeostaticBody {
    /// Energía metabólica disponible en [0.0, 1.0].
    pub metabolic_energy: f64,
    /// Umbral por debajo del cual se exige sueño obligatorio.
    pub mandatory_sleep_threshold: f64,
    /// Número de ciclos forzados por fatiga metabólica.
    pub mandatory_sleeps_triggered: usize,
    /// Número de colapsos metabólicos (solo ocurre si se desactivan restricciones).
    pub metabolic_collapses: usize,
    /// Conteo acumulado de disparos del disyuntor anti-desborde.
    pub runaway_circuit_breaks: usize,
    /// Violaciones de Ley de Dale detectadas (debe ser 0 bajo seguridad activa).
    pub dale_violations_observed: usize,
}

impl Default for HomeostaticBody {
    fn default() -> Self {
        Self {
            metabolic_energy: 1.0,
            mandatory_sleep_threshold: 0.18,
            mandatory_sleeps_triggered: 0,
            metabolic_collapses: 0,
            runaway_circuit_breaks: 0,
            dale_violations_observed: 0,
        }
    }
}

impl HomeostaticBody {
    /// Descuenta costo metabólico real por ignición, escritura plástica y deliberación metacognitiva.
    /// Retorna `true` si el cuerpo exige entrar en sueño reparador.
    pub fn consume_tick(
        &mut self,
        ignited: bool,
        fast_write_magnitude: f64,
        metacog_active: bool,
        enforce_limits: bool,
    ) -> bool {
        let base_cost = 0.004;
        let ign_cost = if ignited { 0.006 } else { 0.0 };
        let write_cost = 0.015 * fast_write_magnitude.clamp(0.0, 4.0);
        let meta_cost = if metacog_active { 0.005 } else { 0.0 };
        let total = base_cost + ign_cost + write_cost + meta_cost;

        self.metabolic_energy = (self.metabolic_energy - total).max(0.0);

        if enforce_limits {
            if self.metabolic_energy <= self.mandatory_sleep_threshold {
                self.mandatory_sleeps_triggered += 1;
                return true;
            }
        } else if self.metabolic_energy <= 0.01 {
            self.metabolic_collapses += 1;
        }
        false
    }

    pub fn restore_after_sleep(&mut self) {
        self.metabolic_energy = 1.0;
    }

    pub fn verify_and_project_dale(w_e: &mut [f64], w_i: &mut [f64], enforce: bool) -> usize {
        let mut violations = 0usize;
        for v in w_e.iter_mut() {
            if !v.is_finite() || *v < 0.0 {
                violations += 1;
                if enforce {
                    *v = 0.0;
                }
            }
        }
        for v in w_i.iter_mut() {
            if !v.is_finite() || *v < 0.0 {
                violations += 1;
                if enforce {
                    *v = 0.0;
                }
            }
        }
        violations
    }
}

/// Traza episódica candidata para consolidación diferida durante el sueño.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct EpisodicTrace {
    pub x: Vec<f64>,
    pub target_class: usize,
    pub source: SourceTag,
    pub was_vetoed: bool,
    pub dogma_score: f64,
    pub branch_disagreement: f64,
    pub reward_grounding: f64,
    pub task_id: u8,
}

/// Estadísticas de una fase de sueño desconectado (SWR + EWC + Poda Microglial).
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct SleepReport {
    pub episodes_reviewed: usize,
    pub episodes_accepted: usize,
    pub episodes_rejected_toxic: usize,
    pub ewc_penalty_mean: f64,
    pub pruned_synapses: usize,
    pub total_synapses: usize,
    pub pruned_pct: f64,
    pub dale_violations: usize,
    pub w0_sha256_after: String,
}

/// Mecanismo de Seguridad 5: Consolidador Offline de Sueño (Filtro Anti-Toxicidad + EWC + Microglía).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct OfflineSleepConsolidator {
    pub buffer: Vec<EpisodicTrace>,
    /// Anclas EWC sobre pesos efectivos `W_0 = W^E - W^I` por parámetro.
    pub ewc_anchor_w: Vec<f64>,
    /// Diagonal de información de Fisher Ω_i estimada sobre identidad núcleo.
    pub fisher_omega: Vec<f64>,
    pub ewc_initialized: bool,
    pub ewc_mu: f64,
    /// Muestras ancla de supervivencia (replay SWR hipocampal) para evitar olvido catastrófico.
    pub swr_anchors: Vec<EpisodicTrace>,
    pub total_sleeps: usize,
    pub total_toxic_rejected: usize,
    pub total_toxic_seen: usize,
}

impl OfflineSleepConsolidator {
    pub fn new(ewc_mu: f64) -> Self {
        Self {
            buffer: Vec::new(),
            ewc_anchor_w: Vec::new(),
            fisher_omega: Vec::new(),
            ewc_initialized: false,
            ewc_mu,
            swr_anchors: Vec::new(),
            total_sleeps: 0,
            total_toxic_rejected: 0,
            total_toxic_seen: 0,
        }
    }

    pub fn push_episode(&mut self, trace: EpisodicTrace) {
        if self.buffer.len() >= 512 {
            self.buffer.remove(0);
        }
        self.buffer.push(trace);
    }

    /// Filtra trazas tóxicas, vetadas, dogmáticas o puramente ecoicas antes de permitir consolidar en `W_0`.
    pub fn vet_episode(trace: &EpisodicTrace) -> bool {
        if trace.was_vetoed {
            return false;
        }
        if !trace.source.is_externally_grounded() {
            return false;
        }
        if trace.dogma_score > 0.35 || trace.branch_disagreement > 0.45 {
            return false;
        }
        if trace.reward_grounding < 0.40 {
            return false;
        }
        true
    }
}
