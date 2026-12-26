use crate::config::NodeId;
use num_complex::Complex64;
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EnvNode {
    pub id: NodeId,
    pub rho: Vec<Complex64>,
    pub coupling_strength: f64,
}

impl EnvNode {
    pub fn maximally_mixed(id: NodeId, d: usize, coupling_strength: f64) -> Self {
        let mut rho = vec![Complex64::new(0.0, 0.0); d * d];
        let val = 1.0 / (d as f64);
        for i in 0..d {
            rho[i * d + i] = Complex64::new(val, 0.0);
        }
        Self {
            id,
            rho,
            coupling_strength,
        }
    }

    pub fn tilted_pure(id: NodeId, theta: f64, coupling_strength: f64) -> Self {
        let c = (0.5 * theta).cos();
        let s = (0.5 * theta).sin();
        let rho = vec![
            Complex64::new(c * c, 0.0),
            Complex64::new(c * s, 0.0),
            Complex64::new(c * s, 0.0),
            Complex64::new(s * s, 0.0),
        ];
        Self {
            id,
            rho,
            coupling_strength,
        }
    }
}

/// Grafo causal local discreto (rust puro, sin petgraph para compilación offline).
/// Garantiza propagación estrictamente local con velocidad máxima c = 1 arista/tick
/// mediante capas brickwork (Trotter-Suzuki de 2º orden).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CausalGraph {
    pub active_sites: Vec<NodeId>,
    pub env_nodes: Vec<EnvNode>,
    next_id: NodeId,
}

impl CausalGraph {
    pub fn new(initial_sites: usize, d: usize) -> Self {
        let active_sites: Vec<NodeId> = (0..initial_sites).collect();
        let mut env_nodes = Vec::with_capacity(4);
        for k in 0..4 {
            let theta = 0.35 + 0.25 * (k as f64);
            env_nodes.push(EnvNode::tilted_pure(initial_sites + k, theta, 0.35));
        }
        let _ = d;
        Self {
            active_sites,
            env_nodes,
            next_id: initial_sites + 4,
        }
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.active_sites.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.active_sites.is_empty()
    }

    /// Devuelve los pares disjuntos adyacentes de la capa brickwork en `tick`:
    /// - tick par:   (0,1), (2,3), (4,5), ...
    /// - tick impar: (1,2), (3,4), (5,6), ...
    pub fn brickwork_layer(&self, tick: u64) -> Vec<(usize, usize)> {
        let n = self.active_sites.len();
        let start = if tick.is_multiple_of(2) { 0 } else { 1 };
        let mut pairs = Vec::with_capacity(n / 2);
        let mut i = start;
        while i + 1 < n {
            pairs.push((i, i + 1));
            i += 2;
        }
        pairs
    }

    /// Distancia del cono de luz discreto entre dos posiciones de la cadena.
    #[inline]
    pub fn light_cone_distance(&self, a: usize, b: usize) -> usize {
        a.abs_diff(b)
    }

    /// Retira un nodo del entorno `E` y lo incorpora al borde derecho de `S`.
    pub fn absorb_from_env(&mut self, d: usize) -> EnvNode {
        let env = if let Some(n) = self.env_nodes.pop() {
            n
        } else {
            let id = self.next_id;
            self.next_id += 1;
            EnvNode::maximally_mixed(id, d, 0.3)
        };
        self.active_sites.push(env.id);
        env
    }

    /// Expulsa el sitio `site` de `S` de vuelta a la reserva del entorno `E`.
    pub fn expel_to_env(&mut self, site: usize, rho: Vec<Complex64>) -> Option<NodeId> {
        if site >= self.active_sites.len() || self.active_sites.len() <= 1 {
            return None;
        }
        let id = self.active_sites.remove(site);
        self.env_nodes.push(EnvNode {
            id,
            rho,
            coupling_strength: 0.25,
        });
        Some(id)
    }
}
