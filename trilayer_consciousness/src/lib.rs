//! # `trilayer_consciousness` (`ECHO-AST-3L`)
//!
//! Arquitectura de conciencia funcional de tres capas superpuestas:
//! - **Capa 1 (`layer1_gwt`)**: Motor asociativo rápido subconsciente, reflejo 0-tick,
//!   pesos rápidos duales ortogonales (`F_t^A ⊥ F_t^B`), coherencia Kuramoto y Espacio de Trabajo Global (GWT).
//! - **Capa 2 (`layer2_ast`)**: Estela consciente retardada (~250 ms = 2 ticks), costura temporal
//!   de parpadeos, registro explícito del vínculo Yo–Objeto (`SelfObjectLink`) y Esquema de Atención Predictivo (AST).
//! - **Capa 3 (`layer3_meta`)**: Monitor metacognitivo de doble reflejo en escala temporal lenta,
//!   reutilizando `marcus_neurosymbolic::free_energy::MetacognitiveController` + `SlowNeuromodGru`.
//! - **5 Mecanismos Biológicos de Seguridad (`safety`)**: `CoreWriteBarrier` (W_0 inmutable en vigilia),
//!   `RealityAnchor` + `SourceTag`, `HabituationIorBrake`, `HomeostaticBody` (energía + Ley de Dale)
//!   y `OfflineSleepConsolidator` (filtro anti-toxicidad + EWC Fisher + Poda Microglial de Conel).

pub mod architecture;
pub mod benchmarks;
pub mod layer1_gwt;
pub mod layer2_ast;
pub mod layer3_meta;
pub mod rng;
pub mod safety;
