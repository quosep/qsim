use quosep_qci::{
    Circuit, ClassicalExpressionError, Gate, GateOperation, Operation, ValidationError,
};

/// QSim component SemVer.
pub const QSIM_VERSION: &str = env!("CARGO_PKG_VERSION");

mod reference;
pub use reference::{run_statevector, run_trajectory, ExecutionError, TrajectoryResult};
use std::collections::BTreeMap;
use std::sync::LazyLock;
use thiserror::Error;

#[derive(Debug, Error)]
pub enum SimulationError {
    #[error("invalid QCI circuit: {0}")]
    InvalidCircuit(#[from] ValidationError),
    #[error("operation {operation}: gate {gate:?} is not supported by the stabilizer backend")]
    UnsupportedGate { operation: usize, gate: Gate },
    #[error("operation {operation}: at most one control is supported")]
    UnsupportedControlCount { operation: usize },
    #[error("operation {operation}: controlled {gate:?} is not supported")]
    UnsupportedControlledGate { operation: usize, gate: Gate },
    #[error("cannot allocate stabilizer tableau for {0} qubits")]
    AllocationFailed(usize),
    #[error("invalid stabilizer tableau encountered")]
    InvalidTableau,
    #[error("required QCI feature is not supported by this backend: {0}")]
    UnsupportedRequiredFeature(String),
    #[error("operation {operation}: gate {gate:?} is not supported by this backend")]
    BackendUnsupportedGate { operation: usize, gate: Gate },
    #[error("operation {operation}: control count {actual} exceeds backend maximum {maximum}")]
    BackendControlCountExceeded {
        operation: usize,
        maximum: usize,
        actual: usize,
    },
    #[error("operation {operation}: gate arity {actual} exceeds backend maximum {maximum}")]
    BackendGateArityExceeded {
        operation: usize,
        maximum: usize,
        actual: usize,
    },
    #[error("operation {0}: backend does not support controls")]
    BackendControlsUnsupported(usize),
    #[error("operation {0}: backend does not support negative controls")]
    BackendNegativeControlsUnsupported(usize),
    #[error("operation {0}: backend does not support measurement")]
    BackendMeasurementUnsupported(usize),
    #[error("operation {0}: backend does not support reset")]
    BackendResetUnsupported(usize),
    #[error("execution mode {mode:?} is not supported by this backend")]
    UnsupportedExecutionMode { mode: ExecutionMode },
    #[error("backend identifier is not registered")]
    UnknownBackend,
    #[error("operation {operation} is not supported in execution mode {mode:?}")]
    UnsupportedOperationForMode {
        operation: usize,
        mode: ExecutionMode,
    },
    #[error("backend {backend} failed during execution: {message}")]
    BackendExecutionFailed { backend: String, message: String },
    #[error("reference execution failed: {0}")]
    ReferenceExecution(#[from] ExecutionError),
    #[error("invalid classical expression during simulation: {0}")]
    ClassicalExpression(#[from] ClassicalExpressionError),
}

/// Declares the execution features supported by a QSim backend.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BackendCapabilities {
    pub supported_gates: Vec<Gate>,
    pub max_gate_arity: usize,
    pub supports_controls: bool,
    pub max_control_count: usize,
    pub supported_controlled_gates: Vec<Gate>,
    pub supports_negative_controls: bool,
    pub supports_measurement: bool,
    pub supports_reset: bool,
    pub supported_features: Vec<String>,
}

impl BackendCapabilities {
    /// Validates QCI structure and checks whether this backend can execute it.
    ///
    /// Backend-specific semantic restrictions should be represented in this
    /// capability declaration rather than duplicated in each execution path.
    pub fn validate_circuit(&self, circuit: &Circuit) -> Result<(), SimulationError> {
        circuit.validate()?;

        for feature in &circuit.required_features {
            if !self
                .supported_features
                .iter()
                .any(|supported| supported == feature)
            {
                return Err(SimulationError::UnsupportedRequiredFeature(feature.clone()));
            }
        }

        let mut operation_index = 0;
        self.validate_operations(&circuit.operations, &circuit.blocks, &mut operation_index)
    }

    fn validate_operations(
        &self,
        operations: &[Operation],
        blocks: &[quosep_qci::OperationBlock],
        operation_index: &mut usize,
    ) -> Result<(), SimulationError> {
        for operation in operations {
            let index = *operation_index;
            *operation_index += 1;
            match operation {
                Operation::Gate(gate) => {
                    if !self.supported_gates.contains(&gate.gate) {
                        return Err(SimulationError::BackendUnsupportedGate {
                            operation: index,
                            gate: gate.gate,
                        });
                    }
                    let arity = gate.gate.arity();
                    if arity > self.max_gate_arity {
                        return Err(SimulationError::BackendGateArityExceeded {
                            operation: index,
                            maximum: self.max_gate_arity,
                            actual: arity,
                        });
                    }
                    if !gate.controls.is_empty() && !self.supports_controls {
                        return Err(SimulationError::BackendControlsUnsupported(index));
                    }
                    if gate.controls.len() > self.max_control_count {
                        return Err(SimulationError::BackendControlCountExceeded {
                            operation: index,
                            maximum: self.max_control_count,
                            actual: gate.controls.len(),
                        });
                    }
                    if !gate.controls.is_empty()
                        && !self.supported_controlled_gates.contains(&gate.gate)
                    {
                        return Err(SimulationError::UnsupportedControlledGate {
                            operation: index,
                            gate: gate.gate,
                        });
                    }
                    if gate.controls.iter().any(|control| !control.value)
                        && !self.supports_negative_controls
                    {
                        return Err(SimulationError::BackendNegativeControlsUnsupported(index));
                    }
                }
                Operation::Measure { .. } if !self.supports_measurement => {
                    return Err(SimulationError::BackendMeasurementUnsupported(index));
                }
                Operation::Reset { .. } if !self.supports_reset => {
                    return Err(SimulationError::BackendResetUnsupported(index));
                }
                Operation::IfElse {
                    then_block,
                    else_block,
                    ..
                } => {
                    self.validate_operations(
                        &blocks[*then_block as usize].operations,
                        blocks,
                        operation_index,
                    )?;
                    if let Some(block) = else_block {
                        self.validate_operations(
                            &blocks[*block as usize].operations,
                            blocks,
                            operation_index,
                        )?;
                    }
                }
                _ => {}
            }
        }
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct PackedBits {
    words: Vec<u64>,
    len: usize,
}

impl PackedBits {
    fn zeroed(len: usize) -> Result<Self, SimulationError> {
        let word_count = len.div_ceil(64);
        let mut words = Vec::new();
        words
            .try_reserve_exact(word_count)
            .map_err(|_| SimulationError::AllocationFailed(word_count))?;
        words.resize(word_count, 0);
        Ok(Self { words, len })
    }

    #[inline]
    fn get(&self, index: usize) -> bool {
        debug_assert!(index < self.len);
        self.words[index / 64] & (1u64 << (index % 64)) != 0
    }

    #[inline]
    fn set(&mut self, index: usize, value: bool) {
        debug_assert!(index < self.len);
        let mask = 1u64 << (index % 64);
        let word = &mut self.words[index / 64];
        if value {
            *word |= mask;
        } else {
            *word &= !mask;
        }
    }

    fn clear(&mut self) {
        self.words.fill(0);
    }

    #[inline]
    fn toggle(&mut self, index: usize) {
        debug_assert!(index < self.len);
        self.words[index / 64] ^= 1u64 << (index % 64);
    }

    fn swap(&mut self, first: usize, second: usize) {
        let a = self.get(first);
        let b = self.get(second);
        self.set(first, b);
        self.set(second, a);
    }

    fn xor_assign(&mut self, other: &Self) {
        debug_assert_eq!(self.len, other.len);
        for (left, right) in self.words.iter_mut().zip(&other.words) {
            *left ^= *right;
        }
    }

    fn first_set(&self) -> Option<usize> {
        self.words
            .iter()
            .enumerate()
            .find_map(|(word_index, word)| {
                (*word != 0).then(|| word_index * 64 + word.trailing_zeros() as usize)
            })
    }

    fn intersection_count_mod4(&self, other: &Self) -> u8 {
        debug_assert_eq!(self.len, other.len);
        self.words
            .iter()
            .zip(&other.words)
            .fold(0u32, |count, (left, right)| {
                (count + (left & right).count_ones()) & 3
            }) as u8
    }

    fn intersection_parity(&self, other: &Self) -> bool {
        debug_assert_eq!(self.len, other.len);
        self.words
            .iter()
            .zip(&other.words)
            .fold(0u32, |parity, (left, right)| {
                parity ^ (left & right).count_ones()
            })
            & 1
            != 0
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct PauliRow {
    x: PackedBits,
    z: PackedBits,
    /// Exponent in i^phase X^x Z^z, normalized modulo four.
    phase: u8,
}

impl PauliRow {
    fn identity(num_qubits: usize) -> Result<Self, SimulationError> {
        Ok(Self {
            x: PackedBits::zeroed(num_qubits)?,
            z: PackedBits::zeroed(num_qubits)?,
            phase: 0,
        })
    }

    fn clear(&mut self) {
        self.x.clear();
        self.z.clear();
        self.phase = 0;
    }

    fn copy_from(&mut self, other: &Self) {
        debug_assert_eq!(self.x.len, other.x.len);
        self.x.words.copy_from_slice(&other.x.words);
        self.z.words.copy_from_slice(&other.z.words);
        self.phase = other.phase;
    }

    fn multiply_assign(&mut self, other: &Self) {
        let crossing = self.z.intersection_parity(&other.x);
        self.phase = (self.phase + other.phase + 2 * crossing as u8) & 3;
        self.x.xor_assign(&other.x);
        self.z.xor_assign(&other.z);
    }

    fn first_non_identity(&self) -> Option<usize> {
        self.x
            .first_set()
            .or_else(|| self.z.first_set().map(|index| self.x.len + index))
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MeasurementResult {
    pub operation_index: usize,
    pub qubit: u32,
    pub target: u32,
    pub value: bool,
}

/// Aggregated counts keyed by the complete final classical register.
///
/// Bit vectors use the same order as the classical_bits field in
/// SimulationResult: index zero is the lowest-index classical bit.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ShotCounts {
    pub shots: usize,
    pub counts: BTreeMap<Vec<bool>, usize>,
}

impl ShotCounts {
    /// Returns the empirical probability for one complete classical bit string.
    /// Returns None when the bit string was not observed (or has wrong width).
    pub fn probability(&self, classical_bits: &[bool]) -> Option<f64> {
        self.counts
            .get(classical_bits)
            .map(|count| *count as f64 / self.shots as f64)
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SimulationResult {
    pub classical_bits: Vec<bool>,
    pub measurements: Vec<MeasurementResult>,
    /// Signed stabilizer generators in the simulator's internal canonical form.
    /// This is diagnostic data, not a serialized QCI state format.
    pub stabilizer_generators: Vec<String>,
}

struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E3779B97F4A7C15);
        let mut value = self.state;
        value = (value ^ (value >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
        value = (value ^ (value >> 27)).wrapping_mul(0x94D049BB133111EB);
        value ^ (value >> 31)
    }

    fn next_bool(&mut self) -> bool {
        self.next_u64() >> 63 != 0
    }
}

struct MeasurementWorkspace {
    basis: Vec<Option<PauliRow>>,
    occupied: Vec<bool>,
    reduced: PauliRow,
    target: PauliRow,
    pivot: PauliRow,
    basis_valid: bool,
}

impl MeasurementWorkspace {
    fn new(num_qubits: usize) -> Result<Self, SimulationError> {
        let width = num_qubits
            .checked_mul(2)
            .ok_or(SimulationError::AllocationFailed(num_qubits))?;
        let mut basis = Vec::new();
        basis
            .try_reserve_exact(width)
            .map_err(|_| SimulationError::AllocationFailed(width))?;
        basis.resize_with(width, || None);

        let mut occupied = Vec::new();
        occupied
            .try_reserve_exact(width)
            .map_err(|_| SimulationError::AllocationFailed(width))?;
        occupied.resize(width, false);

        Ok(Self {
            basis,
            occupied,
            reduced: PauliRow::identity(num_qubits)?,
            target: PauliRow::identity(num_qubits)?,
            pivot: PauliRow::identity(num_qubits)?,
            basis_valid: false,
        })
    }

    fn invalidate_basis(&mut self) {
        self.basis_valid = false;
    }

    fn clear_basis(&mut self) {
        self.basis_valid = false;
        self.occupied.fill(false);
        for row in self.basis.iter_mut().flatten() {
            row.clear();
        }
    }
}

fn operation_span(circuit: &Circuit, operations: &[Operation]) -> usize {
    operations
        .iter()
        .map(|operation| match operation {
            Operation::IfElse {
                then_block,
                else_block,
                ..
            } => {
                let then_operations = &circuit.blocks[*then_block as usize].operations;
                let else_operations = else_block
                    .map(|block| circuit.blocks[block as usize].operations.as_slice())
                    .unwrap_or(&[]);
                1 + operation_span(circuit, then_operations)
                    + operation_span(circuit, else_operations)
            }
            _ => 1,
        })
        .sum()
}

static STABILIZER_CAPABILITIES: LazyLock<BackendCapabilities> =
    LazyLock::new(|| BackendCapabilities {
        supported_gates: vec![
            Gate::I,
            Gate::X,
            Gate::Y,
            Gate::Z,
            Gate::H,
            Gate::S,
            Gate::Sdg,
            Gate::Cz,
            Gate::Swap,
        ],
        max_gate_arity: 2,
        supports_controls: true,
        max_control_count: 1,
        supported_controlled_gates: vec![Gate::I, Gate::X, Gate::Y, Gate::Z],
        supports_negative_controls: true,
        supports_measurement: true,
        supports_reset: true,
        supported_features: vec![
            "dynamic.measurement".to_owned(),
            "dynamic.reset".to_owned(),
            "dynamic.classical_if".to_owned(),
        ],
    });

fn stabilizer_capabilities() -> &'static BackendCapabilities {
    &STABILIZER_CAPABILITIES
}

static STATEVECTOR_CAPABILITIES: LazyLock<BackendCapabilities> =
    LazyLock::new(|| BackendCapabilities {
        supported_gates: vec![
            Gate::I,
            Gate::X,
            Gate::Y,
            Gate::Z,
            Gate::H,
            Gate::S,
            Gate::Sdg,
            Gate::T,
            Gate::Tdg,
            Gate::Rx,
            Gate::Ry,
            Gate::Rz,
            Gate::Cz,
            Gate::Swap,
        ],
        max_gate_arity: 2,
        supports_controls: true,
        max_control_count: usize::MAX,
        supported_controlled_gates: vec![
            Gate::I,
            Gate::X,
            Gate::Y,
            Gate::Z,
            Gate::H,
            Gate::S,
            Gate::Sdg,
            Gate::T,
            Gate::Tdg,
            Gate::Rx,
            Gate::Ry,
            Gate::Rz,
            Gate::Cz,
            Gate::Swap,
        ],
        supports_negative_controls: true,
        supports_measurement: true,
        supports_reset: true,
        supported_features: vec!["dynamic.measurement".to_owned(), "dynamic.reset".to_owned()],
    });

fn statevector_capabilities() -> &'static BackendCapabilities {
    &STATEVECTOR_CAPABILITIES
}

/// CPU stabilizer-state simulator using n signed Pauli generators.
///
/// Storage is O(n²) bits for the generator tableau; it does not allocate a
/// 2^n state vector. Random measurement outcomes use a local SplitMix64 stream.
pub struct StabilizerSimulator {
    num_qubits: usize,
    generators: Vec<PauliRow>,
    measurement_workspace: MeasurementWorkspace,
    rng: SplitMix64,
}

impl StabilizerSimulator {
    pub fn new(num_qubits: u32, seed: u64) -> Result<Self, SimulationError> {
        let count = num_qubits as usize;
        let mut generators = Vec::new();
        generators
            .try_reserve_exact(count)
            .map_err(|_| SimulationError::AllocationFailed(count))?;
        for qubit in 0..count {
            let mut row = PauliRow::identity(count)?;
            row.z.set(qubit, true);
            generators.push(row);
        }
        Ok(Self {
            num_qubits: count,
            generators,
            measurement_workspace: MeasurementWorkspace::new(count)?,
            rng: SplitMix64::new(seed),
        })
    }

    /// Reinitializes the tableau and random stream for an independent shot.
    /// Existing row and bit-vector allocations are retained.
    fn reset_for_shot(&mut self, seed: u64) {
        self.measurement_workspace.invalidate_basis();
        for (qubit, row) in self.generators.iter_mut().enumerate() {
            row.x.clear();
            row.z.clear();
            row.z.set(qubit, true);
            row.phase = 0;
        }
        self.rng = SplitMix64::new(seed);
    }

    pub fn num_qubits(&self) -> usize {
        self.num_qubits
    }

    /// Returns an owned copy of the backend's declared QCI capabilities.
    /// Prefer `StabilizerBackend::capabilities()` for allocation-free discovery.
    pub fn capabilities() -> BackendCapabilities {
        stabilizer_capabilities().clone()
    }

    /// Executes a QCI circuit from |0...0>, returning classical results and
    /// the final stabilizer generators. The same seed and crate version replay
    /// the same random measurement stream.
    pub fn run(circuit: &Circuit, seed: u64) -> Result<SimulationResult, SimulationError> {
        Self::validate_circuit(circuit)?;
        Self::run_validated(circuit, seed)
    }

    /// Executes independent shots from the all-zero initial state.
    ///
    /// Circuit validation and backend preflight are performed once. Each shot
    /// receives a deterministic child seed derived from the caller's seed.
    /// Results preserve shot order. A zero-shot request returns an empty vector.
    pub fn run_shots(
        circuit: &Circuit,
        shots: usize,
        seed: u64,
    ) -> Result<Vec<SimulationResult>, SimulationError> {
        Self::validate_circuit(circuit)?;
        let mut results = Vec::new();
        results
            .try_reserve_exact(shots)
            .map_err(|_| SimulationError::AllocationFailed(shots))?;
        if shots == 0 {
            return Ok(results);
        }

        // The detailed API must retain each shot's output, but its internal
        // tableau and measurement workspace do not need to be reallocated.
        let mut simulator = Self::new(circuit.num_qubits, seed)?;
        let measurement_count = Self::measurement_count(circuit);
        let mut seeds = SplitMix64::new(seed);
        for _ in 0..shots {
            simulator.reset_for_shot(seeds.next_u64());
            results.push(Self::run_validated_with_simulator(
                circuit,
                &mut simulator,
                measurement_count,
            )?);
        }
        Ok(results)
    }

    /// Executes independent shots and aggregates complete classical-register
    /// bit strings without retaining each shot's diagnostic result.
    ///
    /// Validation and backend preflight are performed once. Each shot starts
    /// from |0...0> and receives a deterministic child seed. Counts are keyed
    /// by classical_bits in the same bit order as SimulationResult.
    pub fn run_shots_counts(
        circuit: &Circuit,
        shots: usize,
        seed: u64,
    ) -> Result<ShotCounts, SimulationError> {
        Self::validate_circuit(circuit)?;
        let mut counts = BTreeMap::new();
        if shots == 0 {
            return Ok(ShotCounts { shots, counts });
        }

        let mut simulator = Self::new(circuit.num_qubits, seed)?;
        let mut classical_bits = Vec::new();
        classical_bits
            .try_reserve_exact(circuit.num_clbits as usize)
            .map_err(|_| SimulationError::AllocationFailed(circuit.num_clbits as usize))?;
        classical_bits.resize(circuit.num_clbits as usize, false);

        let mut seeds = SplitMix64::new(seed);
        for _ in 0..shots {
            simulator.reset_for_shot(seeds.next_u64());
            Self::run_classical_register_into(circuit, &mut simulator, &mut classical_bits)?;
            if let Some(count) = counts.get_mut(&classical_bits) {
                *count += 1;
            } else {
                counts.insert(classical_bits.clone(), 1);
            }
        }
        Ok(ShotCounts { shots, counts })
    }

    fn validate_circuit(circuit: &Circuit) -> Result<(), SimulationError> {
        stabilizer_capabilities().validate_circuit(circuit)
    }

    /// Executes one shot while retaining only the final classical register.
    /// This avoids allocating measurement diagnostics and generator strings in
    /// the aggregated-counts path.
    fn run_classical_register_into(
        circuit: &Circuit,
        simulator: &mut StabilizerSimulator,
        classical_bits: &mut [bool],
    ) -> Result<(), SimulationError> {
        classical_bits.fill(false);
        Self::run_classical_register_operations(
            circuit,
            &circuit.operations,
            0,
            simulator,
            classical_bits,
        )
    }

    fn run_classical_register_operations(
        circuit: &Circuit,
        operations: &[Operation],
        base_index: usize,
        simulator: &mut StabilizerSimulator,
        classical_bits: &mut [bool],
    ) -> Result<(), SimulationError> {
        let mut operation_index = base_index;
        for operation in operations {
            match operation {
                Operation::Gate(gate) => {
                    simulator.apply_gate(gate, operation_index)?;
                    operation_index += 1;
                }
                Operation::Barrier { .. } => operation_index += 1,
                Operation::Measure { qubit, target, .. } => {
                    classical_bits[*target as usize] = simulator.measure_z(*qubit as usize)?;
                    operation_index += 1;
                }
                Operation::Reset { qubit, .. } => {
                    if simulator.measure_z(*qubit as usize)? {
                        simulator.apply_x(*qubit as usize);
                    }
                    operation_index += 1;
                }
                Operation::IfElse {
                    condition,
                    then_block,
                    else_block,
                    ..
                } => {
                    let then_operations = &circuit.blocks[*then_block as usize].operations;
                    let else_operations = else_block
                        .map(|block| circuit.blocks[block as usize].operations.as_slice())
                        .unwrap_or(&[]);
                    let then_index = operation_index + 1;
                    let else_index = then_index + operation_span(circuit, then_operations);
                    if condition.evaluate(classical_bits)? {
                        Self::run_classical_register_operations(
                            circuit,
                            then_operations,
                            then_index,
                            simulator,
                            classical_bits,
                        )?;
                    } else {
                        Self::run_classical_register_operations(
                            circuit,
                            else_operations,
                            else_index,
                            simulator,
                            classical_bits,
                        )?;
                    }
                    operation_index = else_index + operation_span(circuit, else_operations);
                }
            }
        }
        Ok(())
    }

    fn run_validated(circuit: &Circuit, seed: u64) -> Result<SimulationResult, SimulationError> {
        let mut simulator = Self::new(circuit.num_qubits, seed)?;
        Self::run_validated_with_simulator(
            circuit,
            &mut simulator,
            Self::measurement_count(circuit),
        )
    }

    fn measurement_count(circuit: &Circuit) -> usize {
        fn count(operations: &[Operation]) -> usize {
            operations
                .iter()
                .filter(|operation| matches!(operation, Operation::Measure { .. }))
                .count()
        }
        count(&circuit.operations)
            + circuit
                .blocks
                .iter()
                .map(|block| count(&block.operations))
                .sum::<usize>()
    }

    fn run_validated_with_simulator(
        circuit: &Circuit,
        simulator: &mut StabilizerSimulator,
        measurement_count: usize,
    ) -> Result<SimulationResult, SimulationError> {
        let mut classical_bits = Vec::new();
        classical_bits
            .try_reserve_exact(circuit.num_clbits as usize)
            .map_err(|_| SimulationError::AllocationFailed(circuit.num_clbits as usize))?;
        classical_bits.resize(circuit.num_clbits as usize, false);
        let mut measurements = Vec::new();
        measurements
            .try_reserve_exact(measurement_count)
            .map_err(|_| SimulationError::AllocationFailed(measurement_count))?;

        Self::run_stabilizer_operations(
            circuit,
            &circuit.operations,
            0,
            simulator,
            &mut classical_bits,
            &mut measurements,
        )?;

        Ok(SimulationResult {
            classical_bits,
            measurements,
            stabilizer_generators: simulator.generator_strings(),
        })
    }

    fn run_stabilizer_operations(
        circuit: &Circuit,
        operations: &[Operation],
        base_index: usize,
        simulator: &mut StabilizerSimulator,
        classical_bits: &mut [bool],
        measurements: &mut Vec<MeasurementResult>,
    ) -> Result<(), SimulationError> {
        let mut operation_index = base_index;
        for operation in operations {
            match operation {
                Operation::Gate(gate) => {
                    simulator.apply_gate(gate, operation_index)?;
                    operation_index += 1;
                }
                Operation::Barrier { .. } => operation_index += 1,
                Operation::Measure { qubit, target, .. } => {
                    let value = simulator.measure_z(*qubit as usize)?;
                    classical_bits[*target as usize] = value;
                    measurements.push(MeasurementResult {
                        operation_index,
                        qubit: *qubit,
                        target: *target,
                        value,
                    });
                    operation_index += 1;
                }
                Operation::Reset { qubit, .. } => {
                    if simulator.measure_z(*qubit as usize)? {
                        simulator.apply_x(*qubit as usize);
                    }
                    operation_index += 1;
                }
                Operation::IfElse {
                    condition,
                    then_block,
                    else_block,
                    ..
                } => {
                    let then_operations = &circuit.blocks[*then_block as usize].operations;
                    let else_operations = else_block
                        .map(|block| circuit.blocks[block as usize].operations.as_slice())
                        .unwrap_or(&[]);
                    let then_index = operation_index + 1;
                    let else_index = then_index + operation_span(circuit, then_operations);
                    if condition.evaluate(classical_bits)? {
                        Self::run_stabilizer_operations(
                            circuit,
                            then_operations,
                            then_index,
                            simulator,
                            classical_bits,
                            measurements,
                        )?;
                    } else {
                        Self::run_stabilizer_operations(
                            circuit,
                            else_operations,
                            else_index,
                            simulator,
                            classical_bits,
                            measurements,
                        )?;
                    }
                    operation_index = else_index + operation_span(circuit, else_operations);
                }
            }
        }
        Ok(())
    }

    fn apply_gate(
        &mut self,
        operation: &GateOperation,
        operation_index: usize,
    ) -> Result<(), SimulationError> {
        if operation.controls.len() > 1 {
            return Err(SimulationError::UnsupportedControlCount {
                operation: operation_index,
            });
        }

        let target = operation.targets[0] as usize;
        if operation.gate != Gate::I {
            self.measurement_workspace.invalidate_basis();
        }
        if let Some(control) = operation.controls.first() {
            let control_qubit = control.qubit as usize;
            if !control.value {
                self.apply_x(control_qubit);
            }
            match operation.gate {
                Gate::I => {}
                Gate::X => self.apply_cnot(control_qubit, target),
                Gate::Y => {
                    self.apply_sdg(target);
                    self.apply_cnot(control_qubit, target);
                    self.apply_s(target);
                }
                Gate::Z => self.apply_cz(control_qubit, target),
                gate => {
                    return Err(SimulationError::UnsupportedControlledGate {
                        operation: operation_index,
                        gate,
                    });
                }
            }
            if !control.value {
                self.apply_x(control_qubit);
            }
            return Ok(());
        }

        match operation.gate {
            Gate::I => {}
            Gate::X => self.apply_x(target),
            Gate::Y => self.apply_y(target),
            Gate::Z => self.apply_z(target),
            Gate::H => self.apply_h(target),
            Gate::S => self.apply_s(target),
            Gate::Sdg => self.apply_sdg(target),
            Gate::Cz => self.apply_cz(operation.targets[0] as usize, operation.targets[1] as usize),
            Gate::Swap => {
                self.apply_swap(operation.targets[0] as usize, operation.targets[1] as usize)
            }
            gate => {
                return Err(SimulationError::UnsupportedGate {
                    operation: operation_index,
                    gate,
                });
            }
        }
        Ok(())
    }

    fn apply_h(&mut self, qubit: usize) {
        for row in &mut self.generators {
            if row.x.get(qubit) && row.z.get(qubit) {
                row.phase = (row.phase + 2) & 3;
            }
            {
                let x = row.x.get(qubit);
                let z = row.z.get(qubit);
                row.x.set(qubit, z);
                row.z.set(qubit, x);
            }
        }
    }

    fn apply_s(&mut self, qubit: usize) {
        for row in &mut self.generators {
            if row.x.get(qubit) {
                row.phase = (row.phase + 1) & 3;
                row.z.toggle(qubit);
            }
        }
    }

    fn apply_sdg(&mut self, qubit: usize) {
        for row in &mut self.generators {
            if row.x.get(qubit) {
                row.phase = (row.phase + 3) & 3;
                row.z.toggle(qubit);
            }
        }
    }

    fn apply_x(&mut self, qubit: usize) {
        // Reset applies X directly after measurement, outside apply_gate.
        // Invalidate here as well so cached deterministic-measurement bases
        // can never survive that state change.
        self.measurement_workspace.invalidate_basis();
        for row in &mut self.generators {
            if row.z.get(qubit) {
                row.phase = (row.phase + 2) & 3;
            }
        }
    }

    fn apply_y(&mut self, qubit: usize) {
        for row in &mut self.generators {
            if row.x.get(qubit) ^ row.z.get(qubit) {
                row.phase = (row.phase + 2) & 3;
            }
        }
    }

    fn apply_z(&mut self, qubit: usize) {
        for row in &mut self.generators {
            if row.x.get(qubit) {
                row.phase = (row.phase + 2) & 3;
            }
        }
    }

    fn apply_cnot(&mut self, control: usize, target: usize) {
        for row in &mut self.generators {
            let control_x = row.x.get(control);
            let target_z = row.z.get(target);
            if control_x {
                row.x.toggle(target);
            }
            if target_z {
                row.z.toggle(control);
            }
        }
    }

    fn apply_cz(&mut self, first: usize, second: usize) {
        self.apply_h(second);
        self.apply_cnot(first, second);
        self.apply_h(second);
    }

    fn apply_swap(&mut self, first: usize, second: usize) {
        for row in &mut self.generators {
            row.x.swap(first, second);
            row.z.swap(first, second);
        }
    }

    /// Measures Z on one qubit and collapses the stabilizer state.
    pub fn measure_z(&mut self, qubit: usize) -> Result<bool, SimulationError> {
        if qubit >= self.num_qubits {
            return Err(SimulationError::InvalidTableau);
        }

        if let Some(pivot) = self.generators.iter().position(|row| row.x.get(qubit)) {
            self.measurement_workspace.invalidate_basis();
            let outcome = self.rng.next_bool();
            self.measurement_workspace
                .pivot
                .copy_from(&self.generators[pivot]);
            for index in 0..self.generators.len() {
                if index != pivot && self.generators[index].x.get(qubit) {
                    self.generators[index].multiply_assign(&self.measurement_workspace.pivot);
                }
            }
            self.measurement_workspace.target.clear();
            self.measurement_workspace.target.z.set(qubit, true);
            self.measurement_workspace.target.phase = if outcome { 2 } else { 0 };
            std::mem::swap(
                &mut self.generators[pivot],
                &mut self.measurement_workspace.target,
            );
            return Ok(outcome);
        }

        // All generators commute with Z_q. Reuse the row-echelon basis and
        // scratch rows across measurements while retaining the full 2n-bit
        // Pauli-space reduction needed to identify deterministic outcomes.
        let num_qubits = self.num_qubits;
        let workspace = &mut self.measurement_workspace;
        if !workspace.basis_valid {
            workspace.clear_basis();
        }
        let MeasurementWorkspace {
            basis,
            occupied,
            reduced,
            target,
            basis_valid,
            ..
        } = workspace;

        for generator in &self.generators {
            reduced.copy_from(generator);
            while let Some(pivot) = reduced.first_non_identity() {
                if occupied[pivot] {
                    reduced.multiply_assign(
                        basis[pivot]
                            .as_ref()
                            .ok_or(SimulationError::InvalidTableau)?,
                    );
                } else {
                    if basis[pivot].is_none() {
                        basis[pivot] = Some(PauliRow::identity(num_qubits)?);
                    }
                    basis[pivot]
                        .as_mut()
                        .ok_or(SimulationError::InvalidTableau)?
                        .copy_from(reduced);
                    occupied[pivot] = true;
                    break;
                }
            }
        }
        *basis_valid = true;

        target.clear();
        target.z.set(qubit, true);
        while let Some(pivot) = target.first_non_identity() {
            if !occupied[pivot] {
                return Err(SimulationError::InvalidTableau);
            }
            target.multiply_assign(
                basis[pivot]
                    .as_ref()
                    .ok_or(SimulationError::InvalidTableau)?,
            );
        }
        if target.first_non_identity().is_some() {
            return Err(SimulationError::InvalidTableau);
        }
        match target.phase {
            0 => Ok(false),
            2 => Ok(true),
            _ => Err(SimulationError::InvalidTableau),
        }
    }

    fn generator_strings(&self) -> Vec<String> {
        self.generators
            .iter()
            .map(|row| {
                let mut output = String::with_capacity(self.num_qubits + 1);
                let y_count_mod4 = row.x.intersection_count_mod4(&row.z);
                let sign = (row.phase + 4 - y_count_mod4) & 3;
                output.push(if sign == 2 { '-' } else { '+' });
                for qubit in (0..self.num_qubits).rev() {
                    output.push(match (row.x.get(qubit), row.z.get(qubit)) {
                        (false, false) => 'I',
                        (true, false) => 'X',
                        (false, true) => 'Z',
                        (true, true) => 'Y',
                    });
                }
                output
            })
            .collect()
    }
}

/// Selects the semantic execution operation requested from a backend.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExecutionMode {
    /// Return the final dense state vector for a unitary circuit.
    StateVector,
    /// Execute one seeded trajectory, including measurement and reset.
    Trajectory,
    /// Execute independent shots and retain detailed results or aggregate counts.
    Shots { shots: usize, output: ShotOutput },
}

/// Controls the representation returned by a multi-shot request.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ShotOutput {
    Detailed,
    AggregatedCounts,
}

/// A backend-independent request. The seed is used by stochastic modes;
/// deterministic modes ignore it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ExecutionRequest {
    pub mode: ExecutionMode,
    pub seed: u64,
}

impl ExecutionRequest {
    pub const fn new(mode: ExecutionMode, seed: u64) -> Self {
        Self { mode, seed }
    }
}

/// Results retain their semantic shape instead of erasing state vectors,
/// trajectories, detailed shots, and aggregated counts into one structure.
#[derive(Debug, Clone, PartialEq)]
pub enum ExecutionOutput {
    StateVector(Vec<num_complex::Complex64>),
    Trajectory(TrajectoryResult),
    Stabilizer(SimulationResult),
    ShotResults(Vec<SimulationResult>),
    ShotCounts(ShotCounts),
}

/// Common entry point for concrete QSim execution backends.
///
/// The request and output enums define the shared execution contract, while
/// backend-specific execution errors are normalized at this boundary.
pub trait ExecutionBackend {
    /// Returns a borrowed capability declaration without requiring a clone.
    fn capabilities(&self) -> &BackendCapabilities;

    /// Checks structural validity and backend compatibility before execution.
    fn validate(&self, circuit: &Circuit) -> Result<(), SimulationError> {
        self.capabilities().validate_circuit(circuit)
    }

    /// Checks whether this backend can honor the complete request without
    /// executing the circuit or allocating simulator state.
    fn validate_request(
        &self,
        circuit: &Circuit,
        request: ExecutionRequest,
    ) -> Result<(), SimulationError>;

    fn execute(
        &self,
        circuit: &Circuit,
        request: ExecutionRequest,
    ) -> Result<ExecutionOutput, SimulationError>;
}

/// The dense CPU state-vector reference backend.
#[derive(Debug, Clone, Copy, Default)]
pub struct StateVectorBackend;

/// The packed-tableau CPU stabilizer backend.
#[derive(Debug, Clone, Copy, Default)]
pub struct StabilizerBackend;

impl ExecutionBackend for StabilizerBackend {
    fn capabilities(&self) -> &BackendCapabilities {
        stabilizer_capabilities()
    }

    fn validate_request(
        &self,
        circuit: &Circuit,
        request: ExecutionRequest,
    ) -> Result<(), SimulationError> {
        self.validate(circuit)?;
        match request.mode {
            ExecutionMode::StateVector => {
                Err(SimulationError::UnsupportedExecutionMode { mode: request.mode })
            }
            ExecutionMode::Trajectory | ExecutionMode::Shots { .. } => Ok(()),
        }
    }

    fn execute(
        &self,
        circuit: &Circuit,
        request: ExecutionRequest,
    ) -> Result<ExecutionOutput, SimulationError> {
        self.validate_request(circuit, request)?;
        match request.mode {
            ExecutionMode::StateVector => {
                Err(SimulationError::UnsupportedExecutionMode { mode: request.mode })
            }
            ExecutionMode::Trajectory => Ok(ExecutionOutput::Stabilizer(StabilizerSimulator::run(
                circuit,
                request.seed,
            )?)),
            ExecutionMode::Shots {
                shots,
                output: ShotOutput::Detailed,
            } => Ok(ExecutionOutput::ShotResults(
                StabilizerSimulator::run_shots(circuit, shots, request.seed)?,
            )),
            ExecutionMode::Shots {
                shots,
                output: ShotOutput::AggregatedCounts,
            } => Ok(ExecutionOutput::ShotCounts(
                StabilizerSimulator::run_shots_counts(circuit, shots, request.seed)?,
            )),
        }
    }
}

impl ExecutionBackend for StateVectorBackend {
    fn capabilities(&self) -> &BackendCapabilities {
        statevector_capabilities()
    }

    fn validate_request(
        &self,
        circuit: &Circuit,
        request: ExecutionRequest,
    ) -> Result<(), SimulationError> {
        self.validate(circuit)?;
        match request.mode {
            ExecutionMode::StateVector => {
                if let Some((operation, _)) =
                    circuit
                        .operations
                        .iter()
                        .enumerate()
                        .find(|(_, operation)| {
                            matches!(
                                operation,
                                Operation::Measure { .. } | Operation::Reset { .. }
                            )
                        })
                {
                    return Err(SimulationError::UnsupportedOperationForMode {
                        operation,
                        mode: request.mode,
                    });
                }
                if let Some(feature) = circuit.required_features.first() {
                    return Err(SimulationError::UnsupportedRequiredFeature(feature.clone()));
                }
                Ok(())
            }
            ExecutionMode::Trajectory => Ok(()),
            ExecutionMode::Shots { .. } => {
                Err(SimulationError::UnsupportedExecutionMode { mode: request.mode })
            }
        }
    }

    fn execute(
        &self,
        circuit: &Circuit,
        request: ExecutionRequest,
    ) -> Result<ExecutionOutput, SimulationError> {
        self.validate_request(circuit, request)?;
        match request.mode {
            ExecutionMode::StateVector => {
                Ok(ExecutionOutput::StateVector(run_statevector(circuit)?))
            }
            ExecutionMode::Trajectory => Ok(ExecutionOutput::Trajectory(run_trajectory(
                circuit,
                request.seed,
            )?)),
            ExecutionMode::Shots { .. } => {
                Err(SimulationError::UnsupportedExecutionMode { mode: request.mode })
            }
        }
    }
}

/// Stable identifiers for the built-in execution backends.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum BackendKind {
    StateVector,
    Stabilizer,
}

/// Stable, namespaced identifier for any built-in or externally registered backend.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct BackendId(String);

impl BackendId {
    /// Creates a validated backend identifier such as `cpu.statevector` or
    /// `vendor.cuda`.
    pub fn new(value: impl Into<String>) -> Result<Self, BackendRegistryError> {
        let value = value.into();
        let valid = !value.is_empty()
            && value.len() <= 128
            && value.split('.').count() >= 2
            && value.split('.').all(|segment| {
                !segment.is_empty()
                    && segment.bytes().all(|byte| {
                        byte.is_ascii_lowercase()
                            || byte.is_ascii_digit()
                            || byte == b'-'
                            || byte == b'_'
                    })
            });
        if !valid {
            return Err(BackendRegistryError::InvalidId(value));
        }
        Ok(Self(value))
    }

    pub fn as_str(&self) -> &str {
        &self.0
    }

    fn builtin(kind: BackendKind) -> Self {
        let value = match kind {
            BackendKind::StateVector => "cpu.statevector",
            BackendKind::Stabilizer => "cpu.stabilizer",
        };
        Self(value.to_owned())
    }

    fn builtin_kind(&self) -> Option<BackendKind> {
        match self.as_str() {
            "cpu.statevector" => Some(BackendKind::StateVector),
            "cpu.stabilizer" => Some(BackendKind::Stabilizer),
            _ => None,
        }
    }
}

impl From<BackendKind> for BackendId {
    fn from(kind: BackendKind) -> Self {
        Self::builtin(kind)
    }
}

impl std::fmt::Display for BackendId {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str(self.as_str())
    }
}

#[derive(Debug, Error, PartialEq, Eq)]
pub enum BackendRegistryError {
    #[error("invalid backend identifier: {0}")]
    InvalidId(String),
    #[error("backend identifier is already registered: {0}")]
    DuplicateId(BackendId),
}

struct RegisteredBackend {
    id: BackendId,
    backend: Box<dyn ExecutionBackend>,
}

/// Registry containing the built-in CPU backends and explicitly registered
/// external implementations. Registration order is not a selection policy.
#[derive(Default)]
pub struct BackendRegistry {
    state_vector: StateVectorBackend,
    stabilizer: StabilizerBackend,
    external: Vec<RegisteredBackend>,
}

impl BackendRegistry {
    pub fn new() -> Self {
        Self::default()
    }

    /// Returns the requested built-in backend.
    pub fn get(&self, kind: BackendKind) -> &dyn ExecutionBackend {
        match kind {
            BackendKind::StateVector => &self.state_vector,
            BackendKind::Stabilizer => &self.stabilizer,
        }
    }

    /// Resolves a built-in or externally registered backend by stable ID.
    pub fn get_by_id(&self, id: &BackendId) -> Option<&dyn ExecutionBackend> {
        if let Some(kind) = id.builtin_kind() {
            return Some(self.get(kind));
        }
        self.external
            .iter()
            .find(|registered| registered.id == *id)
            .map(|registered| registered.backend.as_ref())
    }

    /// Registers an owned external backend. IDs must be globally unique within
    /// this registry and use a lowercase namespaced form.
    pub fn register<B>(&mut self, id: BackendId, backend: B) -> Result<(), BackendRegistryError>
    where
        B: ExecutionBackend + 'static,
    {
        if id.builtin_kind().is_some() || self.external.iter().any(|registered| registered.id == id)
        {
            return Err(BackendRegistryError::DuplicateId(id));
        }
        self.external.push(RegisteredBackend {
            id,
            backend: Box::new(backend),
        });
        Ok(())
    }

    /// Returns stable IDs for all available backends. Built-ins are listed
    /// first; external registration order is preserved for enumeration only.
    pub fn ids(&self) -> Vec<BackendId> {
        let mut ids = vec![
            BackendId::builtin(BackendKind::StateVector),
            BackendId::builtin(BackendKind::Stabilizer),
        ];
        ids.extend(self.external.iter().map(|registered| registered.id.clone()));
        ids
    }

    /// Lists built-in backends in a stable order.
    pub const fn available() -> &'static [BackendKind] {
        &[BackendKind::StateVector, BackendKind::Stabilizer]
    }

    pub fn validate_request_by_id(
        &self,
        id: &BackendId,
        circuit: &Circuit,
        request: ExecutionRequest,
    ) -> Result<(), SimulationError> {
        self.get_by_id(id)
            .ok_or(SimulationError::UnknownBackend)?
            .validate_request(circuit, request)
    }

    pub fn execute_by_id(
        &self,
        id: &BackendId,
        circuit: &Circuit,
        request: ExecutionRequest,
    ) -> Result<ExecutionOutput, SimulationError> {
        self.get_by_id(id)
            .ok_or(SimulationError::UnknownBackend)?
            .execute(circuit, request)
    }

    /// Checks a complete request against a built-in backend.
    pub fn validate_request(
        &self,
        kind: BackendKind,
        circuit: &Circuit,
        request: ExecutionRequest,
    ) -> Result<(), SimulationError> {
        self.get(kind).validate_request(circuit, request)
    }

    /// Executes using an explicitly selected built-in backend.
    pub fn execute(
        &self,
        kind: BackendKind,
        circuit: &Circuit,
        request: ExecutionRequest,
    ) -> Result<ExecutionOutput, SimulationError> {
        self.get(kind).execute(circuit, request)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use quosep_qci::Control;

    fn circuit(num_qubits: u32) -> Circuit {
        Circuit::new(num_qubits)
    }

    fn push_gate(circuit: &mut Circuit, gate: Gate, targets: Vec<u32>) {
        circuit
            .operations
            .push(Operation::Gate(GateOperation::new(gate, targets)));
    }

    fn push_controlled(circuit: &mut Circuit, gate: Gate, target: u32, control: u32, value: bool) {
        let mut operation = GateOperation::new(gate, vec![target]);
        operation.controls.push(Control {
            qubit: control,
            value,
        });
        circuit.operations.push(Operation::Gate(operation));
    }

    #[test]
    fn packed_bits_cover_word_boundaries() {
        for width in [0usize, 1, 63, 64, 65, 127, 128, 129] {
            let mut bits = PackedBits::zeroed(width).unwrap();
            for index in 0..width {
                bits.set(index, index % 3 == 0);
            }
            for index in 0..width {
                assert_eq!(
                    bits.get(index),
                    index % 3 == 0,
                    "width={width}, index={index}"
                );
            }
            if width > 1 {
                bits.swap(0, width - 1);
                assert_eq!(bits.get(0), (width - 1) % 3 == 0);
                assert!(bits.get(width - 1));
            }
            let clone = bits.clone();
            let expected_mod4 = (0..width).filter(|&index| index % 3 == 0).count() as u8 & 3;
            assert_eq!(bits.intersection_count_mod4(&clone), expected_mod4);
            bits.xor_assign(&clone);
            assert_eq!(bits.first_set(), None);
            assert!(!bits.intersection_parity(&clone));
        }
    }

    #[test]
    fn packed_tableau_operates_across_u64_boundary() {
        let mut input = circuit(65);
        input.num_clbits = 1;
        push_gate(&mut input, Gate::H, vec![64]);
        input.operations.push(Operation::Measure {
            qubit: 64,
            target: 0,
            op_id: None,
        });

        let result = StabilizerSimulator::run(&input, 0xA55A).unwrap();
        assert_eq!(result.classical_bits.len(), 1);
        assert!(result
            .stabilizer_generators
            .iter()
            .any(|row| row.len() == 66
                && matches!(row.as_bytes()[0], b'+' | b'-')
                && row.as_bytes()[1] == b'Z'
                && row.as_bytes()[2..].iter().all(|byte| *byte == b'I')));
    }

    #[test]
    fn run_shots_is_reproducible_and_returns_independent_results() {
        let mut input = circuit(1);
        input.num_clbits = 1;
        push_gate(&mut input, Gate::H, vec![0]);
        input.operations.push(Operation::Measure {
            qubit: 0,
            target: 0,
            op_id: None,
        });

        let first = StabilizerSimulator::run_shots(&input, 256, 0x5153_484F_5453).unwrap();
        let replay = StabilizerSimulator::run_shots(&input, 256, 0x5153_484F_5453).unwrap();
        assert_eq!(first, replay);
        assert_eq!(first.len(), 256);

        let ones = first.iter().filter(|shot| shot.classical_bits[0]).count();
        assert!((96..=160).contains(&ones), "observed {ones} ones");
        assert!(StabilizerSimulator::run_shots(&input, 0, 7)
            .unwrap()
            .is_empty());
    }

    #[test]
    fn run_shots_counts_aggregate_bitstrings_and_probabilities() {
        let mut input = circuit(2);
        input.num_clbits = 2;
        push_gate(&mut input, Gate::H, vec![0]);
        push_gate(&mut input, Gate::Cz, vec![0, 1]);
        input.operations.push(Operation::Measure {
            qubit: 0,
            target: 0,
            op_id: None,
        });
        input.operations.push(Operation::Measure {
            qubit: 1,
            target: 1,
            op_id: None,
        });

        let result = StabilizerSimulator::run_shots_counts(&input, 512, 0x434F_554E_5453).unwrap();
        assert_eq!(result.shots, 512);
        assert_eq!(result.counts.values().sum::<usize>(), 512);
        assert_eq!(result.counts.len(), 2);
        assert!(result.counts.contains_key(&vec![false, false]));
        assert!(result.counts.contains_key(&vec![true, false]));
        assert!((result.probability(&[false, false]).unwrap() - 0.5).abs() < 0.1);
        assert!(result.probability(&[true, true]).is_none());
    }

    #[test]
    fn run_shots_counts_matches_detailed_shot_aggregation() {
        let mut input = circuit(2);
        input.num_clbits = 2;
        push_gate(&mut input, Gate::H, vec![0]);
        push_gate(&mut input, Gate::Cz, vec![0, 1]);
        input.operations.push(Operation::Measure {
            qubit: 0,
            target: 0,
            op_id: None,
        });
        input.operations.push(Operation::Measure {
            qubit: 1,
            target: 1,
            op_id: None,
        });

        let detailed = StabilizerSimulator::run_shots(&input, 128, 99).unwrap();
        let counts = StabilizerSimulator::run_shots_counts(&input, 128, 99).unwrap();
        let mut expected = BTreeMap::new();
        for shot in detailed {
            *expected.entry(shot.classical_bits).or_insert(0usize) += 1;
        }
        assert_eq!(counts.counts, expected);
    }

    #[test]
    fn run_shots_counts_handles_zero_shots_and_preflights() {
        let input = circuit(1);
        let empty = StabilizerSimulator::run_shots_counts(&input, 0, 7).unwrap();
        assert_eq!(empty.shots, 0);
        assert!(empty.counts.is_empty());
        assert_eq!(empty.probability(&[]), None);

        let mut invalid = circuit(1);
        push_gate(&mut invalid, Gate::T, vec![0]);
        assert!(matches!(
            StabilizerSimulator::run_shots_counts(&invalid, 0, 7),
            Err(SimulationError::BackendUnsupportedGate {
                operation: 0,
                gate: Gate::T
            })
        ));
    }

    #[test]
    fn run_shots_preflights_unsupported_operations_even_for_zero_shots() {
        let mut input = circuit(1);
        push_gate(&mut input, Gate::T, vec![0]);
        assert!(matches!(
            StabilizerSimulator::run_shots(&input, 0, 7),
            Err(SimulationError::BackendUnsupportedGate {
                operation: 0,
                gate: Gate::T
            })
        ));
    }

    #[test]
    fn computational_basis_measurements_are_deterministic() {
        let mut input = circuit(2);
        input.num_clbits = 2;
        push_gate(&mut input, Gate::X, vec![1]);
        input.operations.push(Operation::Measure {
            qubit: 0,
            target: 0,
            op_id: None,
        });
        input.operations.push(Operation::Measure {
            qubit: 1,
            target: 1,
            op_id: None,
        });

        let result = StabilizerSimulator::run(&input, 123).unwrap();
        assert_eq!(result.classical_bits, vec![false, true]);
        assert_eq!(result.measurements.len(), 2);
    }

    #[test]
    fn stabilizer_executes_selected_classical_branch() {
        use quosep_qci::ClassicalExpression;

        let mut input = circuit(2);
        input.num_clbits = 2;
        input
            .required_features
            .extend(["dynamic.measurement".into(), "dynamic.classical_if".into()]);
        push_gate(&mut input, Gate::X, vec![0]);
        input.operations.push(Operation::Measure {
            qubit: 0,
            target: 0,
            op_id: None,
        });
        let then_block =
            input.add_block(vec![Operation::Gate(GateOperation::new(Gate::X, vec![1]))]);
        input.operations.push(Operation::IfElse {
            condition: ClassicalExpression::bit(0),
            then_block,
            else_block: None,
            op_id: None,
        });
        input.operations.push(Operation::Measure {
            qubit: 1,
            target: 1,
            op_id: None,
        });

        let result = StabilizerSimulator::run(&input, 11).unwrap();
        assert_eq!(result.classical_bits, vec![true, true]);
        assert_eq!(
            result
                .measurements
                .iter()
                .map(|item| item.operation_index)
                .collect::<Vec<_>>(),
            vec![1, 4]
        );
    }

    #[test]
    fn stabilizer_executes_nested_classical_blocks() {
        use quosep_qci::ClassicalExpression;

        let mut input = circuit(3);
        input.num_clbits = 3;
        input
            .required_features
            .extend(["dynamic.measurement".into(), "dynamic.classical_if".into()]);
        push_gate(&mut input, Gate::X, vec![0]);
        push_gate(&mut input, Gate::X, vec![1]);
        input.operations.push(Operation::Measure {
            qubit: 0,
            target: 0,
            op_id: None,
        });
        let inner_then =
            input.add_block(vec![Operation::Gate(GateOperation::new(Gate::X, vec![2]))]);
        let outer_then = input.add_block(vec![
            Operation::Measure {
                qubit: 1,
                target: 1,
                op_id: None,
            },
            Operation::IfElse {
                condition: ClassicalExpression::bit(1),
                then_block: inner_then,
                else_block: None,
                op_id: None,
            },
        ]);
        input.operations.push(Operation::IfElse {
            condition: ClassicalExpression::bit(0),
            then_block: outer_then,
            else_block: None,
            op_id: None,
        });
        input.operations.push(Operation::Measure {
            qubit: 2,
            target: 2,
            op_id: None,
        });

        let result = StabilizerSimulator::run(&input, 17).unwrap();
        assert_eq!(result.classical_bits, vec![true, true, true]);
        assert_eq!(
            result
                .measurements
                .iter()
                .map(|item| item.operation_index)
                .collect::<Vec<_>>(),
            vec![2, 4, 7]
        );
    }

    #[test]
    fn stabilizer_else_branch_and_shot_counts_use_current_classical_bits() {
        use quosep_qci::ClassicalExpression;

        let mut input = circuit(2);
        input.num_clbits = 2;
        input
            .required_features
            .extend(["dynamic.measurement".into(), "dynamic.classical_if".into()]);
        input.operations.push(Operation::Measure {
            qubit: 0,
            target: 0,
            op_id: None,
        });
        let then_block =
            input.add_block(vec![Operation::Gate(GateOperation::new(Gate::X, vec![1]))]);
        let else_block =
            input.add_block(vec![Operation::Gate(GateOperation::new(Gate::X, vec![1]))]);
        input.operations.push(Operation::IfElse {
            condition: ClassicalExpression::bit(0),
            then_block,
            else_block: Some(else_block),
            op_id: None,
        });
        input.operations.push(Operation::Measure {
            qubit: 1,
            target: 1,
            op_id: None,
        });
        let counts = StabilizerSimulator::run_shots_counts(&input, 8, 99).unwrap();
        assert_eq!(counts.counts.get(&vec![false, true]), Some(&8));
    }

    #[test]
    fn hadamard_measurement_is_seeded_and_balanced() {
        let mut input = circuit(1);
        input.num_clbits = 1;
        push_gate(&mut input, Gate::H, vec![0]);
        input.operations.push(Operation::Measure {
            qubit: 0,
            target: 0,
            op_id: None,
        });

        let first = StabilizerSimulator::run(&input, 99).unwrap();
        let replay = StabilizerSimulator::run(&input, 99).unwrap();
        assert_eq!(first, replay);

        let ones = (0..512)
            .filter(|seed| {
                StabilizerSimulator::run(&input, *seed)
                    .unwrap()
                    .classical_bits[0]
            })
            .count();
        assert!((210..=302).contains(&ones), "observed {ones} ones");
    }

    #[test]
    fn bell_pair_measurements_are_correlated() {
        let mut input = circuit(2);
        input.num_clbits = 2;
        push_gate(&mut input, Gate::H, vec![0]);
        push_controlled(&mut input, Gate::X, 1, 0, true);
        input.operations.push(Operation::Measure {
            qubit: 0,
            target: 0,
            op_id: None,
        });
        input.operations.push(Operation::Measure {
            qubit: 1,
            target: 1,
            op_id: None,
        });

        for seed in 0..64 {
            let result = StabilizerSimulator::run(&input, seed).unwrap();
            assert_eq!(result.classical_bits[0], result.classical_bits[1]);
        }
    }

    #[test]
    fn deterministic_measurement_can_require_a_product_of_generators() {
        let mut input = circuit(2);
        input.num_clbits = 2;
        push_gate(&mut input, Gate::H, vec![0]);
        push_controlled(&mut input, Gate::X, 1, 0, true);
        // Measuring qubit 1 first leaves generators Z_1 and ±Z_0 Z_1.
        // The fixed value of Z_0 is only visible from their product.
        input.operations.push(Operation::Measure {
            qubit: 1,
            target: 0,
            op_id: None,
        });
        input.operations.push(Operation::Measure {
            qubit: 0,
            target: 1,
            op_id: None,
        });

        for seed in 0..64 {
            let result = StabilizerSimulator::run(&input, seed).unwrap();
            assert_eq!(result.classical_bits[0], result.classical_bits[1]);
        }
    }

    #[test]
    fn measurement_workspace_reuses_rows_across_random_and_deterministic_shots() {
        let mut input = circuit(2);
        input.num_clbits = 3;
        push_gate(&mut input, Gate::H, vec![0]);
        push_controlled(&mut input, Gate::X, 1, 0, true);
        for (qubit, target) in [(0, 0), (1, 1), (1, 2)] {
            input.operations.push(Operation::Measure {
                qubit,
                target,
                op_id: None,
            });
        }

        let counts =
            StabilizerSimulator::run_shots_counts(&input, 256, 0x004D_4541_5355_5245).unwrap();
        assert_eq!(counts.shots, 256);
        assert_eq!(counts.counts.len(), 2);
        assert_eq!(
            counts
                .counts
                .get(&vec![false, false, false])
                .copied()
                .unwrap_or(0)
                + counts
                    .counts
                    .get(&vec![true, true, true])
                    .copied()
                    .unwrap_or(0),
            256
        );
    }

    #[test]
    fn deterministic_measurement_basis_is_cached_until_tableau_changes() {
        let mut simulator = StabilizerSimulator::new(3, 17).unwrap();

        assert!(!simulator.measurement_workspace.basis_valid);
        assert!(!simulator.measure_z(0).unwrap());
        assert!(simulator.measurement_workspace.basis_valid);

        // A deterministic measurement does not change the stabilizer state,
        // so the same elimination basis serves another qubit measurement.
        assert!(!simulator.measure_z(1).unwrap());
        assert!(simulator.measurement_workspace.basis_valid);

        // A gate changes the tableau and invalidates the cached basis.
        let x_gate = GateOperation::new(Gate::X, vec![2]);
        simulator.apply_gate(&x_gate, 0).unwrap();
        assert!(!simulator.measurement_workspace.basis_valid);
        assert!(simulator.measure_z(2).unwrap());
        assert!(simulator.measurement_workspace.basis_valid);

        // A random measurement changes the tableau and invalidates it again.
        let h_gate = GateOperation::new(Gate::H, vec![0]);
        simulator.apply_gate(&h_gate, 1).unwrap();
        assert!(!simulator.measurement_workspace.basis_valid);
        let _ = simulator.measure_z(0).unwrap();
        assert!(!simulator.measurement_workspace.basis_valid);
    }

    #[test]
    fn reset_returns_qubit_to_zero() {
        let mut input = circuit(1);
        input.num_clbits = 1;
        push_gate(&mut input, Gate::X, vec![0]);
        input.operations.push(Operation::Reset {
            qubit: 0,
            op_id: None,
        });
        input.operations.push(Operation::Measure {
            qubit: 0,
            target: 0,
            op_id: None,
        });

        let result = StabilizerSimulator::run(&input, 5).unwrap();
        assert_eq!(result.classical_bits, vec![false]);
    }

    #[test]
    fn negative_control_is_respected() {
        let mut input = circuit(2);
        input.num_clbits = 1;
        push_controlled(&mut input, Gate::X, 1, 0, false);
        input.operations.push(Operation::Measure {
            qubit: 1,
            target: 0,
            op_id: None,
        });
        let result = StabilizerSimulator::run(&input, 1).unwrap();
        assert_eq!(result.classical_bits, vec![true]);
    }

    #[test]
    fn sampled_clifford_distribution_matches_statevector_reference() {
        let mut unitary = circuit(3);
        push_gate(&mut unitary, Gate::H, vec![0]);
        push_gate(&mut unitary, Gate::H, vec![1]);
        push_gate(&mut unitary, Gate::Cz, vec![0, 1]);
        push_gate(&mut unitary, Gate::S, vec![0]);
        push_controlled(&mut unitary, Gate::X, 2, 1, true);
        push_gate(&mut unitary, Gate::H, vec![2]);
        push_gate(&mut unitary, Gate::Sdg, vec![1]);
        push_gate(&mut unitary, Gate::Swap, vec![0, 2]);

        let state = run_statevector(&unitary).unwrap();
        let expected: Vec<f64> = state
            .iter()
            .map(|amplitude| amplitude.re * amplitude.re + amplitude.im * amplitude.im)
            .collect();

        let mut measured = unitary;
        measured.num_clbits = 3;
        for qubit in 0..3 {
            measured.operations.push(Operation::Measure {
                qubit,
                target: qubit,
                op_id: None,
            });
        }

        let shots = 2048usize;
        let mut counts = [0usize; 8];
        for seed in 0..shots as u64 {
            let result = StabilizerSimulator::run(&measured, seed).unwrap();
            let basis_index = result
                .classical_bits
                .iter()
                .enumerate()
                .fold(0usize, |value, (bit, set)| {
                    value | (usize::from(*set) << bit)
                });
            counts[basis_index] += 1;
        }

        for (basis, probability) in expected.iter().enumerate() {
            let observed = counts[basis] as f64 / shots as f64;
            assert!(
                (observed - probability).abs() < 0.04,
                "basis {basis}: expected {probability}, observed {observed}"
            );
        }
    }

    #[test]
    fn non_clifford_gates_are_rejected_before_execution() {
        let mut input = circuit(1);
        push_gate(&mut input, Gate::H, vec![0]);
        push_gate(&mut input, Gate::T, vec![0]);
        assert!(matches!(
            StabilizerSimulator::run(&input, 1),
            Err(SimulationError::BackendUnsupportedGate {
                operation: 1,
                gate: Gate::T
            })
        ));
    }

    struct TestRng(u64);

    impl TestRng {
        fn next(&mut self) -> u64 {
            self.0 = self.0.wrapping_add(0x9E3779B97F4A7C15);
            let mut value = self.0;
            value = (value ^ (value >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
            value = (value ^ (value >> 27)).wrapping_mul(0x94D049BB133111EB);
            value ^ (value >> 31)
        }

        fn index(&mut self, upper: usize) -> usize {
            (self.next() as usize) % upper
        }

        fn bit(&mut self) -> bool {
            self.next() & 1 != 0
        }
    }

    fn randomized_clifford_circuit(seed: u64, num_qubits: u32) -> Circuit {
        let mut rng = TestRng(seed);
        let mut input = circuit(num_qubits);
        let gate_count = 24 + rng.index(33);

        for _ in 0..gate_count {
            let target = rng.index(num_qubits as usize) as u32;
            match rng.index(12) {
                0 => push_gate(&mut input, Gate::H, vec![target]),
                1 => push_gate(&mut input, Gate::S, vec![target]),
                2 => push_gate(&mut input, Gate::Sdg, vec![target]),
                3 => push_gate(&mut input, Gate::X, vec![target]),
                4 => push_gate(&mut input, Gate::Y, vec![target]),
                5 => push_gate(&mut input, Gate::Z, vec![target]),
                6 => push_gate(&mut input, Gate::I, vec![target]),
                7 | 8 => {
                    let mut control = rng.index(num_qubits as usize - 1) as u32;
                    if control >= target {
                        control += 1;
                    }
                    push_controlled(&mut input, Gate::X, target, control, rng.bit());
                }
                9 => {
                    let mut control = rng.index(num_qubits as usize - 1) as u32;
                    if control >= target {
                        control += 1;
                    }
                    push_controlled(&mut input, Gate::Y, target, control, rng.bit());
                }
                10 => {
                    let mut control = rng.index(num_qubits as usize - 1) as u32;
                    if control >= target {
                        control += 1;
                    }
                    push_controlled(&mut input, Gate::Z, target, control, rng.bit());
                }
                _ => {
                    let mut other = rng.index(num_qubits as usize - 1) as u32;
                    if other >= target {
                        other += 1;
                    }
                    if rng.bit() {
                        push_gate(&mut input, Gate::Cz, vec![target, other]);
                    } else {
                        push_gate(&mut input, Gate::Swap, vec![target, other]);
                    }
                }
            }
        }

        input
    }

    fn assert_tableau_invariants(simulator: &StabilizerSimulator) {
        let width = simulator.num_qubits * 2;

        for row in &simulator.generators {
            let y_count = (0..row.x.len)
                .filter(|&q| row.x.get(q) && row.z.get(q))
                .count();
            assert_eq!(
                row.phase & 1,
                y_count as u8 & 1,
                "generator must represent a Hermitian Pauli"
            );
        }

        for left in 0..simulator.generators.len() {
            for right in (left + 1)..simulator.generators.len() {
                let a = &simulator.generators[left];
                let b = &simulator.generators[right];
                let anticommutes = (0..simulator.num_qubits).fold(false, |parity, qubit| {
                    parity ^ (a.x.get(qubit) && b.z.get(qubit)) ^ (a.z.get(qubit) && b.x.get(qubit))
                });
                assert!(!anticommutes, "stabilizer generators must commute");
            }
        }

        let mut basis: Vec<Option<Vec<bool>>> = (0..width).map(|_| None).collect();
        let mut rank = 0usize;
        for row in &simulator.generators {
            let mut vector = (0..row.x.len)
                .map(|q| row.x.get(q))
                .chain((0..row.z.len).map(|q| row.z.get(q)))
                .collect::<Vec<_>>();
            let mut inserted = false;
            for pivot in 0..width {
                if !vector[pivot] {
                    continue;
                }
                if let Some(existing) = &basis[pivot] {
                    for (bit, value) in vector.iter_mut().zip(existing) {
                        *bit ^= *value;
                    }
                } else {
                    basis[pivot] = Some(vector);
                    rank += 1;
                    inserted = true;
                    break;
                }
            }
            assert!(inserted, "stabilizer generators must be independent");
        }
        assert_eq!(rank, simulator.num_qubits);
    }

    #[test]
    fn randomized_clifford_operations_preserve_tableau_invariants() {
        for case in 0..32 {
            let num_qubits = 2 + (case % 4) as u32;
            let input = randomized_clifford_circuit(
                0x5441_424C_4541_5500_u64 ^ (case as u64 * 0x9E37_79B9),
                num_qubits,
            );
            let mut simulator = StabilizerSimulator::new(num_qubits, case as u64).unwrap();
            assert_tableau_invariants(&simulator);

            for (operation_index, operation) in input.operations.iter().enumerate() {
                if let Operation::Gate(gate) = operation {
                    simulator.apply_gate(gate, operation_index).unwrap();
                    assert_tableau_invariants(&simulator);
                }
            }

            for qubit in 0..num_qubits as usize {
                simulator.measure_z(qubit).unwrap();
                assert_tableau_invariants(&simulator);
            }
        }
    }

    #[test]
    fn randomized_clifford_measurement_distributions_match_statevector_reference() {
        const SHOTS: usize = 768;
        const CIRCUITS: usize = 32;

        for case in 0..CIRCUITS {
            let num_qubits = 2 + (case % 4) as u32;
            let unitary = randomized_clifford_circuit(
                0x5143_494d_0000_0000_u64 ^ (case as u64 * 0x9E37_79B9),
                num_qubits,
            );
            let state = run_statevector(&unitary).unwrap();
            let expected: Vec<f64> = state
                .iter()
                .map(|amplitude| amplitude.re * amplitude.re + amplitude.im * amplitude.im)
                .collect();

            let mut measured = unitary;
            measured.num_clbits = num_qubits;
            for qubit in 0..num_qubits {
                measured.operations.push(Operation::Measure {
                    qubit,
                    target: qubit,
                    op_id: None,
                });
            }

            let mut counts = vec![0usize; expected.len()];
            for shot in 0..SHOTS {
                let seed = (case as u64).wrapping_mul(0xD1B5_4A32_D192_ED03)
                    ^ shot as u64
                    ^ 0xA076_1D64_78BD_642F;
                let result = StabilizerSimulator::run(&measured, seed).unwrap();
                let basis = result
                    .classical_bits
                    .iter()
                    .enumerate()
                    .fold(0usize, |value, (bit, set)| {
                        value | (usize::from(*set) << bit)
                    });
                counts[basis] += 1;
            }

            let total_variation = expected
                .iter()
                .enumerate()
                .map(|(basis, probability)| {
                    let observed = counts[basis] as f64 / SHOTS as f64;
                    (observed - probability).abs()
                })
                .sum::<f64>()
                * 0.5;

            assert!(
                total_variation < 0.16,
                "random circuit {case} ({num_qubits} qubits): total variation distance {total_variation:.4}"
            );
        }
    }

    #[test]
    fn controlled_y_matches_pauli_y_on_the_target() {
        let mut input = circuit(2);
        input.num_clbits = 1;
        push_gate(&mut input, Gate::X, vec![0]);
        push_controlled(&mut input, Gate::Y, 1, 0, true);
        input.operations.push(Operation::Measure {
            qubit: 1,
            target: 0,
            op_id: None,
        });
        let result = StabilizerSimulator::run(&input, 7).unwrap();
        assert_eq!(result.classical_bits, vec![true]);
    }
    #[test]
    fn backend_capabilities_validate_independently_of_execution_backend() {
        let mut capabilities = StabilizerSimulator::capabilities();
        capabilities.supported_gates = vec![Gate::I, Gate::X];
        capabilities.max_gate_arity = 1;
        capabilities.supports_controls = false;
        capabilities.supports_measurement = false;
        capabilities.supports_reset = false;
        capabilities.supported_features.clear();

        let mut unsupported_gate = circuit(1);
        push_gate(&mut unsupported_gate, Gate::H, vec![0]);
        assert!(matches!(
            capabilities.validate_circuit(&unsupported_gate),
            Err(SimulationError::BackendUnsupportedGate {
                operation: 0,
                gate: Gate::H
            })
        ));

        let mut controlled = circuit(2);
        push_controlled(&mut controlled, Gate::X, 1, 0, true);
        assert!(matches!(
            capabilities.validate_circuit(&controlled),
            Err(SimulationError::BackendControlsUnsupported(0))
        ));

        capabilities.supports_controls = true;
        capabilities.max_control_count = 0;
        assert!(matches!(
            capabilities.validate_circuit(&controlled),
            Err(SimulationError::BackendControlCountExceeded {
                operation: 0,
                maximum: 0,
                actual: 1
            })
        ));

        let mut arity_limited = StabilizerSimulator::capabilities();
        arity_limited.max_gate_arity = 1;
        let mut two_qubit_gate = circuit(2);
        push_gate(&mut two_qubit_gate, Gate::Cz, vec![0, 1]);
        assert!(matches!(
            arity_limited.validate_circuit(&two_qubit_gate),
            Err(SimulationError::BackendGateArityExceeded {
                operation: 0,
                maximum: 1,
                actual: 2
            })
        ));

        let mut controlled_gate_limited = StabilizerSimulator::capabilities();
        controlled_gate_limited.supported_controlled_gates.clear();
        assert!(matches!(
            controlled_gate_limited.validate_circuit(&controlled),
            Err(SimulationError::UnsupportedControlledGate {
                operation: 0,
                gate: Gate::X
            })
        ));

        let mut negative_control_limited = StabilizerSimulator::capabilities();
        negative_control_limited.supports_negative_controls = false;
        let mut negative_control = circuit(2);
        push_controlled(&mut negative_control, Gate::X, 1, 0, false);
        assert!(matches!(
            negative_control_limited.validate_circuit(&negative_control),
            Err(SimulationError::BackendNegativeControlsUnsupported(0))
        ));

        let mut reset_limited = StabilizerSimulator::capabilities();
        reset_limited.supports_reset = false;
        let mut reset = circuit(1);
        reset.operations.push(Operation::Reset {
            qubit: 0,
            op_id: None,
        });
        assert!(matches!(
            reset_limited.validate_circuit(&reset),
            Err(SimulationError::BackendResetUnsupported(0))
        ));

        let mut feature_limited = StabilizerSimulator::capabilities();
        feature_limited.supported_features.clear();
        let mut required_feature = circuit(1);
        required_feature
            .required_features
            .push("dynamic.measurement".to_owned());
        assert!(matches!(
            feature_limited.validate_circuit(&required_feature),
            Err(SimulationError::UnsupportedRequiredFeature(feature))
                if feature == "dynamic.measurement"
        ));

        let mut measurement = circuit(1);
        measurement.num_clbits = 1;
        measurement.operations.push(Operation::Measure {
            qubit: 0,
            target: 0,
            op_id: None,
        });
        assert!(matches!(
            capabilities.validate_circuit(&measurement),
            Err(SimulationError::BackendMeasurementUnsupported(0))
        ));
    }

    #[test]
    fn statevector_backend_implements_execution_boundary() {
        let backend = StateVectorBackend;
        let circuit = Circuit::new(1);

        assert_eq!(backend.capabilities(), statevector_capabilities());
        backend.validate(&circuit).unwrap();
        assert_eq!(
            backend
                .execute(
                    &circuit,
                    ExecutionRequest::new(ExecutionMode::StateVector, 0)
                )
                .unwrap(),
            ExecutionOutput::StateVector(run_statevector(&circuit).unwrap())
        );

        let mut measured = circuit.clone();
        measured.num_clbits = 1;
        measured.operations.push(Operation::Measure {
            qubit: 0,
            target: 0,
            op_id: None,
        });
        backend.validate(&measured).unwrap();
        assert!(matches!(
            backend.execute(
                &measured,
                ExecutionRequest::new(ExecutionMode::StateVector, 0)
            ),
            Err(SimulationError::UnsupportedOperationForMode {
                operation: 0,
                mode: ExecutionMode::StateVector
            })
        ));
        assert!(matches!(
            backend.execute(
                &measured,
                ExecutionRequest::new(ExecutionMode::Trajectory, 7)
            ),
            Ok(ExecutionOutput::Trajectory(_))
        ));
        assert!(matches!(
            backend.execute(
                &circuit,
                ExecutionRequest::new(
                    ExecutionMode::Shots {
                        shots: 1,
                        output: ShotOutput::AggregatedCounts
                    },
                    7
                )
            ),
            Err(SimulationError::UnsupportedExecutionMode {
                mode: ExecutionMode::Shots { .. }
            })
        ));
    }

    #[test]
    fn request_preflight_checks_mode_specific_semantics_without_execution() {
        let statevector = StateVectorBackend;
        let stabilizer = StabilizerBackend;

        let mut measured = circuit(1);
        measured.num_clbits = 1;
        measured.operations.push(Operation::Measure {
            qubit: 0,
            target: 0,
            op_id: None,
        });
        let statevector_request = ExecutionRequest::new(ExecutionMode::StateVector, 17);
        assert!(matches!(
            statevector.validate_request(&measured, statevector_request),
            Err(SimulationError::UnsupportedOperationForMode {
                operation: 0,
                mode: ExecutionMode::StateVector
            })
        ));
        assert!(statevector
            .validate_request(
                &measured,
                ExecutionRequest::new(ExecutionMode::Trajectory, 17)
            )
            .is_ok());
        assert!(matches!(
            statevector.validate_request(
                &circuit(1),
                ExecutionRequest::new(
                    ExecutionMode::Shots {
                        shots: 1,
                        output: ShotOutput::Detailed
                    },
                    17
                )
            ),
            Err(SimulationError::UnsupportedExecutionMode {
                mode: ExecutionMode::Shots { .. }
            })
        ));

        assert!(matches!(
            stabilizer.validate_request(&circuit(1), statevector_request),
            Err(SimulationError::UnsupportedExecutionMode {
                mode: ExecutionMode::StateVector
            })
        ));
        assert!(stabilizer
            .validate_request(
                &measured,
                ExecutionRequest::new(ExecutionMode::Trajectory, 17)
            )
            .is_ok());
        assert!(stabilizer
            .validate_request(
                &measured,
                ExecutionRequest::new(
                    ExecutionMode::Shots {
                        shots: 0,
                        output: ShotOutput::AggregatedCounts
                    },
                    17
                )
            )
            .is_ok());

        let mut reset = circuit(1);
        reset.operations.push(Operation::Reset {
            qubit: 0,
            op_id: None,
        });
        assert!(matches!(
            statevector.validate_request(&reset, statevector_request),
            Err(SimulationError::UnsupportedOperationForMode { operation: 0, .. })
        ));
    }

    #[test]
    fn registry_exposes_side_effect_free_request_preflight() {
        let registry = BackendRegistry::new();
        let circuit = circuit(1);
        let request = ExecutionRequest::new(ExecutionMode::Trajectory, 5);
        assert!(registry
            .validate_request(BackendKind::StateVector, &circuit, request)
            .is_ok());
        assert!(registry
            .validate_request(BackendKind::Stabilizer, &circuit, request)
            .is_ok());
        assert!(matches!(
            registry.validate_request(
                BackendKind::Stabilizer,
                &circuit,
                ExecutionRequest::new(ExecutionMode::StateVector, 5)
            ),
            Err(SimulationError::UnsupportedExecutionMode { .. })
        ));
    }

    #[test]
    fn registry_registers_and_dispatches_external_backends_by_stable_id() {
        let mut registry = BackendRegistry::new();
        let id = BackendId::new("vendor.reference").unwrap();
        registry.register(id.clone(), StateVectorBackend).unwrap();

        assert!(registry.get_by_id(&id).is_some());
        assert!(registry.ids().contains(&id));

        let request = ExecutionRequest::new(ExecutionMode::Trajectory, 123);
        assert!(registry
            .validate_request_by_id(&id, &circuit(1), request)
            .is_ok());
        assert!(matches!(
            registry.execute_by_id(&id, &circuit(1), request),
            Ok(ExecutionOutput::Trajectory(_))
        ));
        assert!(matches!(
            registry.register(id.clone(), StateVectorBackend),
            Err(BackendRegistryError::DuplicateId(_))
        ));
    }

    #[test]
    fn backend_ids_require_lowercase_namespaced_identifiers() {
        assert!(BackendId::new("vendor.cuda").is_ok());
        assert!(BackendId::new("cpu.statevector").is_ok());
        assert!(BackendId::new("CUDA").is_err());
        assert!(BackendId::new("vendor").is_err());
        assert!(BackendId::new("vendor..cuda").is_err());
    }

    #[test]
    fn unknown_backend_id_is_reported_without_panicking() {
        let registry = BackendRegistry::new();
        let unknown = BackendId::new("vendor.missing").unwrap();
        assert!(matches!(
            registry.validate_request_by_id(
                &unknown,
                &circuit(1),
                ExecutionRequest::new(ExecutionMode::Trajectory, 0)
            ),
            Err(SimulationError::UnknownBackend)
        ));
    }

    #[test]
    fn registry_selects_backends_explicitly_and_dispatches_requests() {
        let registry = BackendRegistry::new();
        assert_eq!(
            BackendRegistry::available(),
            &[BackendKind::StateVector, BackendKind::Stabilizer]
        );

        let circuit = Circuit::new(1);
        let state = registry
            .execute(
                BackendKind::StateVector,
                &circuit,
                ExecutionRequest::new(ExecutionMode::StateVector, 0),
            )
            .unwrap();
        assert!(matches!(state, ExecutionOutput::StateVector(_)));

        let stabilizer = registry
            .execute(
                BackendKind::Stabilizer,
                &circuit,
                ExecutionRequest::new(ExecutionMode::Trajectory, 0),
            )
            .unwrap();
        assert!(matches!(stabilizer, ExecutionOutput::Stabilizer(_)));
    }

    #[test]
    fn backend_trait_matches_stabilizer_entry_points() {
        let backend = StabilizerBackend;
        let circuit = Circuit::new(1);

        assert_eq!(backend.capabilities(), &StabilizerSimulator::capabilities());
        backend.validate(&circuit).unwrap();
        assert_eq!(
            backend
                .execute(
                    &circuit,
                    ExecutionRequest::new(ExecutionMode::Trajectory, 42)
                )
                .unwrap(),
            ExecutionOutput::Stabilizer(StabilizerSimulator::run(&circuit, 42).unwrap())
        );
        assert!(matches!(
            backend.execute(
                &circuit,
                ExecutionRequest::new(
                    ExecutionMode::Shots {
                        shots: 8,
                        output: ShotOutput::Detailed
                    },
                    42
                )
            ),
            Ok(ExecutionOutput::ShotResults(results)) if results.len() == 8
        ));
        assert!(matches!(
            backend.execute(
                &circuit,
                ExecutionRequest::new(
                    ExecutionMode::Shots {
                        shots: 8,
                        output: ShotOutput::AggregatedCounts
                    },
                    42
                )
            ),
            Ok(ExecutionOutput::ShotCounts(ShotCounts { shots: 8, .. }))
        ));
    }
}
