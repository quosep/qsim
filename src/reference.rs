use crate::MeasurementResult;
use num_complex::Complex64;
use quosep_qci::{
    Circuit, ClassicalExpressionError, Control, Gate, GateOperation, Operation, ParameterValue,
    ValidationError,
};
use thiserror::Error;

#[derive(Debug, Error)]
pub enum ExecutionError {
    #[error("cannot allocate state vector for {0} qubits")]
    TooManyQubits(u32),
    #[error("state-vector allocation failed: {0}")]
    AllocationFailed(String),
    #[error("invalid circuit: {0}")]
    InvalidCircuit(#[from] ValidationError),
    #[error("operation {0}: non-unitary or dynamic-control operation is not supported by the state-vector runner")]
    UnsupportedOperation(usize),
    #[error("invalid classical expression during trajectory execution: {0}")]
    ClassicalExpression(#[from] ClassicalExpressionError),
    #[error("unsupported required QCI feature: {0}")]
    UnsupportedRequiredFeature(String),
    #[error("symbolic gate parameter reached execution without binding")]
    UnresolvedSymbolicParameter,
    #[error("invalid quantum state encountered during trajectory execution")]
    InvalidState,
}

#[derive(Debug, Clone, PartialEq)]
pub struct TrajectoryResult {
    pub state: Vec<Complex64>,
    pub classical_bits: Vec<bool>,
    pub measurements: Vec<MeasurementResult>,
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
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D049BB133111EB);
        z ^ (z >> 31)
    }
    fn next_f64(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64) * (1.0 / 9007199254740992.0)
    }
}

fn validate_required_features(circuit: &Circuit, supported: &[&str]) -> Result<(), ExecutionError> {
    for feature in &circuit.required_features {
        if !supported.contains(&feature.as_str()) {
            return Err(ExecutionError::UnsupportedRequiredFeature(feature.clone()));
        }
    }
    Ok(())
}

/// Executes a single deterministic trajectory. The seed initializes the
/// reference runner's SplitMix64 stream; the circuit itself stores no RNG state.
pub fn run_trajectory(circuit: &Circuit, seed: u64) -> Result<TrajectoryResult, ExecutionError> {
    circuit.validate().map_err(ExecutionError::InvalidCircuit)?;
    validate_required_features(
        circuit,
        &[
            "dynamic.measurement",
            "dynamic.reset",
            "dynamic.classical_if",
        ],
    )?;
    if circuit.num_qubits >= usize::BITS {
        return Err(ExecutionError::TooManyQubits(circuit.num_qubits));
    }
    let dimension = 1usize
        .checked_shl(circuit.num_qubits)
        .ok_or(ExecutionError::TooManyQubits(circuit.num_qubits))?;
    let mut state = Vec::new();
    state
        .try_reserve_exact(dimension)
        .map_err(|e| ExecutionError::AllocationFailed(e.to_string()))?;
    state.resize(dimension, Complex64::new(0.0, 0.0));
    state[0] = Complex64::new(1.0, 0.0);

    let mut classical_bits = Vec::new();
    classical_bits
        .try_reserve_exact(circuit.num_clbits as usize)
        .map_err(|e| ExecutionError::AllocationFailed(e.to_string()))?;
    classical_bits.resize(circuit.num_clbits as usize, false);

    let mut rng = SplitMix64::new(seed);
    let mut measurements = Vec::new();
    execute_trajectory_operations(
        circuit,
        &circuit.operations,
        0,
        &mut state,
        &mut classical_bits,
        &mut rng,
        &mut measurements,
    )?;
    Ok(TrajectoryResult {
        state,
        classical_bits,
        measurements,
    })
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

fn execute_trajectory_operations(
    circuit: &Circuit,
    operations: &[Operation],
    base_index: usize,
    state: &mut [Complex64],
    classical_bits: &mut [bool],
    rng: &mut SplitMix64,
    measurements: &mut Vec<MeasurementResult>,
) -> Result<(), ExecutionError> {
    let mut operation_index = base_index;
    for operation in operations {
        match operation {
            Operation::Gate(gate) => {
                apply_gate(state, gate)?;
                operation_index += 1;
            }
            Operation::Barrier { .. } => operation_index += 1,
            Operation::Measure { qubit, target, .. } => {
                let value = sample_and_collapse(state, *qubit, rng)?;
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
                if sample_and_collapse(state, *qubit, rng)? {
                    apply_gate(state, &GateOperation::new(Gate::X, vec![*qubit]))?;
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
                    execute_trajectory_operations(
                        circuit,
                        then_operations,
                        then_index,
                        state,
                        classical_bits,
                        rng,
                        measurements,
                    )?;
                } else {
                    execute_trajectory_operations(
                        circuit,
                        else_operations,
                        else_index,
                        state,
                        classical_bits,
                        rng,
                        measurements,
                    )?;
                }
                operation_index = else_index + operation_span(circuit, else_operations);
            }
        }
    }
    Ok(())
}

fn sample_and_collapse(
    state: &mut [Complex64],
    qubit: u32,
    rng: &mut SplitMix64,
) -> Result<bool, ExecutionError> {
    let mask = 1usize << qubit;
    let total: f64 = state.iter().map(|a| a.norm_sqr()).sum();
    if !total.is_finite() || total <= 0.0 {
        return Err(ExecutionError::InvalidState);
    }
    let one: f64 = state
        .iter()
        .enumerate()
        .filter(|(index, _)| index & mask != 0)
        .map(|(_, amplitude)| amplitude.norm_sqr())
        .sum();
    let probability_one = (one / total).clamp(0.0, 1.0);
    let outcome = rng.next_f64() < probability_one;
    let branch_probability = if outcome {
        probability_one
    } else {
        1.0 - probability_one
    };
    if branch_probability <= 0.0 {
        return Err(ExecutionError::InvalidState);
    }
    let normalization = (total * branch_probability).sqrt();
    for (index, amplitude) in state.iter_mut().enumerate() {
        if ((index & mask) != 0) == outcome {
            *amplitude /= normalization;
        } else {
            *amplitude = Complex64::new(0.0, 0.0);
        }
    }
    Ok(outcome)
}

/// Exact small state-vector reference runner. Qubit 0 is the least-significant bit.
pub fn run_statevector(circuit: &Circuit) -> Result<Vec<Complex64>, ExecutionError> {
    circuit.validate().map_err(ExecutionError::InvalidCircuit)?;
    validate_required_features(circuit, &[])?;
    if circuit.num_qubits >= usize::BITS {
        return Err(ExecutionError::TooManyQubits(circuit.num_qubits));
    }
    if let Some((index, _)) = circuit.operations.iter().enumerate().find(|(_, op)| {
        matches!(
            op,
            Operation::Measure { .. } | Operation::Reset { .. } | Operation::IfElse { .. }
        )
    }) {
        return Err(ExecutionError::UnsupportedOperation(index));
    }
    let size = 1usize
        .checked_shl(circuit.num_qubits)
        .ok_or(ExecutionError::TooManyQubits(circuit.num_qubits))?;
    let mut state = Vec::new();
    state
        .try_reserve_exact(size)
        .map_err(|e| ExecutionError::AllocationFailed(e.to_string()))?;
    state.resize(size, Complex64::new(0.0, 0.0));
    state[0] = Complex64::new(1.0, 0.0);
    for (index, op) in circuit.operations.iter().enumerate() {
        match op {
            Operation::Gate(g) => apply_gate(&mut state, g)?,
            Operation::Barrier { .. } => {}
            Operation::Measure { .. } | Operation::Reset { .. } | Operation::IfElse { .. } => {
                return Err(ExecutionError::UnsupportedOperation(index))
            }
        }
    }
    Ok(state)
}

fn controls_match(index: usize, controls: &[Control]) -> bool {
    controls
        .iter()
        .all(|c| (((index >> c.qubit) & 1) != 0) == c.value)
}

fn apply_gate(state: &mut [Complex64], op: &GateOperation) -> Result<(), ExecutionError> {
    let a = op.targets[0] as usize;
    match op.gate {
        Gate::Cz => {
            let b = op.targets[1] as usize;
            for (i, amplitude) in state.iter_mut().enumerate() {
                if ((i >> a) & 1) == 1 && ((i >> b) & 1) == 1 && controls_match(i, &op.controls) {
                    *amplitude = -*amplitude;
                }
            }
        }
        Gate::Swap => {
            let b = op.targets[1] as usize;
            for i in 0..state.len() {
                if ((i >> a) & 1) == 0 && ((i >> b) & 1) == 1 && controls_match(i, &op.controls) {
                    state.swap(i, i ^ (1usize << a) ^ (1usize << b));
                }
            }
        }
        gate => {
            let theta = if op.parameter_values.is_empty() {
                op.params
                    .first()
                    .map(|parameter| parameter.value)
                    .unwrap_or(0.0)
            } else {
                match op.parameter_values.first() {
                    Some(ParameterValue::Numeric(parameter)) => parameter.value,
                    Some(ParameterValue::Expression(_)) => {
                        return Err(ExecutionError::UnresolvedSymbolicParameter)
                    }
                    None => 0.0,
                }
            };
            let m = matrix(gate, theta);
            let mask = 1usize << a;
            for base in 0..state.len() {
                if base & mask == 0 && controls_match(base, &op.controls) {
                    let i0 = base;
                    let i1 = base | mask;
                    let v0 = state[i0];
                    let v1 = state[i1];
                    state[i0] = m[0][0] * v0 + m[0][1] * v1;
                    state[i1] = m[1][0] * v0 + m[1][1] * v1;
                }
            }
        }
    }
    Ok(())
}

fn matrix(g: Gate, theta: f64) -> [[Complex64; 2]; 2] {
    let z = Complex64::new(0.0, 0.0);
    let o = Complex64::new(1.0, 0.0);
    let i = Complex64::new(0.0, 1.0);
    let mi = -i;
    match g {
        Gate::I => [[o, z], [z, o]],
        Gate::X => [[z, o], [o, z]],
        Gate::Y => [[z, mi], [i, z]],
        Gate::Z => [[o, z], [z, -o]],
        Gate::H => {
            let h = Complex64::new(std::f64::consts::FRAC_1_SQRT_2, 0.0);
            [[h, h], [h, -h]]
        }
        Gate::S => [[o, z], [z, i]],
        Gate::Sdg => [[o, z], [z, -i]],
        Gate::T => [
            [o, z],
            [z, Complex64::from_polar(1.0, std::f64::consts::FRAC_PI_4)],
        ],
        Gate::Tdg => [
            [o, z],
            [z, Complex64::from_polar(1.0, -std::f64::consts::FRAC_PI_4)],
        ],
        Gate::Rx => {
            let c = (theta / 2.0).cos();
            let s = (theta / 2.0).sin();
            let a = Complex64::new(c, 0.0);
            let b = Complex64::new(0.0, -s);
            [[a, b], [b, a]]
        }
        Gate::Ry => {
            let c = (theta / 2.0).cos();
            let s = (theta / 2.0).sin();
            [
                [Complex64::new(c, 0.0), Complex64::new(-s, 0.0)],
                [Complex64::new(s, 0.0), Complex64::new(c, 0.0)],
            ]
        }
        Gate::Rz => [
            [Complex64::from_polar(1.0, -theta / 2.0), z],
            [z, Complex64::from_polar(1.0, theta / 2.0)],
        ],
        Gate::Cz | Gate::Swap => unreachable!(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use quosep_qci::{ExpressionType, Parameter, ParameterExpression, ValidationError};

    fn close(left: Complex64, right: Complex64) {
        assert!((left - right).norm() < 1.0e-12, "{left:?} != {right:?}");
    }

    #[test]
    fn q0_is_least_significant_bit() {
        let mut circuit = Circuit::new(2);
        circuit
            .operations
            .push(Operation::Gate(GateOperation::new(Gate::X, vec![0])));
        let state = run_statevector(&circuit).unwrap();
        close(state[1], Complex64::new(1.0, 0.0));
        close(state[0], Complex64::new(0.0, 0.0));
    }

    #[test]
    fn controlled_and_negative_controlled_x_work() {
        let mut circuit = Circuit::new(2);
        circuit
            .operations
            .push(Operation::Gate(GateOperation::new(Gate::X, vec![0])));
        let mut controlled = GateOperation::new(Gate::X, vec![1]);
        controlled.controls.push(Control {
            qubit: 0,
            value: true,
        });
        circuit.operations.push(Operation::Gate(controlled));
        close(
            run_statevector(&circuit).unwrap()[3],
            Complex64::new(1.0, 0.0),
        );

        let mut negative = Circuit::new(2);
        let mut gate = GateOperation::new(Gate::X, vec![1]);
        gate.controls.push(Control {
            qubit: 0,
            value: false,
        });
        negative.operations.push(Operation::Gate(gate));
        let state = run_statevector(&negative).unwrap();
        close(state[2], Complex64::new(1.0, 0.0));
        close(state[0], Complex64::new(0.0, 0.0));
    }

    #[test]
    fn supported_single_qubit_gates_preserve_state_norm() {
        let gates = [
            (Gate::I, vec![]),
            (Gate::X, vec![]),
            (Gate::Y, vec![]),
            (Gate::Z, vec![]),
            (Gate::H, vec![]),
            (Gate::S, vec![]),
            (Gate::Sdg, vec![]),
            (Gate::T, vec![]),
            (Gate::Tdg, vec![]),
            (Gate::Rx, vec![Parameter::angle_radians(0.731)]),
            (Gate::Ry, vec![Parameter::angle_radians(-1.217)]),
            (Gate::Rz, vec![Parameter::angle_radians(2.413)]),
        ];
        for (gate, params) in gates {
            let mut circuit = Circuit::new(1);
            circuit.operations.push(Operation::Gate(GateOperation {
                gate,
                targets: vec![0],
                params,
                parameter_values: vec![],
                controls: vec![],
                op_id: None,
            }));
            let state = run_statevector(&circuit).unwrap();
            let norm: f64 = state.iter().map(|amplitude| amplitude.norm_sqr()).sum();
            assert!(
                (norm - 1.0).abs() < 1.0e-12,
                "{gate:?} changed norm to {norm}"
            );
        }
    }

    #[test]
    fn cz_and_swap_apply_expected_actions() {
        let mut cz = Circuit::new(2);
        cz.operations
            .push(Operation::Gate(GateOperation::new(Gate::X, vec![1])));
        cz.operations
            .push(Operation::Gate(GateOperation::new(Gate::H, vec![0])));
        cz.operations
            .push(Operation::Gate(GateOperation::new(Gate::Cz, vec![0, 1])));
        let state = run_statevector(&cz).unwrap();
        close(state[2], Complex64::new(1.0 / 2.0_f64.sqrt(), 0.0));
        close(state[3], Complex64::new(-1.0 / 2.0_f64.sqrt(), 0.0));

        let mut swap = Circuit::new(2);
        swap.operations
            .push(Operation::Gate(GateOperation::new(Gate::X, vec![0])));
        swap.operations
            .push(Operation::Gate(GateOperation::new(Gate::Swap, vec![0, 1])));
        close(run_statevector(&swap).unwrap()[2], Complex64::new(1.0, 0.0));
    }

    #[test]
    fn symbolic_parameters_are_rejected_until_bound() {
        let mut circuit = Circuit::new(1);
        circuit.required_features.push("parameters.symbolic".into());
        let mut rotation = GateOperation::new(Gate::Rz, vec![0]);
        rotation
            .parameter_values
            .push(ParameterValue::Expression(ParameterExpression::variable(
                "theta",
                ExpressionType::AngleF64Rad,
            )));
        circuit.operations.push(Operation::Gate(rotation));
        assert!(matches!(
            run_statevector(&circuit),
            Err(ExecutionError::UnsupportedRequiredFeature(feature)) if feature == "parameters.symbolic"
        ));
        assert!(matches!(
            run_trajectory(&circuit, 1),
            Err(ExecutionError::UnsupportedRequiredFeature(feature)) if feature == "parameters.symbolic"
        ));
    }

    #[test]
    fn statevector_executes_canonical_numeric_parameters() {
        let mut circuit = Circuit::new(1);
        let mut rotation = GateOperation::new(Gate::Rx, vec![0]);
        rotation
            .parameter_values
            .push(ParameterValue::Numeric(Parameter::angle_radians(
                std::f64::consts::PI,
            )));
        circuit.operations.push(Operation::Gate(rotation));
        let state = run_statevector(&circuit).unwrap();
        assert!(state[1].norm_sqr() > 1.0 - 1.0e-12);
    }

    #[test]
    fn statevector_runner_rejects_measurement_and_required_features() {
        let mut circuit = Circuit::new(1);
        circuit.num_clbits = 1;
        circuit.operations.push(Operation::Measure {
            qubit: 0,
            target: 0,
            op_id: None,
        });
        assert!(matches!(
            run_statevector(&circuit),
            Err(ExecutionError::UnsupportedOperation(0))
        ));

        let mut feature_circuit = Circuit::new(1);
        feature_circuit
            .required_features
            .push("dynamic.measurement".into());
        assert!(matches!(
            run_statevector(&feature_circuit),
            Err(ExecutionError::UnsupportedRequiredFeature(_))
        ));
    }

    #[test]
    fn seeded_trajectory_collapses_and_replays() {
        let mut circuit = Circuit::new(1);
        circuit.num_clbits = 1;
        circuit
            .operations
            .push(Operation::Gate(GateOperation::new(Gate::H, vec![0])));
        circuit.operations.push(Operation::Measure {
            qubit: 0,
            target: 0,
            op_id: None,
        });
        let first = run_trajectory(&circuit, 0x1234).unwrap();
        let second = run_trajectory(&circuit, 0x1234).unwrap();
        assert_eq!(first, second);
        assert_eq!(first.measurements.len(), 1);
        assert_eq!(first.classical_bits[0], first.measurements[0].value);
        let occupied: Vec<_> = first
            .state
            .iter()
            .enumerate()
            .filter(|(_, amplitude)| amplitude.norm() > 1.0e-12)
            .map(|(index, _)| index)
            .collect();
        assert_eq!(occupied, vec![usize::from(first.measurements[0].value)]);
    }

    #[test]
    fn trajectory_executes_only_the_selected_classical_branch() {
        use quosep_qci::ClassicalExpression;

        let mut circuit = Circuit::new(2);
        circuit.num_clbits = 2;
        circuit
            .required_features
            .extend(["dynamic.measurement".into(), "dynamic.classical_if".into()]);
        circuit
            .operations
            .push(Operation::Gate(GateOperation::new(Gate::X, vec![0])));
        circuit.operations.push(Operation::Measure {
            qubit: 0,
            target: 0,
            op_id: None,
        });
        let then_block =
            circuit.add_block(vec![Operation::Gate(GateOperation::new(Gate::X, vec![1]))]);
        let else_block =
            circuit.add_block(vec![Operation::Gate(GateOperation::new(Gate::H, vec![1]))]);
        circuit.operations.push(Operation::IfElse {
            condition: ClassicalExpression::bit(0),
            then_block,
            else_block: Some(else_block),
            op_id: None,
        });
        circuit.operations.push(Operation::Measure {
            qubit: 1,
            target: 1,
            op_id: None,
        });

        let result = run_trajectory(&circuit, 42).unwrap();
        assert_eq!(result.classical_bits, vec![true, true]);
        assert_eq!(
            result
                .measurements
                .iter()
                .map(|item| item.operation_index)
                .collect::<Vec<_>>(),
            vec![1, 5]
        );
    }

    #[test]
    fn trajectory_executes_else_branch_and_preserves_static_operation_indices() {
        use quosep_qci::ClassicalExpression;

        let mut circuit = Circuit::new(2);
        circuit.num_clbits = 2;
        circuit
            .required_features
            .extend(["dynamic.measurement".into(), "dynamic.classical_if".into()]);
        circuit.operations.push(Operation::Measure {
            qubit: 0,
            target: 0,
            op_id: None,
        });
        let then_block =
            circuit.add_block(vec![Operation::Gate(GateOperation::new(Gate::X, vec![1]))]);
        let else_block =
            circuit.add_block(vec![Operation::Gate(GateOperation::new(Gate::Z, vec![1]))]);
        circuit.operations.push(Operation::IfElse {
            condition: ClassicalExpression::bit(0),
            then_block,
            else_block: Some(else_block),
            op_id: None,
        });
        circuit.operations.push(Operation::Measure {
            qubit: 1,
            target: 1,
            op_id: None,
        });

        let result = run_trajectory(&circuit, 42).unwrap();
        assert_eq!(result.classical_bits, vec![false, false]);
        assert_eq!(
            result
                .measurements
                .iter()
                .map(|item| item.operation_index)
                .collect::<Vec<_>>(),
            vec![0, 4]
        );
    }

    #[test]
    fn trajectory_executes_nested_classical_blocks() {
        use quosep_qci::ClassicalExpression;

        let mut circuit = Circuit::new(3);
        circuit.num_clbits = 3;
        circuit
            .required_features
            .extend(["dynamic.measurement".into(), "dynamic.classical_if".into()]);
        circuit
            .operations
            .push(Operation::Gate(GateOperation::new(Gate::X, vec![0])));
        circuit
            .operations
            .push(Operation::Gate(GateOperation::new(Gate::X, vec![1])));
        circuit.operations.push(Operation::Measure {
            qubit: 0,
            target: 0,
            op_id: None,
        });
        let inner_then =
            circuit.add_block(vec![Operation::Gate(GateOperation::new(Gate::X, vec![2]))]);
        let outer_then = circuit.add_block(vec![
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
        circuit.operations.push(Operation::IfElse {
            condition: ClassicalExpression::bit(0),
            then_block: outer_then,
            else_block: None,
            op_id: None,
        });
        circuit.operations.push(Operation::Measure {
            qubit: 2,
            target: 2,
            op_id: None,
        });

        let result = run_trajectory(&circuit, 17).unwrap();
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
    fn trajectory_hadamard_measurement_is_balanced() {
        let mut ones = 0usize;
        const SHOTS: usize = 4096;
        for seed in 0..SHOTS {
            let mut circuit = Circuit::new(1);
            circuit.num_clbits = 1;
            circuit
                .operations
                .push(Operation::Gate(GateOperation::new(Gate::H, vec![0])));
            circuit.operations.push(Operation::Measure {
                qubit: 0,
                target: 0,
                op_id: None,
            });
            if run_trajectory(&circuit, seed as u64)
                .unwrap()
                .classical_bits[0]
            {
                ones += 1;
            }
        }
        assert!(
            (1900..=2196).contains(&ones),
            "observed {ones} ones in {SHOTS} shots"
        );
    }

    #[test]
    fn trajectory_repeated_measurement_overwrites_classical_target() {
        let mut circuit = Circuit::new(1);
        circuit.num_clbits = 1;
        circuit
            .operations
            .push(Operation::Gate(GateOperation::new(Gate::H, vec![0])));
        circuit.operations.push(Operation::Measure {
            qubit: 0,
            target: 0,
            op_id: None,
        });
        circuit
            .operations
            .push(Operation::Gate(GateOperation::new(Gate::X, vec![0])));
        circuit.operations.push(Operation::Measure {
            qubit: 0,
            target: 0,
            op_id: None,
        });
        let result = run_trajectory(&circuit, 7).unwrap();
        assert_eq!(result.measurements.len(), 2);
        assert_ne!(result.measurements[0].value, result.measurements[1].value);
        assert_eq!(result.classical_bits[0], result.measurements[1].value);
    }

    #[test]
    fn trajectory_reset_prepares_zero_without_classical_write() {
        let mut circuit = Circuit::new(2);
        circuit
            .operations
            .push(Operation::Gate(GateOperation::new(Gate::H, vec![0])));
        let mut controlled_x = GateOperation::new(Gate::X, vec![1]);
        controlled_x.controls.push(Control {
            qubit: 0,
            value: true,
        });
        circuit.operations.push(Operation::Gate(controlled_x));
        circuit.operations.push(Operation::Reset {
            qubit: 0,
            op_id: None,
        });
        let result = run_trajectory(&circuit, 99).unwrap();
        assert!(result.measurements.is_empty());
        assert!(result.classical_bits.is_empty());
        for (index, amplitude) in result.state.iter().enumerate() {
            if index & 1 != 0 {
                assert!(amplitude.norm() < 1.0e-12);
            }
        }
        let norm: f64 = result
            .state
            .iter()
            .map(|amplitude| amplitude.norm_sqr())
            .sum();
        assert!((norm - 1.0).abs() < 1.0e-12);
    }

    #[test]
    fn trajectory_rejects_unknown_required_features() {
        let mut circuit = Circuit::new(1);
        circuit
            .required_features
            .push("dynamic.future_feature".into());
        assert!(matches!(
            run_trajectory(&circuit, 1),
            Err(ExecutionError::UnsupportedRequiredFeature(_))
        ));
    }

    #[test]
    fn trajectory_rejects_invalid_ir_before_execution() {
        let mut circuit = Circuit::new(1);
        circuit.num_clbits = 1;
        circuit.operations.push(Operation::Measure {
            qubit: 2,
            target: 0,
            op_id: None,
        });
        assert!(matches!(
            run_trajectory(&circuit, 1),
            Err(ExecutionError::InvalidCircuit(
                ValidationError::QubitOutOfRange { .. }
            ))
        ));
    }
}
